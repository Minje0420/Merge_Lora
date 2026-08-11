import sys

# [AUTO-FIX] Universal sys.path injection to ensure dependencies are found
import os
import datetime
session_time = datetime.datetime.now().strftime('%Y%m%d_%H%M')
session_dir = f"./saved_weights/vla_lora_Lab_DPPO_{session_time}"
os.makedirs(session_dir, exist_ok=True)
import sys
_base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _base_dir not in sys.path:
    sys.path.insert(0, _base_dir)
_main_dir = os.path.join(_base_dir, 'Main')
if _main_dir not in sys.path:
    sys.path.insert(0, _main_dir)
import os
import datetime
session_time = datetime.datetime.now().strftime('%Y%m%d_%H%M')
session_dir = f"./saved_weights/vla_lora_Lab_DPPO_{session_time}"
os.makedirs(session_dir, exist_ok=True)
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import cv2
import json
import wandb
from PIL import Image


from transformers import AutoProcessor, AutoModelForVision2Seq
from peft import LoraConfig, get_peft_model, PeftModel
from isaaclab.app import AppLauncher
from action_head import L1ActionHead

parser = argparse.ArgumentParser(description="Isaac Lab - OpenVLA TRUE PPO Continuous Training")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

args_cli.headless = True 
args_cli.enable_cameras = True 
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app 

def main():
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.scene import InteractiveScene
    from so101_env_cfg import SO101PickAndPlaceEnvCfg
    from ik_solver import InverseKinematicsTranslator

    # =========================================================================
    # Critic 네트워크 (이미지 + 관절 각도를 함께 판단하는 똑똑한 Critic)
    # =========================================================================
    class SmartCritic(nn.Module):
        def __init__(self, proprio_dim=5):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=8, stride=4), nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
                nn.Conv2d(64, 128, kernel_size=3, stride=2), nn.ReLU(),
                nn.Flatten(),
                nn.Linear(128 * 28 * 28, 256), nn.ReLU(), 
            )
            # 관절 각도(Proprioception) 입력을 위한 MLP
            self.proprio_mlp = nn.Sequential(
                nn.Linear(proprio_dim, 64), nn.ReLU(),
                nn.Linear(64, 64), nn.ReLU(),
            )
            # CNN + Proprio를 합쳐서 최종 가치(Value) 출력
            self.head = nn.Sequential(
                nn.Linear(256 + 64, 128), nn.ReLU(),
                nn.Linear(128, 1)
            )
        def forward(self, img, proprio):
            img_feat = self.cnn(img.permute(0, 3, 1, 2).float() / 255.0)
            proprio_feat = self.proprio_mlp(proprio.float())
            combined = torch.cat([img_feat, proprio_feat], dim=-1)
            return self.head(combined)

    # =========================================================================
    # PPO 버퍼
    # =========================================================================
    class PPOBuffer:
        def __init__(self):
            self.images, self.inputs_cache, self.proprios = [], [], []
            self.actions_norm = []
            self.rewards, self.values, self.log_probs = [], [], []

        def clear(self):
            self.images.clear()
            self.inputs_cache.clear()
            self.proprios.clear()
            self.actions_norm.clear()
            self.rewards.clear()
            self.values.clear()
            self.log_probs.clear()

    def compute_gae(rewards, values, gamma=0.99, lam=0.95):
        advantages = []
        gae = 0
        values = values + [0.0]
        for i in reversed(range(len(rewards))):
            delta = rewards[i] + gamma * values[i + 1] - values[i]
            gae = delta + gamma * lam * gae
            advantages.insert(0, gae)
        return advantages

    device = "cuda:0"
    
    print("Start Load Openvla")
    os.environ["HF_HOME"] = "./vla_cache"
    processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)
    
    vla_model = AutoModelForVision2Seq.from_pretrained(
        "openvla/openvla-7b", 
        attn_implementation="eager",
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True
    ).to(device)
    
    # 1. IL 가중치 불러오기 (롤백 가능)
    il_weights_path = "./saved_weights/vla_lora_il_weights_best"
    if os.path.exists(il_weights_path):
        print(f"[INFO] 🧠 IL(행동복제) BEST 가중치를 로드하여 PPO 초기 상태로 사용합니다: {il_weights_path}")
        vla_model = PeftModel.from_pretrained(vla_model, il_weights_path, is_trainable=True)
    else:
        print("[WARNING] IL 가중치가 없습니다! 빈 깡통 LoRA로 시작합니다.")
        lora_config = LoraConfig(
            r=32, lora_alpha=16, target_modules="all-linear", 
            lora_dropout=0.0, init_lora_weights="gaussian"
        )
        vla_model = get_peft_model(vla_model, lora_config)
    vla_model.eval()
    for param in vla_model.parameters(): param.requires_grad = False
    vla_model.train() 

    # 2. Action Head 불러오기 (Continuous OFT 지원)
    action_head = L1ActionHead(input_dim=4096, hidden_dim=4096, action_dim=6).to(device, dtype=torch.bfloat16)
    action_head_path = "./saved_weights/action_head_best.pt"
    if os.path.exists(action_head_path):
        action_head.load_state_dict(torch.load(action_head_path, map_location=device, weights_only=True))
    action_head.train()
    
    # 3. PPO 탐색(Exploration)을 위한 노이즈(표준편차) 파라미터 추가
    # 초깃값을 -2.5(std≈0.08)로 설정하여 기존 IL 가중치의 완벽한 모션을 파괴하지 않고 미세조정만 수행
    action_log_std = nn.Parameter(torch.ones(6, device=device, dtype=torch.bfloat16) * -2.5)
    
    critic = SmartCritic(proprio_dim=5).to(device)
    
    # Optimizer 병합: VLA + ActionHead + 탐색 노이즈
    optimizer_actor = optim.AdamW(
        list(action_head.parameters()) + [action_log_std], 
        lr=1e-5
    )
    optimizer_critic = optim.AdamW(critic.parameters(), lr=1e-4)

    # 데이터셋 통계(Min-Max) 로드
    if os.path.exists("dataset_stats.json"):
        with open("dataset_stats.json", "r") as f:
            stats = json.load(f)
        q01 = np.array(stats["q01"], dtype=np.float32)
        q99 = np.array(stats["q99"], dtype=np.float32)
    else:
        q01 = np.array([-1.0]*6, dtype=np.float32)
        q99 = np.array([1.0]*6, dtype=np.float32)
    range_val = q99 - q01

    sim_cfg = SimulationCfg(dt=0.01)
    sim = SimulationContext(sim_cfg)
    
    env_cfg = SO101PickAndPlaceEnvCfg()
    scene = InteractiveScene(env_cfg.scene)
    
    sim.reset()
    scene.reset()

    for _ in range(10):
        sim.step(render=True)
        scene.update(0.01)

    os.makedirs("isaac_image/live_frames", exist_ok=True)
    step = 0
    episode_has_success = False  # 에피소드 내에서 성공했는지 추적하는 플래그
    buffer = PPOBuffer()
    best_period_reward = -999999.0
    MIN_BUFFER_SIZE = 8  # 조기 종료 시에도 최소 이만큼은 모아야 학습 진행
    MAX_CHECKPOINTS = 5  # 디스크 폭탄 방지: 최근 N개만 유지
    checkpoint_history = []  # 저장된 체크포인트 경로 추적

    wandb.init(project="openvla-ppo", name="vla-ppo-continuous")
    print("Start Continuous PPO Simulation")
    
    try:
        while simulation_app.is_running():
            
            # ---------------------------------------------------------
            # 1단계: 경험 수집 (Data Collection)
            # ---------------------------------------------------------
            if step % 20 == 0:
                cam1_tensor = scene.sensors["camera"].data.output["rgb"]
                cam2_tensor = scene.sensors["camera_side"].data.output["rgb"]
                
                target_angles_batch = scene["robot"].data.joint_pos.clone()
                avg_reward = 0
                
                for env_idx in range(2):
                    img1_np = cam1_tensor[env_idx, :, :, :3].cpu().numpy()
                    img2_np = cam2_tensor[env_idx, :, :, :3].cpu().numpy()
                    
                    if img1_np.max() <= 1.0: img1_np = img1_np * 255.0
                    if img2_np.max() <= 1.0: img2_np = img2_np * 255.0
                    
                    img1_np = np.clip(img1_np, 0, 255).astype(np.uint8)
                    img2_np = np.clip(img2_np, 0, 255).astype(np.uint8)
                    
                    img1_resized = cv2.resize(img1_np, (240, 480))
                    img2_resized = cv2.resize(img2_np, (240, 480))
                    img_np = np.hstack((img1_resized, img2_resized))
                    cv2.line(img_np, (240, 0), (240, 480), (0, 0, 0), 4)
                    
                    img_tensor = torch.tensor(img_np, device=device).unsqueeze(0)
                    
                    # Textual Proprioception (run.py와 일관성 유지)
                    current_tensor = scene["robot"].data.joint_pos.clone()
                    cj = current_tensor[env_idx, :5].cpu().numpy()
                    cj_tensor = torch.tensor(cj, dtype=torch.float32, device=device).unsqueeze(0)
                    prompt = f"In: What action should the robot take to pick up the red cube? State: [{cj[0]:.2f}, {cj[1]:.2f}, {cj[2]:.2f}, {cj[3]:.2f}, {cj[4]:.2f}]\nOut:"
                    
                    pil_img = Image.fromarray(img_np)
                    inputs = processor(prompt, pil_img, return_tensors="pt")
                    for k, v in inputs.items():
                        if torch.is_floating_point(v):
                            inputs[k] = v.to(device, dtype=torch.bfloat16)
                        else:
                            inputs[k] = v.to(device)
                    
                    with torch.no_grad():
                        value = critic(img_tensor, cj_tensor)
                        
                        # OFT 구조용 더미 토큰 삽입
                        dummy_token = torch.tensor([[29871]], dtype=torch.long).to(device)
                        inputs["input_ids"] = torch.cat([inputs["input_ids"], dummy_token], dim=1)
                        inputs["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones((1, 1), dtype=inputs["attention_mask"].dtype).to(device)], dim=1)
                        
                        outputs = vla_model(**inputs, output_hidden_states=True)
                        last_hidden = outputs.hidden_states[-1][:, -1, :]
                        
                        # 연속적(Continuous) 행동 예측 (Mean)
                        action_mean = action_head(last_hidden) 
                        
                        # 탐색을 위한 정규 분포 샘플링 (PPO)
                        action_std = torch.exp(action_log_std)
                        dist = torch.distributions.Normal(action_mean, action_std)
                        action_norm = dist.sample()
                        
                        # 확률 밀도 로그값 계산
                        log_prob = dist.log_prob(action_norm).sum(dim=-1)
                        
                        action_norm_clipped = torch.clamp(action_norm, -1.0, 1.0)
                        action_pred_np = action_norm_clipped.cpu().to(torch.float32).numpy()[0]
                        
                    # 스케일 복원 및 로봇 적용 (EMA 필터 삭제, 즉각 적용)
                    action_real = ((action_pred_np + 1.0) / 2.0) * range_val + q01
                    
                    target_angles_batch[env_idx, :5] = torch.tensor(action_real[:5], dtype=torch.float32, device=device)
                    gripper_val = 0.04 if action_real[5] > 0.0 else -0.04
                    target_angles_batch[env_idx, 5] = gripper_val
                    
                    # =====================================================
                    # 보상 함수(Reward Function) - 스케일 균형 잡힌 버전
                    # =====================================================
                    gripper_pos = scene["robot"].data.body_pos_w[env_idx, -1, :] 
                    cube_pos = scene["cube"].data.root_pos_w[env_idx, :] 
                    
                    dist_to_cube = torch.norm(gripper_pos - cube_pos, dim=-1).item()
                    
                    is_lifted = (cube_pos[2] > 0.09)
                    is_grasped = (dist_to_cube < 0.05) and (gripper_val < 0)  # 음수 = 닫힘
                    
                    reward = 0.0
                    
                    # 1. 접근 보상 (잡기 전까지만)
                    if not (is_lifted and is_grasped):
                        dist_reward = 2.0 / (1.0 + dist_to_cube * 10.0)
                        reward += dist_reward
                    
                    # 2. 운반 보상 (들고 있을 때 목표 접근만)
                    if is_lifted and is_grasped: 
                        dist_cube_to_blue = torch.norm(cube_pos - blue_pos, dim=-1).item()
                        place_reward = 8.0 / (1.0 + dist_cube_to_blue * 10.0)
                        reward += place_reward
                        
                        episode_has_success = True
                    
                    avg_reward += reward

                    buffer.images.append(img_tensor.clone())
                    buffer.inputs_cache.append(inputs)
                    buffer.proprios.append(cj_tensor.clone())
                    buffer.actions_norm.append(action_norm)
                    buffer.rewards.append(reward)
                    buffer.values.append(value.item())
                    buffer.log_probs.append(log_prob)
                
                scene["robot"].set_joint_position_target(target_angles_batch)
                print(f"[데이터 수집] Step: {step} | Reward: {avg_reward/2.0:.3f} | Buffer: {len(buffer.rewards)}")
                
            scene.write_data_to_sim()
            sim.step(render=True)
            scene.update(0.01)
            
            # ---------------------------------------------------------
            # 2단계: PPO 업데이트 (조기 종료 + 최소 버퍼 안전장치)
            # ---------------------------------------------------------
            should_update = (step > 0 and step % 400 == 0)
            
            # 조기 종료: 성공했고 + 최소한의 데이터가 모였을 때만 즉시 업데이트
            if episode_has_success and len(buffer.rewards) >= MIN_BUFFER_SIZE:
                should_update = True
            
            if should_update and len(buffer.rewards) > 0:
                if episode_has_success:
                    print(f"\n🎯 [조기 종료] 로봇이 큐브를 성공적으로 집었습니다! ({len(buffer.rewards)}개 데이터로 즉시 학습)")
                else:
                    print(f"\n==================================================")
                    print(f"🔄 [타임아웃] 400스텝 도달. {len(buffer.rewards)}개의 데이터로 PPO 학습을 시작합니다!")
                
                episode_has_success = False
                
                # 💡 버그 수정: 평행 우주(env0, env1) 분리 계산 (홀수 버퍼 크래시 절대 방어!)
                adv0 = compute_gae(buffer.rewards[0::2], buffer.values[0::2])
                adv1 = compute_gae(buffer.rewards[1::2], buffer.values[1::2])
                
                advantages = [0.0] * len(buffer.rewards)
                # 슬라이스 크기와 리스트 크기가 안 맞으면 나는 ValueError 크래시를 원천 차단
                advantages[0 : len(adv0)*2 : 2] = adv0
                advantages[1 : len(adv1)*2 : 2] = adv1
                
                returns = [a + v for a, v in zip(advantages, buffer.values)]
                
                adv_tensor = torch.tensor(advantages, device=device)
                adv_std = adv_tensor.std()
                if adv_std > 1e-8:
                    adv_tensor = (adv_tensor - adv_tensor.mean()) / (adv_std + 1e-8)
                
                ret_tensor = torch.tensor(returns, device=device)
                
                PPO_EPOCHS = 3
                BATCH_SIZE = 4
                num_samples = len(buffer.rewards)
                
                for epoch in range(PPO_EPOCHS):
                    total_actor_loss, total_critic_loss = 0, 0
                    indices = np.random.permutation(num_samples)
                    
                    for start_idx in range(0, num_samples, BATCH_SIZE):
                        end_idx = min(start_idx + BATCH_SIZE, num_samples)
                        batch_idx = indices[start_idx:end_idx]
                        
                        b_input_ids = torch.cat([buffer.inputs_cache[i]["input_ids"] for i in batch_idx], dim=0)
                        b_attention_mask = torch.cat([buffer.inputs_cache[i]["attention_mask"] for i in batch_idx], dim=0)
                        b_pixel_values = torch.cat([buffer.inputs_cache[i]["pixel_values"] for i in batch_idx], dim=0)
                        b_inputs = {"input_ids": b_input_ids, "attention_mask": b_attention_mask, "pixel_values": b_pixel_values}
                        
                        b_actions_norm = torch.cat([buffer.actions_norm[i] for i in batch_idx], dim=0)
                        b_old_log_probs = torch.cat([buffer.log_probs[i] for i in batch_idx], dim=0)
                        b_adv = adv_tensor[batch_idx]
                        b_ret = ret_tensor[batch_idx]
                        b_img = torch.cat([buffer.images[i] for i in batch_idx], dim=0)
                        b_proprio = torch.cat([buffer.proprios[i] for i in batch_idx], dim=0)
                        
                        # Forward pass
                        outputs = vla_model(**b_inputs, output_hidden_states=True)
                        last_hidden = outputs.hidden_states[-1][:, -1, :]
                        action_mean = action_head(last_hidden)
                        
                        action_std = torch.exp(action_log_std)
                        dist = torch.distributions.Normal(action_mean, action_std)
                        new_log_probs = dist.log_prob(b_actions_norm).sum(dim=-1)
                        entropy = dist.entropy().sum(dim=-1)
                        
                        # PPO Ratio & Clipping
                        ratio = torch.exp(new_log_probs - b_old_log_probs)
                        surr1 = ratio * b_adv
                        surr2 = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2) * b_adv
                        
                        # 엔트로피 보너스(0.01): 탐색 장려
                        actor_loss = -torch.min(surr1, surr2).mean() - 0.01 * entropy.mean()
                        
                        # Critic loss (이미지 + 관절 각도)
                        val_pred = critic(b_img, b_proprio).squeeze(-1)
                        critic_loss = nn.MSELoss()(val_pred, b_ret)
                        
                        optimizer_actor.zero_grad()
                        actor_loss.backward()
                                                torch.nn.utils.clip_grad_norm_(action_head.parameters(), max_norm=1.0)
                        optimizer_actor.step()
                        
                        optimizer_critic.zero_grad()
                        critic_loss.backward()
                        optimizer_critic.step()
                        
                        total_actor_loss += actor_loss.item() * len(batch_idx)
                        total_critic_loss += critic_loss.item() * len(batch_idx)

                    print(f"  [PPO 학습 {epoch+1}/{PPO_EPOCHS}] Actor Loss: {total_actor_loss/num_samples:.5f} | Critic Loss: {total_critic_loss/num_samples:.5f}")

                period_avg_reward = sum(buffer.rewards) / len(buffer.rewards)
                
                # WandB 실시간 로깅
                wandb.log({
                    "PPO/Actor_Loss": total_actor_loss/num_samples,
                    "PPO/Critic_Loss": total_critic_loss/num_samples,
                    "PPO/Avg_Reward": period_avg_reward,
                    "PPO/Buffer_Size": num_samples,
                    "PPO/Action_Std": torch.exp(action_log_std).mean().item(),
                    "PPO/Episode_Success": 1.0 if any(r > 5.0 for r in buffer.rewards) else 0.0,
                })
                
                if period_avg_reward > best_period_reward:
                    best_period_reward = period_avg_reward
                    print(f"🎉 최고 성적 달성! ({best_period_reward:.3f}) 모델 가중치를 특별 저장합니다!")
                    torch.save(action_head.state_dict(), f"./saved_weights/action_head_Lab_DPPO_best.pt")
                    torch.save(action_head.state_dict(), f"{session_dir}/action_head_Lab_DPPO_best.pt")
                
                # 체크포인트 저장 (최근 N개만 유지, 디스크 폭탄 방지!)
                ckpt_path_head = f"{session_dir}/action_head_Lab_DPPO_step_{step}.pt"
                torch.save(action_head.state_dict(), ckpt_path_head)
                checkpoint_history.append(ckpt_path_head)
                
                while len(checkpoint_history) > MAX_CHECKPOINTS:
                    old_head_path = checkpoint_history.pop(0)
                    if os.path.exists(old_head_path):
                        os.remove(old_head_path)
                    print(f"  🗑️ 오래된 체크포인트 정리: {os.path.basename(old_head_path)}")

                buffer.clear()
                print("==================================================\n")

                scene.reset()
                scene["robot"].set_joint_position_target(scene["robot"].data.default_joint_pos)
                scene.write_data_to_sim()
                for _ in range(10): 
                    sim.step(render=True)
                    scene.update(0.01)

            step += 1

    except KeyboardInterrupt:
        print("\n[INFO] ⏹️ 사용자가 강제 종료(Ctrl+C)를 눌렀습니다!")
    
    print("[INFO] 학습이 종료되었습니다. 최종 어댑터를 저장합니다...")
    torch.save(action_head.state_dict(), f"{session_dir}/action_head_Lab_DPPO_final.pt")
    # 글로벌 오토파일럿용 추가 저장
    torch.save(action_head.state_dict(), "./saved_weights/action_head_Lab_DPPO_best.pt")
    wandb.finish()

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[ERROR] 에러 발생: {e}\n")
    finally:
        simulation_app.close()
