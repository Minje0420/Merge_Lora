import os
import datetime
session_time = datetime.datetime.now().strftime('%Y%m%d_%H%M')
session_dir = f"./saved_weights/vla_lora_Bullet_DPPO_{session_time}"
os.makedirs(session_dir, exist_ok=True)

# [AUTO-FIX] Universal sys.path injection to ensure dependencies are found
import os
import datetime
session_time = datetime.datetime.now().strftime('%Y%m%d_%H%M')
session_dir = f"./saved_weights/vla_lora_Bullet_DPPO_{session_time}"
os.makedirs(session_dir, exist_ok=True)
import sys
_base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _base_dir not in sys.path:
    sys.path.insert(0, _base_dir)
_main_dir = os.path.join(_base_dir, 'Main')
if _main_dir not in sys.path:
    sys.path.insert(0, _main_dir)
import sys
import json
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import copy
from PIL import Image
import pybullet as p
import pybullet_data
from transformers import AutoProcessor, AutoModelForVision2Seq
from peft import PeftModel
from action_head import DiffusionActionHead

# ==========================================
# 1. DPPO Critic (Value Network) 정의
# ==========================================
class ValueNetwork(nn.Module):
    def __init__(self, input_dim=4096, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, x):
        return self.net(x)

# ==========================================
# 2. PyBullet 환경 셋업 함수
# ==========================================
def setup_env():
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF("../Lab/so101/so_arm101.urdf", basePosition=[0, 0, 0], useFixedBase=True)
    
    visual_shape_red = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.06, 0.06, 0.01], rgbaColor=[1.0, 0.0, 0.0, 1])
    visual_shape_blue = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.06, 0.06, 0.01], rgbaColor=[0.0, 0.0, 1.0, 1])
    visual_shape_cube = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.05, 0.0125, 0.02], rgbaColor=[1.0, 0.0, 0.0, 1])
    col_cube = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05, 0.0125, 0.02])
    col_table = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.06, 0.06, 0.01])
    
    red_x, red_y = np.random.uniform(0.20, 0.35), np.random.uniform(0.05, 0.25)
    blue_x, blue_y = np.random.uniform(0.20, 0.35), np.random.uniform(-0.25, -0.05)
    
    red_table = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col_table, baseVisualShapeIndex=visual_shape_red, basePosition=[red_x, red_y, 0.025])
    blue_table = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col_table, baseVisualShapeIndex=visual_shape_blue, basePosition=[blue_x, blue_y, 0.025])
    # 💡 [물리엔진 최적화] 큐브 무게를 10g(0.01)에서 50g(0.05)으로 증가. 너무 가벼우면 로봇 집게의 힘을 못 이겨서 튕겨 나가거나 관통(Tunneling) 버그가 생김.
    cube_id = p.createMultiBody(baseMass=0.05, baseCollisionShapeIndex=col_cube, baseVisualShapeIndex=visual_shape_cube, basePosition=[red_x, red_y, 0.10])
    
    for _ in range(100):
        p.stepSimulation()
    
    p.changeDynamics(cube_id, -1, lateralFriction=5.0, spinningFriction=0.5, rollingFriction=0.1)
    p.changeDynamics(red_table, -1, lateralFriction=5.0)
    p.changeDynamics(blue_table, -1, lateralFriction=5.0)
    for i in range(p.getNumJoints(robot_id)):
        p.changeDynamics(robot_id, i, lateralFriction=5.0, spinningFriction=0.5)
        
    cam_pos1 = [-0.5, -0.25, 0.25]
    target_pos1 = [0.25, 0.0, 0.025]
    view_matrix1 = p.computeViewMatrix(cameraEyePosition=cam_pos1, cameraTargetPosition=target_pos1, cameraUpVector=[0, 0, 1])
    proj_matrix1 = p.computeProjectionMatrixFOV(fov=47, aspect=1.0, nearVal=0.01, farVal=100.0)
    
    cam_pos2 = [0.0, 0.6, 0.3]
    target_pos2 = [0.25, 0.0, 0.025]
    view_matrix2 = p.computeViewMatrix(cameraEyePosition=cam_pos2, cameraTargetPosition=target_pos2, cameraUpVector=[0, 0, 1])
    
    return robot_id, cube_id, blue_table, view_matrix1, proj_matrix1, view_matrix2

def get_observation(robot_id, view_matrix1, proj_matrix1, view_matrix2):
    w, h, rgb1, _, _ = p.getCameraImage(480, 480, view_matrix1, proj_matrix1, renderer=p.ER_BULLET_HARDWARE_OPENGL)
    w, h, rgb2, _, _ = p.getCameraImage(480, 480, view_matrix2, proj_matrix1, renderer=p.ER_BULLET_HARDWARE_OPENGL)
    img1 = cv2.resize(rgb1[:, :, :3], (240, 480))
    img2 = cv2.resize(rgb2[:, :, :3], (240, 480))
    img = np.hstack((img1, img2))
    cv2.line(img, (240, 0), (240, 480), (0, 0, 0), 4)
    
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    joint_map = {p.getJointInfo(robot_id, i)[1].decode("utf-8"): i for i in range(p.getNumJoints(robot_id))}
    cj = [p.getJointState(robot_id, joint_map[j])[0] for j in joint_names]
    
    return img, cj

# ==========================================
# 3. 보상(Reward) 함수 정의 (1스텝 액션용으로 미세조정)
# ==========================================
def compute_reward(robot_id, cube_id, blue_table, action, current_step, max_steps, is_terminal=False):
    import math
    cube_pos, _ = p.getBasePositionAndOrientation(cube_id)
    blue_pos, _ = p.getBasePositionAndOrientation(blue_table)
    
    gripper_state = p.getLinkState(robot_id, 5)
    gripper_pos = gripper_state[0] if gripper_state else [0,0,0]
    
    dist_to_cube = np.linalg.norm(np.array(gripper_pos) - np.array(cube_pos))
    dist_cube_to_blue = np.linalg.norm(np.array(cube_pos) - np.array(blue_pos))
    
    reward = 0.0
    
    # ⏱️ 공통 페널티 제거 (V함수 우울증 방지)
    
    # ====================================================
    # 🟢 Stage 1: Reaching (잡기 전에만 활성)
    # ====================================================
    gripper_closed = (action[5] < 0)  # ⚠️ 음수 = 닫힘
    is_grasped = (dist_to_cube < 0.05) and gripper_closed
    is_lifted = (cube_pos[2] > 0.09)

    if not (is_lifted and is_grasped):
        reach_reward = 2.0 / (1.0 + dist_to_cube * 10.0)
        reward += reach_reward
    
    # ====================================================
    # 🟠 Stage 2: Lifting (들기 잭팟 제거 - 버티기 해킹 원천 차단)
    # ====================================================
        
    # ====================================================
    # 🔴 Stage 3: Placing (들고 있을 때 목표 접근만 보상)
    # ====================================================
    if is_lifted and is_grasped:
        place_reward = 8.0 / (1.0 + dist_cube_to_blue * 10.0)
        reward += place_reward

    # Stage 4: Terminal 판정
    if is_terminal:
        dx = abs(cube_pos[0] - blue_pos[0])
        dy = abs(cube_pos[1] - blue_pos[1])
        if dx < 0.04 and dy < 0.04 and cube_pos[2] > 0.02:
            reward += 200.0
        elif cube_pos[2] < 0.015:
            reward -= 30.0  # 낙하 페널티 강화 (-30)
            
    return reward

# ==========================================
# 4. DPPO 메인 학습 루프 (액션 청킹 제거 -> 1-Step 6D)
# ==========================================
def main():
    device = "cuda:0"
    os.environ["HF_HOME"] = "./vla_cache"
    
    print("[INFO] 모델 로딩 중...")
    processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)
    
    vla_model = AutoModelForVision2Seq.from_pretrained(
        "openvla/openvla-7b", 
        torch_dtype=torch.bfloat16, 
        low_cpu_mem_usage=True, 
        attn_implementation="eager",
        trust_remote_code=True
    ).to(device)
    vla_model = PeftModel.from_pretrained(vla_model, "./saved_weights/vla_lora_Bullet_BC_best")
    vla_model.eval()
    for param in vla_model.parameters(): param.requires_grad = False
    vla_model.eval()

    action_head = DiffusionActionHead(input_dim=4096, action_dim=6, hidden_dim=256, num_layers=4).to(device, dtype=torch.float32)
    action_head.load_state_dict(torch.load("./saved_weights/action_head_Bullet_BC_best.pt", map_location=device))
    
    # 💡 [BUG FIX] bfloat16 저장 과정에서 발생한 소수점 오차(alpha=1.0)로 인한 0 나누기(NaN) 치명적 오류 해결
    action_head.beta = torch.linspace(0.0001, 0.02, action_head.num_train_timesteps, dtype=torch.float32, device=device)
    action_head.alpha = 1.0 - action_head.beta
    action_head.alpha_bar = torch.cumprod(action_head.alpha, dim=0)
    
    actor_old = copy.deepcopy(action_head)
    actor_old.eval()
    
    critic = ValueNetwork().to(device, dtype=torch.float32)
    
    optimizer_actor = torch.optim.AdamW(action_head.parameters(), lr=1e-5)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=1e-4)

    with open("dataset_stats.json", "r") as f:
        stats = json.load(f)
    q01, q99 = np.array(stats["q01"], dtype=np.float32), np.array(stats["q99"], dtype=np.float32)

    p.connect(p.DIRECT)
    import pkgutil
    if pkgutil.get_loader('eglRenderer'): p.loadPlugin(pkgutil.get_loader('eglRenderer').get_filename(), "_eglRendererPlugin")
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    
    EPOCHS = 80  # 80 에폭 * 16 롤아웃 = 총 1,280 롤아웃
    # 💡 [하이퍼파라미터 튜닝] DPPO 원논문 수준의 안정성을 위해 에폭당 롤아웃을 16개(약 1600스텝)로 증가
    ROLLOUTS_PER_EPOCH = 16
    MAX_STEPS = 150 
    GAMMA = 0.99
    GAE_LAMBDA = 0.95
    CLIP_EPS = 0.2
    
    print("🚀 [True DPPO] 파이불릿 디퓨전 강화학습 시작 (액션 청킹 제거 버전)!")
    for epoch in range(EPOCHS):
        
        actor_old.load_state_dict(action_head.state_dict())
        action_head.eval()  # 💡 [BUG FIX] 롤아웃 시 확실하게 평가 모드 진입
        
        rollout_buffer = []
        epoch_reward = 0
        
        # 1. Rollout Phase
        for r in range(ROLLOUTS_PER_EPOCH):
            robot_id, cube_id, blue_table, vm1, pm1, vm2 = setup_env()
            joint_map = {p.getJointInfo(robot_id, i)[1].decode("utf-8"): i for i in range(p.getNumJoints(robot_id))}
            
            episode_data = []
            episode_total_reward = 0.0
            last_v_print_time = time.time()
            
            for step in range(MAX_STEPS):
                img, cj = get_observation(robot_id, vm1, pm1, vm2)
                
                cv2.imwrite("Screen/Bullet_Screen.jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                
                prompt = f"In: What action should the robot take to pick up the red cube and move it to the blue plate? State: [{cj[0]:.2f}, {cj[1]:.2f}, {cj[2]:.2f}, {cj[3]:.2f}, {cj[4]:.2f}]\nOut:"
                
                inputs_raw = processor(prompt, Image.fromarray(img), return_tensors="pt")
                inputs = {}
                for k, v in inputs_raw.items():
                    if torch.is_floating_point(v):
                        inputs[k] = v.to(device, dtype=torch.bfloat16)
                    else:
                        inputs[k] = v.to(device)
                
                with torch.no_grad():
                    dummy_token = torch.tensor([[29871]], dtype=torch.long).to(device)
                    inputs["input_ids"] = torch.cat([inputs["input_ids"], dummy_token], dim=1)
                    inputs["attention_mask"] = torch.cat([
                        inputs["attention_mask"], 
                        torch.ones((1, 1), dtype=inputs["attention_mask"].dtype).to(device)
                    ], dim=1)
                    
                    with torch.autocast(device_type="cuda", dtype=torch.float32):
                        outputs = vla_model(**inputs, output_hidden_states=True)
                        last_hidden = outputs.hidden_states[-1][:, -1, :].to(torch.float32)
                    
                    value = critic(last_hidden).item()
                    
                    pred_norm = action_head.sample(last_hidden).cpu().numpy()[0]
                    
                    action = (pred_norm + 1.0) / 2.0 * (q99 - q01) + q01
                    
                    if np.isnan(action).any():
                        print(f"🚨 [경고] Step {step}에서 NaN 액션 예측됨! 제자리에 멈춥니다.")
                        print(f"DEBUG: last_hidden NaN? {torch.isnan(last_hidden).any().item()}")
                        print(f"DEBUG: pred_norm NaN? {np.isnan(pred_norm).any()}")
                        print(f"DEBUG: q01/q99 NaN? {np.isnan(q01).any() or np.isnan(q99).any()}")
                        action = np.zeros(6, dtype=np.float32)
                        pred_norm = np.zeros(6, dtype=np.float32)  # 💡 [BUG FIX] PPO 학습용 버퍼에 NaN이 들어가는 것 방지
                        
                current_time = time.time()
                if current_time - last_v_print_time >= 5.0:
                    total_ep = epoch * ROLLOUTS_PER_EPOCH + r + 1
                    print(f"[전체 {total_ep}판 | Rollout {r} | Step {step:03d}] 🧠 현재 상태 가치(V) 평가: {value:.2f}")
                    last_v_print_time = current_time

                for i, j_name in enumerate(joint_names[:5]):
                    p.setJointMotorControl2(robot_id, joint_map[j_name], p.POSITION_CONTROL, targetPosition=action[i], force=20.0, positionGain=0.05, velocityGain=1.0)
                p.setJointMotorControl2(robot_id, joint_map["gripper"], p.POSITION_CONTROL, targetPosition=1.5 if action[5]>0 else 0.0, force=25.0, positionGain=0.065, velocityGain=1.0)
                
                for _ in range(3):
                    p.stepSimulation()
                
                is_terminal = (step == MAX_STEPS - 1)
                step_reward = compute_reward(robot_id, cube_id, blue_table, action, step, MAX_STEPS, is_terminal)
                epoch_reward += step_reward
                episode_total_reward += step_reward
                
                episode_data.append({
                    "state": last_hidden.cpu(),
                    "action_norm": torch.tensor(pred_norm, dtype=torch.float32), 
                    "reward": step_reward,
                    "value": value
                })
                
            total_ep = epoch * ROLLOUTS_PER_EPOCH + r + 1
            print(f"🎬 [전체 {total_ep}판 | 에피소드 {r} 종료] 획득한 총 보상: {episode_total_reward:.2f}")
            
            # GAE 계산
            advantages = []
            returns = []
            gae = 0.0
            for i in reversed(range(len(episode_data))):
                val = episode_data[i]["value"]
                next_val = episode_data[i+1]["value"] if i + 1 < len(episode_data) else 0.0
                reward = episode_data[i]["reward"]
                
                delta = reward + GAMMA * next_val - val
                gae = delta + GAMMA * GAE_LAMBDA * gae
                
                advantages.insert(0, gae)
                returns.insert(0, gae + val)
                
            for i in range(len(episode_data)):
                episode_data[i]["return"] = returns[i]
                episode_data[i]["advantage"] = advantages[i]
                
            rollout_buffer.extend(episode_data)
            
        print(f"[Epoch {epoch}] 평균 누적 보상: {epoch_reward / ROLLOUTS_PER_EPOCH:.2f}")
        
        # 2. Update Phase (True DPPO)
        states = torch.cat([d["state"] for d in rollout_buffer]).to(device)
        actions = torch.stack([d["action_norm"] for d in rollout_buffer]).to(device)
        returns = torch.tensor([d["return"] for d in rollout_buffer], dtype=torch.float32).to(device).unsqueeze(1)
        advantages = torch.tensor([d["advantage"] for d in rollout_buffer], dtype=torch.float32).to(device).unsqueeze(1)
        
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        action_head.train()
        
        batch_size = 256
        dataset_size = states.size(0)
        
        for _ in range(3):
            # 💡 [BUG FIX] OOM 방지를 위한 데이터 셔플링 및 미니배치 분할
            indices = torch.randperm(dataset_size)
            
            for start_idx in range(0, dataset_size, batch_size):
                end_idx = min(start_idx + batch_size, dataset_size)
                batch_idx = indices[start_idx:end_idx]
                
                mb_states = states[batch_idx]
                mb_actions = actions[batch_idx]
                mb_returns = returns[batch_idx]
                mb_advantages = advantages[batch_idx]
                
                pred_values = critic(mb_states)
                critic_loss = F.mse_loss(pred_values, mb_returns)
                
                critic_opt.zero_grad()
                critic_loss.backward()
                critic_opt.step()
                
                timesteps = torch.randint(0, action_head.num_train_timesteps, (mb_states.shape[0],), device=device).long()
                noise = torch.randn_like(mb_actions)
                
                # DDPM 공식을 사용하여 수동으로 노이즈 추가
                a_bar = action_head.alpha_bar[timesteps].view(-1, 1).to(mb_actions.dtype)
                noisy_actions = torch.sqrt(a_bar) * mb_actions + torch.sqrt(1 - a_bar) * noise
                
                with torch.no_grad():
                    old_noise_pred = actor_old(noisy_actions, timesteps, mb_states)
                    old_log_prob = - F.mse_loss(old_noise_pred, noise, reduction='none').mean(dim=1)
                    
                new_noise_pred = action_head(noisy_actions, timesteps, mb_states)
                new_log_prob = - F.mse_loss(new_noise_pred, noise, reduction='none').mean(dim=1)
                
                diff_log_prob = new_log_prob - old_log_prob
                ratio = torch.exp(torch.clamp(diff_log_prob, min=-10.0, max=10.0))
                
                surr1 = ratio * mb_advantages.squeeze()
                surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * mb_advantages.squeeze()
                
                ppo_loss = - torch.min(surr1, surr2).mean()
                
                bc_loss = F.mse_loss(new_noise_pred, noise)
                actor_loss = ppo_loss + 0.5 * bc_loss
                
                optimizer_actor.zero_grad()
                actor_loss.backward()
                optimizer_actor.step()
            
        torch.save(action_head.state_dict(), "./saved_weights/action_head_Bullet_DPPO_final.pt")
        torch.save(action_head.state_dict(), f"{session_dir}/action_head_Bullet_DPPO_final.pt")
        
    print("✅ 1-Step DPPO 학습 완료! 가중치가 action_head_dppo_pb.pt 에 저장되었습니다.")

if __name__ == "__main__":
    main()
