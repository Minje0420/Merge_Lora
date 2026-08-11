import json
import sys

# [AUTO-FIX] Universal sys.path injection to ensure dependencies are found
import os
import sys
_base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _base_dir not in sys.path:
    sys.path.insert(0, _base_dir)
_main_dir = os.path.join(_base_dir, 'Main')
if _main_dir not in sys.path:
    sys.path.insert(0, _main_dir)
import os
import argparse
import torch
import numpy as np
import math
import cv2
from action_head import DiffusionActionHead
from PIL import Image


# start isaac lab
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Isaac Lab - Final Autonomous Runner (run.py)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

args_cli.headless = True 
args_cli.enable_cameras = True 
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app 


def randomize_cube_safe_zone(scene, env_idx=0):
    import torch
    import numpy as np
    env_ids = torch.tensor([env_idx], dtype=torch.int32, device=scene.device)
    
    green_root = scene["green_table"].data.default_root_state.clone()
    green_x = np.random.uniform(0.20, 0.35)
    green_y = np.random.uniform(0.05, 0.25)
    green_root[env_idx, 0] = green_x
    green_root[env_idx, 1] = green_y
    green_root[env_idx, 2] = 0.025
    green_root[env_idx, :3] += scene.env_origins[env_idx]
    scene["green_table"].write_root_state_to_sim(green_root[env_idx:env_idx+1], env_ids=env_ids)
    
    blue_root = scene["blue_table"].data.default_root_state.clone()
    blue_x = np.random.uniform(0.20, 0.35)
    blue_y = np.random.uniform(-0.25, -0.05)
    blue_root[env_idx, 0] = blue_x
    blue_root[env_idx, 1] = blue_y
    blue_root[env_idx, 2] = 0.025
    blue_root[env_idx, :3] += scene.env_origins[env_idx]
    scene["blue_table"].write_root_state_to_sim(blue_root[env_idx:env_idx+1], env_ids=env_ids)
    
    cube_root = scene["cube"].data.default_root_state.clone()
    cube_root[env_idx, 0] = green_x
    cube_root[env_idx, 1] = green_y
    cube_root[env_idx, 2] = 0.12 # 탁자(0.05) 위로 살짝 떨어지게 (충돌 방지)
    cube_root[env_idx, :3] += scene.env_origins[env_idx]
    scene["cube"].write_root_state_to_sim(cube_root[env_idx:env_idx+1], env_ids=env_ids)

def main():
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.scene import InteractiveScene
    from isaac_lab_map import SO101PickAndPlaceEnvCfg
    from ik_solver import InverseKinematicsTranslator
    
    from transformers import AutoProcessor, AutoModelForVision2Seq
    from peft import PeftModel

    print("=" * 50)
    print(" 🤖 [run.py] 최종 자율 주행 평가 모드")
    print("=" * 50)

    device = "cuda:0"
    model_id = "/mnt/hf_cache/models--openvla--openvla-7b/snapshots/47a0ec7fc4ec123775a391911046cf33cf9ed83f"

    print("[INFO] OpenVLA 베이스 모델 로딩 중...")
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    vla_model = AutoModelForVision2Seq.from_pretrained(
        model_id, 
        torch_dtype=torch.bfloat16, 
        low_cpu_mem_usage=True, 
        use_safetensors=True,
        attn_implementation="eager",
        trust_remote_code=True
    ).to(device)

    lora_path = "../Bullet/saved_weights/vla_lora_Bullet_BC_best"
    if os.path.exists(lora_path):
        print(f"[INFO] 🏆 Bullet DPPO 가중치를 불러옵니다: {lora_path}")
        vla_model = PeftModel.from_pretrained(vla_model, lora_path)
    else:
        print(f"[WARNING] 🚨 가중치가 없습니다: {lora_path}")

    vla_model.eval()

    print("[INFO] Continuous Action Head 가중치를 불러옵니다...")
    action_head = DiffusionActionHead(input_dim=4096, action_dim=6, hidden_dim=256, num_layers=4, num_train_timesteps=100).to(device, dtype=torch.float32)
    head_path = "../Bullet/saved_weights/action_head_Bullet_DPPO_best.pt"
    if os.path.exists(head_path):
        print(f"[INFO] 🎯 Bullet Action Head 가중치를 불러옵니다: {head_path}")
        action_head.load_state_dict(torch.load(head_path, map_location=device, weights_only=True))
    else:
        print(f"[WARNING] 🚨 Action Head 가중치가 없습니다: {head_path}")

    action_head.eval()

    # dataset_stats.json은 한 번만 읽으면 됨 (추론 루프 안에서 반복 로딩 방지)
    if os.path.exists("dataset_stats.json"):
        with open("dataset_stats.json", "r") as f:
            stats = json.load(f)
        q01 = np.array(stats["q01"], dtype=np.float32)
        q99 = np.array(stats["q99"], dtype=np.float32)
    else:
        q01 = np.array([-1.0]*6, dtype=np.float32)
        q99 = np.array([1.0]*6, dtype=np.float32)

    # 🚀 핵심: PEFT 가중치를 병합한 이후에 컴파일해야 합니다!
    print("🚀 인공지능 추론 가속 엔진(Torch Compile)을 예열합니다...")
    # vla_model = torch.compile(vla_model, mode="reduce-overhead")
    # action_head = torch.compile(action_head, mode="reduce-overhead")

    print("[INFO] 시뮬레이션 환경 초기화 중...")
    sim_cfg = SimulationCfg(dt=0.01) 
    sim = SimulationContext(sim_cfg) 
    
    env_cfg = SO101PickAndPlaceEnvCfg() 
    scene = InteractiveScene(env_cfg.scene) 
    
    sim.reset()
    scene.reset()
    randomize_cube_safe_zone(scene, 0)

    for _ in range(10):
        sim.step(render=True)
        scene.update(0.01)

    ik_translator = InverseKinematicsTranslator(robot_entity=scene["robot"], device=sim.device)
    
    print("Start Simulation! VLA 인공지능이 직접 로봇을 제어합니다.")
    
    step = 0
    while simulation_app.is_running():
        # 렌더링 화면 추출
        # 1. 정면 3인칭 카메라
        cam1_tensor = scene.sensors["camera"].data.output["rgb"]
        img1_np = cam1_tensor[0, :, :, :3].cpu().numpy()
        
        # 2. 측면 카메라
        cam2_tensor = scene.sensors["camera_side"].data.output["rgb"]
        img2_np = cam2_tensor[0, :, :, :3].cpu().numpy()
        
        if img1_np.max() <= 1.0: img1_np = img1_np * 255.0
        if img2_np.max() <= 1.0: img2_np = img2_np * 255.0
        img1_np = np.clip(img1_np, 0, 255).astype(np.uint8)
        img2_np = np.clip(img2_np, 0, 255).astype(np.uint8)

        # 모델이 학습할 때 보았던 것과 완전히 동일한 '홀쭉이 압축' 비율로 2개의 뷰를 합성 (480x480)
        img1_resized = cv2.resize(img1_np, (240, 480))
        img2_resized = cv2.resize(img2_np, (240, 480))
        img_np = np.hstack((img1_resized, img2_resized))
        
        # 정중앙에 검은색 경계선 그리기
        cv2.line(img_np, (240, 0), (240, 480), (0, 0, 0), 4)
        
        # 서버(Headless) 환경에서 실시간으로 로봇 시점을 확인하기 위해 기존에 쓰던 파일 경로에 저장
        if True:  # 매 추론 스텝(0.1초, 10Hz)마다 바로바로 저장해서 부드럽게 보여줌
            cv2.imwrite("Screen/Lab_Screen.jpg", cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
        
        # 10Hz 주기로 VLA 인공지능의 예측(Inference) 수행
        if True: # 아까 스텝을 10배 늘렸으므로, 이제 매 루프가 0.1초(10Hz)입니다. 즉시 추론!
            pil_img = Image.fromarray(img_np)
            
            # [Textual Proprioception] 현재 로봇 관절 위치 가져와서 프롬프트에 주입
            current_tensor = scene["robot"].data.joint_pos.clone()
            cj = current_tensor[0, :5].cpu().numpy()
            prompt = f"In: What action should the robot take to pick up the red cube and move it to the blue plate? State: [{cj[0]:.2f}, {cj[1]:.2f}, {cj[2]:.2f}, {cj[3]:.2f}, {cj[4]:.2f}]\nOut:"
            
            inputs = processor(prompt, pil_img, return_tensors="pt")
            for k, v in inputs.items():
                if torch.is_floating_point(v):
                    inputs[k] = v.to(device, dtype=torch.bfloat16)
                else:
                    inputs[k] = v.to(device)
            
            
            with torch.no_grad():
                # [OFT 방식] 더미 토큰 하나를 붙임
                dummy_token = torch.tensor([[29871]], dtype=torch.long).to(device)
                inputs["input_ids"] = torch.cat([inputs["input_ids"], dummy_token], dim=1)
                inputs["attention_mask"] = torch.cat([
                    inputs["attention_mask"], 
                    torch.ones((1, 1), dtype=inputs["attention_mask"].dtype).to(device)
                ], dim=1)
                
                # [BUG FIX] 최신 버전 transformers(4.57.6)에서 bfloat16 연산 중 발생하는 NaN 오버플로우를 float32 강제 연산으로 억제
                with torch.autocast(device_type="cuda", dtype=torch.float32):
                    outputs = vla_model(**inputs, output_hidden_states=True)
                    last_hidden = outputs.hidden_states[-1][:, -1, :]
                
                # [Action Chunking & Temporal Ensembling]
                pred_actions_norm = action_head.sample(last_hidden).cpu().to(torch.float32).numpy()[0]
                
                # Unnormalize
                action = (pred_actions_norm + 1.0) / 2.0 * (q99 - q01) + q01
            
            # [구조 개선] VLA가 뱉어낸 값은 절대 좌표 (Absolute Joints)
            target_joints_rad = action[:5]
            gripper_action = 1.0 if action[5] > 0.0 else -1.0
            
            print(f"🤖 [VLA] 예측된 절대 목표 관절: {target_joints_rad.round(3)} | Grip:{gripper_action:.2f}")

            # 현재 로봇 관절 위치 가져오기 (비교용)
            current_tensor = scene["robot"].data.joint_pos.clone()
            
            # 목표 위치를 곧바로 절대 좌표로 적용
            target_tensor = current_tensor.clone()
            target_tensor[:, :5] = torch.tensor(target_joints_rad, dtype=torch.float32, device=scene.device)
            
            # 그리퍼 처리 (URDF 기준 Open: 0.0 rad, Close: 1.5 rad)
            target_tensor[0, 5] = 1.5 if gripper_action > 0.0 else 0.0
            scene["robot"].set_joint_position_target(target_tensor)

        # 제어 주기 동기화: 학습 시 수집된 10Hz(0.1초) 주기에 맞추어 물리엔진을 10번 스텝시킵니다.
        scene.write_data_to_sim()
        for _ in range(10):
            sim.step(render=False)
            scene.update(0.01)
        sim.render()
        step += 1

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[INFO] ⏹️ 자율 주행 시뮬레이션을 종료합니다.")
    except Exception as e:
        print(f"\n[ERROR] 에러 발생: {e}\n")
    finally:
        simulation_app.close()
