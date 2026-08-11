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
import json
from PIL import Image


from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Isaac Lab - UMI Data Collection (run_umi)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

args_cli.headless = True 
args_cli.enable_cameras = True 
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app 

def randomize_cube_safe_zone(scene, env_idx=0):
    env_ids = torch.tensor([env_idx], dtype=torch.int32, device=scene.device)
    
    # 1. 빨간 탁자 (시작 지점) 랜더마이즈 - 왼쪽 구역 (Y: 0.05 ~ 0.25)
    green_root = scene["green_table"].data.default_root_state.clone()
    green_x = np.random.uniform(0.20, 0.35)
    green_y = np.random.uniform(0.05, 0.25)
    green_root[env_idx, 0] = green_x
    green_root[env_idx, 1] = green_y
    green_root[env_idx, 2] = 0.025 # 탁자의 중심 Z 높이
    green_root[env_idx, :3] += scene.env_origins[env_idx]
    scene["green_table"].write_root_state_to_sim(green_root[env_idx:env_idx+1], env_ids=env_ids)
    
    # 2. 파란 탁자 (목표 지점) 랜더마이즈 - 오른쪽 구역 (Y: -0.25 ~ -0.05)
    blue_root = scene["blue_table"].data.default_root_state.clone()
    blue_x = np.random.uniform(0.20, 0.35)
    blue_y = np.random.uniform(-0.25, -0.05)
    blue_root[env_idx, 0] = blue_x
    blue_root[env_idx, 1] = blue_y
    blue_root[env_idx, 2] = 0.025
    blue_root[env_idx, :3] += scene.env_origins[env_idx]
    scene["blue_table"].write_root_state_to_sim(blue_root[env_idx:env_idx+1], env_ids=env_ids)
    
    # 3. 빨간 직사각형 물체 랜더마이즈 - 빨간 탁자 위에 정확히 배치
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
    from server_teleop import TCPServer

    sim_cfg = SimulationCfg(dt=0.01)
    sim = SimulationContext(sim_cfg)
    
    env_cfg = SO101PickAndPlaceEnvCfg()
    scene = InteractiveScene(env_cfg.scene)
    
    sim.reset()
    scene.reset()

    for _ in range(10):
        sim.step(render=True)
        scene.update(0.01)

    # 데이터셋이 예쁘게 저장될 최상위 폴더
    DATA_DIR = "isaac_image/demonstrations"
    os.makedirs(DATA_DIR, exist_ok=True)
    
    ik_translator = InverseKinematicsTranslator(robot_entity=scene["robot"], device=sim.device)
    tcp_server = TCPServer(port_action=6000, port_video=6001)

    print("=" * 50)
    print(" 🚀 [run_umi.py] 데이터 수집 전용 모드 실행 중...")
    print("=" * 50)

    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    
    episode_buffer = []
    
    # 덮어쓰기 방지: 기존 에피소드 폴더들을 스캔하여 가장 높은 번호 다음부터 시작
    import glob
    existing_eps = glob.glob(os.path.join(DATA_DIR, "episode_*"))
    if existing_eps:
        highest_ep = max([int(os.path.basename(ep).split("_")[1]) for ep in existing_eps])
        episode_count = highest_ep + 1
        print(f"[INFO] 기존 데이터 {episode_count}개를 발견했습니다. episode_{episode_count:04d} 부터 저장을 이어갑니다!")
    else:
        episode_count = 0
    is_recording = False
    step = 0
    current_action_saved = None

    while simulation_app.is_running():
        action_msg = tcp_server.get_latest_action()
        
        if action_msg is not None:
            msg_type = action_msg["type"]
            data = action_msg["data"]
            
            # =================================================================
            # [요구사항 1] 상태 전환(Status) 통신 처리 - 에피소드 구분
            # =================================================================
            if msg_type == "status":
                if data == "RECORD_START":
                    is_recording = True
                    episode_buffer = []
                    print("\n[Server] 🔴 녹화 시작! (로봇이 타겟을 향해 움직입니다)")
                    
                elif data == "RECORD_STOP":
                    is_recording = False
                    print("[Server] ⏸️ 녹화 중지. 데이터를 확인할 차례입니다.")
                    print("  👉 저장: [Enter] / 취소(폐기): [Backspace]")
                    
                elif data == "SAVE":
                    if len(episode_buffer) > 0:
                        ep_dir = os.path.join(DATA_DIR, f"episode_{episode_count:04d}")
                        os.makedirs(ep_dir, exist_ok=True)
                        
                        # JSON 형식으로 메타데이터 및 액션/상태 동기화 저장
                        dataset_info = []
                        for i, frame_data in enumerate(episode_buffer):
                            img_path = os.path.join(ep_dir, f"frame_{i:04d}.jpg")
                            # 시각 정보 저장
                            cv2.imwrite(img_path, cv2.cvtColor(frame_data["image"], cv2.COLOR_RGB2BGR))
                            
                            dataset_info.append({
                                "frame_idx": i,
                                "image_path": img_path,
                                "joint_state": frame_data["joint_state"],
                                "action": frame_data["action"],
                                "cube_pos": frame_data["cube_pos"],
                                "gripper_pos": frame_data["gripper_pos"]
                            })
                        
                        with open(os.path.join(ep_dir, "data.json"), "w") as f:
                            json.dump(dataset_info, f, indent=4)
                            
                        print(f"[Server] ✅ 에피소드 {episode_count} 저장 완료! (총 {len(episode_buffer)} 프레임)")
                        episode_count += 1
                        print(f"[Server] 📊 현재까지 누적된 총 데이터 개수: {episode_count}개")
                        
                    episode_buffer = []
                    randomize_cube_safe_zone(scene, 0)
                    print("[Server] 🎲 큐브가 안전 구역 내에 무작위로 재배치되었습니다. 다음 에피소드 준비 완료!")
                    
                elif data == "DISCARD":
                    episode_buffer = []
                    randomize_cube_safe_zone(scene, 0)
                    print("[Server] 🗑️ 에피소드 폐기 완료. 큐브가 재배치되었습니다.")
                    
                elif data == "TRAIN":
                    print("\n[Server] 🚀 T키 입력 감지! 데이터 수집을 무사히 마치고 모방 학습 단계로 넘어갑니다.")
                    break
                    
                elif data == "QUIT":
                    print("\n[Server] 🛑 클라이언트에서 종료(q) 신호를 보냈습니다. 서버를 안전하게 종료합니다.")
                    break
                    
            # =================================================================
            # 로봇 제어(Control) 통신 처리
            # =================================================================
            elif msg_type == "joint_position":
                target_tensor = scene["robot"].data.joint_pos.clone()
                if isinstance(data, dict):
                    for i, j_name in enumerate(joint_names):
                        if j_name in data:
                            target_tensor[:, i] = data[j_name] * math.pi / 180.0
                scene["robot"].set_joint_position_target(target_tensor)
                # ✅ FIX(BUG#1 예방): action을 radian 리스트로 변환하여 저장
                # 기존에는 degree dict 그대로 저장 → joint_state(radian)와 단위 불일치 발생
                if isinstance(data, dict):
                    current_action_saved = [
                        data.get(j_name, 0.0) * math.pi / 180.0 if j_name != "gripper"
                        else (1.0 if data.get(j_name, 0.0) > 40.0 else -1.0)
                        for j_name in joint_names
                    ]
                else:
                    current_action_saved = data
                
            elif msg_type == "vla_absolute_action":
                target_tensor = scene["robot"].data.joint_pos.clone()
                if isinstance(data, list) and len(data) == 6:
                    # AI가 보낸 절대 좌표 (Radians)
                    raw_target = torch.tensor(data[:5], dtype=torch.float32, device=target_tensor.device)
                    
                    # 💥 Jitter 방지용 EMA(지수 이동 평균) 필터 적용 (현재 위치에서 부드럽게 목표로 이동)
                    # 알파값이 작을수록 부드럽지만 느림 (0.1 ~ 0.2 권장)
                    target_tensor[:, :5] = 0.15 * raw_target + 0.85 * target_tensor[:, :5]
                    target_tensor[:, 5] = data[5] # 그리퍼는 그대로 적용
                    
                scene["robot"].set_joint_position_target(target_tensor)
                current_action_saved = target_tensor[0].cpu().numpy().tolist() # 기록용 최신 액션 갱신
            elif msg_type == "delta_pose":
                if isinstance(data, list):
                    data = np.array(data, dtype=np.float32)
                current_joints = scene["robot"].data.joint_pos 
                target_angles = ik_translator.translate_to_joints(data, current_joints)
                scene["robot"].set_joint_position_target(target_angles)
                current_action_saved = data.tolist()

        scene.write_data_to_sim()
        sim.step(render=True)
        scene.update(0.01)
        
        import time
        loop_start_time = time.time()

        # 렌더링 화면 추출
        # 1. 정면 3인칭 카메라
        cam1_tensor = scene.sensors["camera"].data.output["rgb"]
        img1_np = cam1_tensor[0, :, :, :3].cpu().numpy()
        
        # 2. 측면 카메라 (이제 왼쪽 측면)
        cam2_tensor = scene.sensors["camera_side"].data.output["rgb"]
        img2_np = cam2_tensor[0, :, :, :3].cpu().numpy()

        # 3. 탑뷰 카메라 (디스플레이 전용)
        cam3_tensor = scene.sensors["camera_top"].data.output["rgb"]
        img3_np = cam3_tensor[0, :, :, :3].cpu().numpy()
        
        if img1_np.max() <= 1.0: img1_np = (img1_np * 255.0)
        if img2_np.max() <= 1.0: img2_np = (img2_np * 255.0)
        if img3_np.max() <= 1.0: img3_np = (img3_np * 255.0)
        
        img1_np = np.clip(img1_np, 0, 255).astype(np.uint8)
        img2_np = np.clip(img2_np, 0, 255).astype(np.uint8)
        img3_np = np.clip(img3_np, 0, 255).astype(np.uint8)

        # [디스플레이용 - 3-View 1440x480] 시뮬레이션 전송용 (학습에 저장 안 됨!)
        # 네트워크 대역폭(지연) 절약을 위해 100Hz 렌더링 중 33Hz(3번에 1번)만 전송
        if step % 3 == 0:
            img_display = np.hstack((img1_np, img2_np, img3_np))
            cv2.line(img_display, (480, 0), (480, 480), (0, 0, 0), 4) # 정면과 측면 사이 선
            cv2.line(img_display, (960, 0), (960, 480), (0, 0, 0), 4) # 측면과 탑뷰 사이 선
            sim_img_bgr = cv2.cvtColor(img_display, cv2.COLOR_RGB2BGR)
            tcp_server.send_video(sim_img_bgr)
        
        # [저장용 - 2-View 찌그러진 480x480] VLA 모델 크롭 방지용 홀쭉이 압축 버전
        img1_resized = cv2.resize(img1_np, (240, 480))
        img2_resized = cv2.resize(img2_np, (240, 480))
        img_save = np.hstack((img1_resized, img2_resized))
        cv2.line(img_save, (240, 0), (240, 480), (0, 0, 0), 4) # 압축된 비율에 맞춘 검은 선

        # [속도 조절] 물리엔진(0.01초)이 현실 시간보다 너무 빨리 돌지 않도록 100Hz(10ms) 강제 동기화
        elapsed = time.time() - loop_start_time
        if elapsed < 0.01:
            time.sleep(0.01 - elapsed)
        
        # =================================================================
        # [요구사항 3, 4, 5] 10Hz 제어 주파수 및 시간 완벽 동기화 기록
        # =================================================================
        if is_recording and (step % 10 == 0):
            # 오직 서버 측에서! 이미지, 로봇 진짜 관절, 내린 액션을 정확히 한 타임스탬프로 묶음
            robot_joints = scene["robot"].data.joint_pos[0].cpu().numpy().tolist()
            gripper_pos = scene["robot"].data.body_pos_w[0, -1, :].cpu().numpy().tolist()
            cube_pos = scene["cube"].data.root_pos_w[0, :3].cpu().numpy().tolist()
            
            if current_action_saved is None:
                current_action_saved = robot_joints 
                
            episode_buffer.append({
                "image": img_save.copy(), # 안전한 480x480 이미지만 데이터셋에 저장!
                "joint_state": robot_joints,
                "action": current_action_saved,
                "gripper_pos": gripper_pos,
                "cube_pos": cube_pos
            })

        step += 1

if __name__ == "__main__":
    main()
