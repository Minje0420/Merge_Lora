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
import time
import math
import json
import glob
import numpy as np
import cv2

# 기존 통신 모듈(server_teleop) 사용
from server_teleop import TCPServer

import sapien.core as sapien

def get_cam_image(camera):
    """SAPIEN 카메라에서 RGB 이미지를 가져옵니다."""
    camera.take_picture()
    rgba = camera.get_picture("Color")
    # RGBA (float 0~1) -> RGB (uint8 0~255)
    rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
    return rgb

def look_at_pose(eye, target, up=[0, 0, 1]):
    eye = np.array(eye)
    target = np.array(target)
    up = np.array(up)
    forward = target - eye
    forward = forward / np.linalg.norm(forward)  # X-axis points to target
    left = np.cross(up, forward)
    left = left / np.linalg.norm(left)           # Y-axis points left
    new_up = np.cross(forward, left)             # Z-axis points up
    mat = np.eye(4)
    mat[:3, 0] = forward
    mat[:3, 1] = left
    mat[:3, 2] = new_up
    mat[:3, 3] = eye
    return sapien.Pose(mat)

def randomize_cube_safe_zone(cube, green_table, blue_table):
    """초록 탁자와 파란 탁자, 그리고 큐브의 위치를 무작위로 배치합니다."""
    green_x = np.random.uniform(0.20, 0.35)
    green_y = np.random.uniform(0.05, 0.25)
    green_table.set_pose(sapien.Pose([green_x, green_y, 0.025]))
    
    blue_x = np.random.uniform(0.20, 0.35)
    blue_y = np.random.uniform(-0.25, -0.05)
    blue_table.set_pose(sapien.Pose([blue_x, blue_y, 0.025]))
    
    # 큐브는 초록 탁자 위로 배치
    cube.set_pose(sapien.Pose([green_x, green_y, 0.10]))

def main():
    # 1. SAPIEN 3.0 Scene 초기화
    scene = sapien.Scene()
    scene.set_timestep(1 / 500.0)
    
    scene.set_ambient_light([0.5, 0.5, 0.5])
    scene.add_directional_light([0, 1, -1], [0.8, 0.8, 0.8], shadow=True) # 메인 조명 & 그림자
    scene.add_directional_light([0, -1, -0.5], [0.3, 0.3, 0.3], shadow=False) # 보조 광원 추가
    
    # 바닥(Plane) 추가
    scene.add_ground(altitude=0)
    

    # 3. 탁자와 큐브 생성 (ManiSkill 3.0 / SAPIEN 3 API 고급 그래픽)
    mat_green = sapien.render.RenderMaterial() if hasattr(sapien, "render") else None
    if mat_green: mat_green.base_color = [0.1, 0.6, 0.1, 1.0]; mat_green.roughness = 0.4; mat_green.metallic = 0.05
    mat_blue = sapien.render.RenderMaterial() if hasattr(sapien, "render") else None
    if mat_blue: mat_blue.base_color = [0.1, 0.1, 0.6, 1.0]; mat_blue.roughness = 0.4; mat_blue.metallic = 0.05
    mat_red = sapien.render.RenderMaterial() if hasattr(sapien, "render") else None
    if mat_red: mat_red.base_color = [0.9, 0.1, 0.1, 1.0]; mat_red.roughness = 0.2; mat_red.metallic = 0.1

    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=[0.06, 0.06, 0.01])
    builder.add_box_visual(half_size=[0.06, 0.06, 0.01], material=mat_green if mat_green else [0.0, 1.0, 0.0])
    green_table = builder.build_kinematic(name="green_table")
    
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=[0.06, 0.06, 0.01])
    builder.add_box_visual(half_size=[0.06, 0.06, 0.01], material=mat_blue if mat_blue else [0.0, 0.0, 1.0])
    blue_table = builder.build_kinematic(name="blue_table")
    
    # 큐브 생성 (무게 50g, 마찰력 2.0 세팅 적용)
    builder = scene.create_actor_builder()
    # SAPIEN 3.0 물리 재질: 마찰력 5.0 지정
    phys_mat = scene.create_physical_material(static_friction=5.0, dynamic_friction=5.0, restitution=0.0)
    builder.add_box_collision(half_size=[0.05, 0.0125, 0.02], material=phys_mat, density=2000) # 밀도 2000 -> 무게 200g
    builder.add_box_visual(half_size=[0.05, 0.0125, 0.02], material=mat_red if mat_red else [1.0, 0.0, 0.0])
    cube = builder.build(name="cube")
    
    # 4. 로봇 불러오기 (URDF)
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    robot = loader.load("so101/so_arm101.urdf")
    robot.set_pose(sapien.Pose([0, 0, 0]))
    
    # 로봇 조인트 액추에이터 및 마찰력 세팅
    for link in robot.get_links():
        if "gripper" in link.name or "finger" in link.name:
            for cs in link.get_collision_shapes():
                cs.set_physical_material(phys_mat)

    active_joints = robot.get_active_joints()
    for joint in active_joints:
        if "gripper" in joint.name:
            joint.set_drive_property(stiffness=15.0, damping=2.0) # 부드럽고 쾌적한 조작감을 위한 힘 빼기
        else:
            joint.set_drive_property(stiffness=20.0, damping=2.0)
        
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    joint_map = {j.name: idx for idx, j in enumerate(active_joints) if j.name in joint_names}
    
    # 5. 카메라 세팅 (3대) - 파이불릿과 100% 동일한 Look-At (Eye, Target, Up) 좌표 적용!
    # 정면 카메라
    cam_front = scene.add_camera(name="camera_front", width=480, height=480, fovy=np.deg2rad(47), near=0.01, far=100)
    cam_front.set_entity_pose(look_at_pose(eye=[-0.5, -0.25, 0.25], target=[0.25, 0.0, 0.025]))
    
    # 측면/손목 카메라
    cam_side = scene.add_camera(name="camera_side", width=480, height=480, fovy=np.deg2rad(47), near=0.01, far=100)
    cam_side.set_entity_pose(look_at_pose(eye=[0.0, 0.6, 0.3], target=[0.25, 0.0, 0.025]))
    
    # 탑 뷰 카메라 (UI 화면용) - 위쪽 벡터를 X축([1,0,0])으로 해서 파이불릿과 정확히 회전 방향 일치
    cam_top = scene.add_camera(name="camera_top", width=480, height=480, fovy=np.deg2rad(47), near=0.01, far=100)
    cam_top.set_entity_pose(look_at_pose(eye=[0.25, 0.0, 0.8], target=[0.25, 0.0, 0.0], up=[1, 0, 0]))

    # 데이터 저장 폴더
    DATA_DIR = "maniskill_image/demonstrations"
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # 6. 통신 서버 오픈
    tcp_server = TCPServer(port_action=6000, port_video=6001)
    
    existing_eps = glob.glob(os.path.join(DATA_DIR, "episode_*"))
    episode_count = max([int(os.path.basename(ep).split("_")[1]) for ep in existing_eps]) + 1 if existing_eps else 0

    is_recording = False
    episode_buffer = []
    step = 0
    current_action_saved = None

    print("[ManiSkill] UMI 컨트롤러 통신 대기 중... 로컬 PC에서 umi_device.py를 켜주세요!")
    
    # 처음 시뮬레이터 시작 시 1회 랜덤 배치 실행!
    randomize_cube_safe_zone(cube, green_table, blue_table)
    
    while True:
        action_msg = tcp_server.get_latest_action()
        if action_msg is not None:
            msg_type = action_msg["type"]
            data = action_msg["data"]
            
            if msg_type == "status":
                if data == "RECORD_START":
                    is_recording = True
                    episode_buffer = []
                    print("[ManiSkill] 🔴 녹화 시작!")
                elif data == "RECORD_STOP":
                    is_recording = False
                    print("[ManiSkill] ⏸️ 녹화 중지.")
                elif data == "SAVE":
                    if len(episode_buffer) > 0:
                        import threading
                        def save_thread_func(buffer_copy, current_ep_count):
                            ep_dir = os.path.join(DATA_DIR, f"episode_{current_ep_count:04d}")
                            os.makedirs(ep_dir, exist_ok=True)
                            dataset_info = []
                            for i, frame in enumerate(buffer_copy):
                                img_path = os.path.join(ep_dir, f"frame_{i:04d}.jpg")
                                cv2.imwrite(img_path, cv2.cvtColor(frame["image"], cv2.COLOR_RGB2BGR))
                                dataset_info.append({
                                    "frame_idx": i,
                                    "image_path": img_path,
                                    "joint_state": [float(x) for x in frame["joint_state"]],
                                    "action": [float(x) for x in frame["action"]],
                                    "cube_pos": [0,0,0],
                                    "gripper_pos": [0,0,0]
                                })
                            with open(os.path.join(ep_dir, "data.json"), "w") as f:
                                json.dump(dataset_info, f, indent=4)
                            print(f"\n[ManiSkill] ✅ 에피소드 {current_ep_count} 백그라운드 저장 완료!")

                        buffer_copy = episode_buffer.copy()
                        threading.Thread(target=save_thread_func, args=(buffer_copy, episode_count)).start()
                        print(f"[ManiSkill] 🚀 에피소드 {episode_count} 백그라운드 저장 시작...")
                        episode_count += 1
                        print(f"[ManiSkill] 📊 현재까지 누적 저장된 총 에피소드 개수: {episode_count}개")
                    episode_buffer = []
                    randomize_cube_safe_zone(cube, green_table, blue_table)
                elif data == "DISCARD":
                    episode_buffer = []
                    randomize_cube_safe_zone(cube, green_table, blue_table)
                    print("[ManiSkill] 🗑️ 에피소드 폐기 완료.")
                elif data == "QUIT":
                    break
            elif msg_type == "joint_position":
                if isinstance(data, dict):
                    # SAPIEN 로봇 관절 위치 제어
                    targets = robot.get_qpos()
                    for j_name in joint_names:
                        if j_name in data and j_name in joint_map:
                            idx = joint_map[j_name]
                            angle = data[j_name] * math.pi / 180.0
                            targets[idx] = angle
                    for i, joint in enumerate(robot.get_active_joints()):
                        joint.set_drive_target(targets[i])
                    
                    # 기록용 VLA 포맷 액션
                    current_action_saved = [
                        data.get(j_name, 0.0) * math.pi / 180.0 if j_name != "gripper"
                        else (1.0 if data.get(j_name, 0.0) > 40.0 else -1.0)
                        for j_name in joint_names
                    ]
        
        # 물리 엔진 연산 (충돌 방지를 위해 500Hz로 5번 쪼개서 연산)
        for _ in range(5):
            scene.step()
        scene.update_render()
        time.sleep(1./100.)
        step += 1

        # 33Hz 주기로 이미지 렌더링 및 통신 전송
        if step % 3 == 0:
            img1_np = get_cam_image(cam_front)
            img2_np = get_cam_image(cam_side)
            img3_np = get_cam_image(cam_top)

            # 로컬 PC 스트리밍 송신용 3-View 이미지 합성 (탑뷰 포함)
            img_display = np.hstack((img1_np, img2_np, img3_np))
            cv2.line(img_display, (480, 0), (480, 480), (0, 0, 0), 4)
            cv2.line(img_display, (960, 0), (960, 480), (0, 0, 0), 4)
            tcp_server.send_video(cv2.cvtColor(img_display, cv2.COLOR_RGB2BGR))

            # 학습 데이터 저장용 2-View 압축 (240x480) 이미지 합성 (정면, 측면 2대만 인공지능에게 제공!)
            img1_resized = cv2.resize(img1_np, (240, 480))
            img2_resized = cv2.resize(img2_np, (240, 480))
            img_train = np.hstack((img1_resized, img2_resized))
            cv2.line(img_train, (240, 0), (240, 480), (0, 0, 0), 4)

            if is_recording and current_action_saved is not None:
                current_joints = []
                qpos = robot.get_qpos()
                for j_name in joint_names:
                    if j_name in joint_map:
                        current_joints.append(qpos[joint_map[j_name]])
                    else:
                        current_joints.append(0.0)

                episode_buffer.append({
                    "image": img_train,
                    "joint_state": current_joints,
                    "action": current_action_saved
                })

if __name__ == "__main__":
    main()
