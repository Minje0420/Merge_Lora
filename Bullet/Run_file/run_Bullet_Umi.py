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
import pybullet as p
import pybullet_data

# 기존 my_robot_project 폴더에 있는 통신 모듈(server_teleop)을 그대로 가져다 씁니다.
from server_teleop import TCPServer

def get_cam_image(cam_pos, target_pos, fov, width=480, height=480, up_vector=[0, 0, 1]):
    view_matrix = p.computeViewMatrix(cameraEyePosition=cam_pos, cameraTargetPosition=target_pos, cameraUpVector=up_vector)
    projection_matrix = p.computeProjectionMatrixFOV(fov=fov, aspect=width/height, nearVal=0.01, farVal=100)
    # PyBullet의 OpenGL 렌더러를 사용해 빠르고 깔끔하게 이미지를 렌더링합니다.
    w, h, rgb, depth, seg = p.getCameraImage(width, height, view_matrix, projection_matrix, renderer=p.ER_BULLET_HARDWARE_OPENGL)
    return rgb[:, :, :3]

def randomize_cube_safe_zone(cube_id, green_table, blue_table):
    # 1. 초록 탁자 랜더마이즈
    green_x = np.random.uniform(0.20, 0.35)
    green_y = np.random.uniform(0.05, 0.25)
    p.resetBasePositionAndOrientation(green_table, [green_x, green_y, 0.025], [0,0,0,1])
    
    # 2. 파란 탁자 랜더마이즈
    blue_x = np.random.uniform(0.20, 0.35)
    blue_y = np.random.uniform(-0.25, -0.05)
    p.resetBasePositionAndOrientation(blue_table, [blue_x, blue_y, 0.025], [0,0,0,1])
    
    # 3. 큐브는 초록 탁자 위에서 시작
    p.resetBasePositionAndOrientation(cube_id, [green_x, green_y, 0.10], [0,0,0,1])

def main():
    # 서버 화면이 없으므로 무조건 DIRECT 모드
    p.connect(p.DIRECT)
    
    # 🌟 [속도 최적화] SSH 환경에서 GPU 하드웨어 렌더링 활성화 (안 켜면 CPU 렌더링이라 랙 걸림)
    import pkgutil
    egl = pkgutil.get_loader('eglRenderer')
    if egl:
        p.loadPlugin(egl.get_filename(), "_eglRendererPlugin")

    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)

    p.loadURDF("plane.urdf")
    
    # 기존 프로젝트에 있는 로봇 URDF 그대로 불러오기
    urdf_path = "../Lab/so101/so_arm101.urdf"
    robot_id = p.loadURDF(urdf_path, basePosition=[0, 0, 0], useFixedBase=True)

    # Isaac Sim 환경의 탁자 2개와 큐브를 PyBullet 코드로 똑같이 복제
    # 💡 [비전 최적화] 출발 접시를 큐브(빨강)와 대비되는 초록색(Green)으로 변경하여 보호색(Camouflage) 문제 해결
    visual_shape_green = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.06, 0.06, 0.01], rgbaColor=[0.0, 1.0, 0.0, 1])
    visual_shape_blue = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.06, 0.06, 0.01], rgbaColor=[0.0, 0.0, 1.0, 1])
    visual_shape_cube = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.05, 0.0125, 0.02], rgbaColor=[1.0, 0.0, 0.0, 1])
    collision_shape_cube = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05, 0.0125, 0.02])
    collision_shape_table = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.06, 0.06, 0.01])

    green_table = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=collision_shape_table, baseVisualShapeIndex=visual_shape_green, basePosition=[0.25, 0.2, 0.025])
    blue_table = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=collision_shape_table, baseVisualShapeIndex=visual_shape_blue, basePosition=[0.25, -0.2, 0.025])
    cube_id = p.createMultiBody(baseMass=0.05, baseCollisionShapeIndex=collision_shape_cube, baseVisualShapeIndex=visual_shape_cube, basePosition=[0.25, 0.2, 0.10])

    # 🌟 [마찰력 5배 증가] 기본 마찰력(약 0.5)을 2.5로 상향
    p.changeDynamics(cube_id, -1, lateralFriction=2.5, spinningFriction=0.1, rollingFriction=0.1)
    p.changeDynamics(green_table, -1, lateralFriction=2.5)
    p.changeDynamics(blue_table, -1, lateralFriction=2.5)
    
    # 그리퍼(손가락) 링크의 마찰력도 5배 증가시켜서 미끄러짐 방지
    for i in range(p.getNumJoints(robot_id)):
        p.changeDynamics(robot_id, i, lateralFriction=2.5)

    # PyBullet 내부 조인트 인덱 매핑
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    joint_map = {}
    for i in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, i)
        name = info[1].decode("utf-8")
        if name in joint_names:
            joint_map[name] = i

    DATA_DIR = "pybullet_image/demonstrations"
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # 원격 조종을 위한 TCP 서버 오픈 (포트 번호 완전 동일)
    tcp_server = TCPServer(port_action=6000, port_video=6001)

    existing_eps = glob.glob(os.path.join(DATA_DIR, "episode_*"))
    if existing_eps:
        highest_ep = max([int(os.path.basename(ep).split("_")[1]) for ep in existing_eps])
        episode_count = highest_ep + 1
    else:
        episode_count = 0

    is_recording = False
    episode_buffer = []
    step = 0
    current_action_saved = None

    print("[PyBullet] UMI 컨트롤러 통신 대기 중... 로컬 PC에서 umi_device.py를 켜주세요!")

    while True:
        action_msg = tcp_server.get_latest_action()
        if action_msg is not None:
            msg_type = action_msg["type"]
            data = action_msg["data"]
            
            if msg_type == "status":
                if data == "RECORD_START":
                    is_recording = True
                    episode_buffer = []
                    print("[PyBullet] 🔴 녹화 시작!")
                elif data == "RECORD_STOP":
                    is_recording = False
                    print("[PyBullet] ⏸️ 녹화 중지.")
                elif data == "SAVE":
                    if len(episode_buffer) > 0:
                        ep_dir = os.path.join(DATA_DIR, f"episode_{episode_count:04d}")
                        os.makedirs(ep_dir, exist_ok=True)
                        dataset_info = []
                        for i, frame in enumerate(episode_buffer):
                            img_path = os.path.join(ep_dir, f"frame_{i:04d}.jpg")
                            cv2.imwrite(img_path, cv2.cvtColor(frame["image"], cv2.COLOR_RGB2BGR))
                            dataset_info.append({
                                "frame_idx": i,
                                "image_path": img_path,
                                "joint_state": frame["joint_state"],
                                "action": frame["action"],
                                "cube_pos": [0,0,0],
                                "gripper_pos": [0,0,0]
                            })
                        with open(os.path.join(ep_dir, "data.json"), "w") as f:
                            json.dump(dataset_info, f, indent=4)
                        print(f"[PyBullet] ✅ 에피소드 {episode_count} 저장 완료!")
                        episode_count += 1
                    episode_buffer = []
                    randomize_cube_safe_zone(cube_id, green_table, blue_table)
                elif data == "DISCARD":
                    episode_buffer = []
                    randomize_cube_safe_zone(cube_id, green_table, blue_table)
                    print("[PyBullet] 🗑️ 에피소드 폐기 완료.")
                elif data == "QUIT":
                    break
            elif msg_type == "joint_position":
                if isinstance(data, dict):
                    # PyBullet 로봇 관절 모터 제어
                    for j_name in joint_names:
                        if j_name in data and j_name in joint_map:
                            angle = data[j_name] * math.pi / 180.0
                            # 그리퍼는 PyBullet 특성에 맞게 열림/닫힘 각도 매핑 (1.5 라디안으로 크게 열리게 수정)
                            if j_name == "gripper":
                                angle = 1.5 if data.get(j_name, 0.0) > 40.0 else 0.0 
                                motor_force = 25.0
                                pos_gain = 0.065  # 💡 [물리 최적화] 발작 방지를 위해 원본(0.05) 대비 30% 상향으로 안정화
                            else:
                                motor_force = 20.0
                                pos_gain = 0.05
                            # 🌟 [제어기 추가] PD 제어기(Gain)를 달아서 너무 딱딱하게 충돌하지 않도록 부드러운 스프링 역할을 줌
                            p.setJointMotorControl2(robot_id, joint_map[j_name], p.POSITION_CONTROL, targetPosition=angle, force=motor_force, positionGain=pos_gain, velocityGain=1.0)
                    
                    # 기록용 VLA 포맷 액션 (기존 코드와 완벽히 동일한 수식)
                    current_action_saved = [
                        data.get(j_name, 0.0) * math.pi / 180.0 if j_name != "gripper"
                        else (1.0 if data.get(j_name, 0.0) > 40.0 else -1.0)
                        for j_name in joint_names
                    ]
        
        # 물리 엔진 연산 (에러 안나고 매우 빠름)
        p.stepSimulation()
        time.sleep(1./100.) # 루프 속도 조절
        step += 1

        # 33Hz 주기로 이미지 렌더링 및 통신 전송
        if step % 3 == 0:
            # 기존 Isaac Sim과 완벽히 동일한 시야각(FOV=47)으로 맞춰서 크기감 통일
            # 정면 카메라 (Front)
            img1_np = get_cam_image(cam_pos=[-0.5, -0.25, 0.25], target_pos=[0.25, 0.0, 0.025], fov=47)
            # 측면 카메라 (Side) - 왼쪽에서 내다보는 뷰
            img2_np = get_cam_image(cam_pos=[0.0, 0.6, 0.3], target_pos=[0.25, 0.0, 0.025], fov=47)
            # 탑뷰 (Top) - 반시계 방향 90도 회전을 위해 UpVector를 X축([1, 0, 0])으로 변경
            img3_np = get_cam_image(cam_pos=[0.25, 0.0, 0.8], target_pos=[0.25, 0.0, 0.0], fov=47, up_vector=[1, 0, 0])

            # 로컬 PC 스트리밍 송신용 3-View 이미지 합성
            img_display = np.hstack((img1_np, img2_np, img3_np))
            cv2.line(img_display, (480, 0), (480, 480), (0, 0, 0), 4)
            cv2.line(img_display, (960, 0), (960, 480), (0, 0, 0), 4)
            tcp_server.send_video(cv2.cvtColor(img_display, cv2.COLOR_RGB2BGR))

            # 학습 데이터 저장용 2-View 압축 (240x480) 이미지 합성
            img1_resized = cv2.resize(img1_np, (240, 480))
            img2_resized = cv2.resize(img2_np, (240, 480))
            img_train = np.hstack((img1_resized, img2_resized))
            cv2.line(img_train, (240, 0), (240, 480), (0, 0, 0), 4)

            # 데이터가 기록 중일 때만 버퍼에 추가
            if is_recording and current_action_saved is not None:
                current_joints = []
                for j_name in joint_names:
                    if j_name in joint_map:
                        state = p.getJointState(robot_id, joint_map[j_name])[0]
                        current_joints.append(state)
                    else:
                        current_joints.append(0.0)

                episode_buffer.append({
                    "image": img_train,
                    "joint_state": current_joints,
                    "action": current_action_saved
                })

if __name__ == "__main__":
    main()
