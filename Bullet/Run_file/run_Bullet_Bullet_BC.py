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
import time
import math
import json
import numpy as np
import cv2
import torch
import pybullet as p
import pybullet_data
from PIL import Image

from action_head import DiffusionActionHead

def get_cam_image(cam_pos, target_pos, fov, width=480, height=480, up_vector=[0, 0, 1]):
    view_matrix = p.computeViewMatrix(cameraEyePosition=cam_pos, cameraTargetPosition=target_pos, cameraUpVector=up_vector)
    projection_matrix = p.computeProjectionMatrixFOV(fov=fov, aspect=width/height, nearVal=0.01, farVal=100)
    w, h, rgb, depth, seg = p.getCameraImage(width, height, view_matrix, projection_matrix, renderer=p.ER_BULLET_HARDWARE_OPENGL)
    return rgb[:, :, :3]

def main():
    from transformers import AutoProcessor, AutoModelForVision2Seq
    from peft import PeftModel

    print("=" * 50)
    print(" 🤖 [run_pybullet.py] PyBullet 자율 주행 평가 모드")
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
    vla_model.eval()
    if os.path.exists(lora_path):
        print(f"[INFO] 🏆 Bullet BC 가중치를 불러옵니다: {lora_path}")
        vla_model = PeftModel.from_pretrained(vla_model, lora_path)
    else:
        print(f"[WARNING] 🚨 가중치가 없습니다: {lora_path}")

    vla_model.eval()

    print("[INFO] Continuous Action Head 가중치를 불러옵니다...")
    action_head = DiffusionActionHead(input_dim=4096, action_dim=6, hidden_dim=256, num_layers=4, num_train_timesteps=100).to(device, dtype=torch.float32)
    head_path = "../Bullet/saved_weights/action_head_Bullet_BC_best.pt"
    if os.path.exists(head_path):
        print(f"[INFO] 🎯 Bullet Action Head 가중치를 불러옵니다: {head_path}")
        action_head.load_state_dict(torch.load(head_path, map_location=device, weights_only=True))
    else:
        print(f"[WARNING] 🚨 Action Head 가중치가 없습니다: {head_path}")

    action_head.eval()

    if os.path.exists("dataset_stats.json"):
        with open("dataset_stats.json", "r") as f:
            stats = json.load(f)
        q01 = np.array(stats["q01"], dtype=np.float32)
        q99 = np.array(stats["q99"], dtype=np.float32)
    else:
        q01 = np.array([-1.0]*6, dtype=np.float32)
        q99 = np.array([1.0]*6, dtype=np.float32)

    print("[INFO] PyBullet 시뮬레이션 환경 초기화 중...")
    p.connect(p.DIRECT)
    
    # 🌟 [속도 최적화] SSH 환경에서 GPU 하드웨어 렌더링 활성화 (안 켜면 CPU 렌더링이라 랙 걸림)
    import pkgutil
    egl = pkgutil.get_loader('eglRenderer')
    if egl:
        p.loadPlugin(egl.get_filename(), "_eglRendererPlugin")
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)

    p.loadURDF("plane.urdf")
    
    urdf_path = "../Lab/so101/so_arm101.urdf"
    robot_id = p.loadURDF(urdf_path, basePosition=[0, 0, 0], useFixedBase=True)

    # [데이터 일치] 빨간 큐브 보호색 방지를 위해 출발 접시를 '초록색(Green)'으로 동기화
    visual_shape_green = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.06, 0.06, 0.01], rgbaColor=[0.0, 1.0, 0.0, 1])
    visual_shape_blue = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.06, 0.06, 0.01], rgbaColor=[0.0, 0.0, 1.0, 1])
    visual_shape_cube = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.05, 0.0125, 0.02], rgbaColor=[1.0, 0.0, 0.0, 1])
    collision_shape_cube = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05, 0.0125, 0.02])
    collision_shape_table = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.06, 0.06, 0.01])

    red_x = np.random.uniform(0.20, 0.35)
    red_y = np.random.uniform(0.05, 0.25)
    blue_x = np.random.uniform(0.20, 0.35)
    blue_y = np.random.uniform(-0.25, -0.05)
    
    # [물리 동기화] 큐브 무게 50g(0.05kg)으로 동기화 및 초록 접시 변수명 교체
    green_table = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=collision_shape_table, baseVisualShapeIndex=visual_shape_green, basePosition=[red_x, red_y, 0.025])
    blue_table = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=collision_shape_table, baseVisualShapeIndex=visual_shape_blue, basePosition=[blue_x, blue_y, 0.025])
    cube_id = p.createMultiBody(baseMass=0.05, baseCollisionShapeIndex=collision_shape_cube, baseVisualShapeIndex=visual_shape_cube, basePosition=[red_x, red_y, 0.10])

    p.changeDynamics(cube_id, -1, lateralFriction=5.0, spinningFriction=0.5, rollingFriction=0.1)
    p.changeDynamics(green_table, -1, lateralFriction=5.0)
    p.changeDynamics(blue_table, -1, lateralFriction=5.0)
    for i in range(p.getNumJoints(robot_id)):
        p.changeDynamics(robot_id, i, lateralFriction=5.0, spinningFriction=0.5)

    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    joint_map = {}
    for i in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, i)
        name = info[1].decode("utf-8")
        if name in joint_names:
            joint_map[name] = i

    for _ in range(100):
        p.stepSimulation()

    print("Start Simulation! VLA 인공지능이 직접 로봇을 제어합니다.")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video = cv2.VideoWriter('test_result.mp4', fourcc, 10.0, (1440, 480))

    for step in range(1500):
        if step % 3 == 0:
            img1_np = get_cam_image(cam_pos=[-0.5, -0.25, 0.25], target_pos=[0.25, 0.0, 0.025], fov=47)
            img2_np = get_cam_image(cam_pos=[0.0, 0.6, 0.3], target_pos=[0.25, 0.0, 0.025], fov=47)
            img3_np = get_cam_image(cam_pos=[0.25, 0.0, 0.8], target_pos=[0.25, 0.0, 0.0], fov=47, up_vector=[1, 0, 0])

            img_display = np.hstack((img1_np, img2_np, img3_np))
            cv2.line(img_display, (480, 0), (480, 480), (0, 0, 0), 4)
            cv2.line(img_display, (960, 0), (960, 480), (0, 0, 0), 4)
            
            bgr_display = cv2.cvtColor(img_display, cv2.COLOR_RGB2BGR)
            out_video.write(bgr_display)
            # [기능 추가] 실시간 화면 확인용 이미지 저장
            cv2.imwrite("Screen/Bullet_Screen.jpg", bgr_display)

            img1_resized = cv2.resize(img1_np, (240, 480))
            img2_resized = cv2.resize(img2_np, (240, 480))
            img_input = np.hstack((img1_resized, img2_resized))
            cv2.line(img_input, (240, 0), (240, 480), (0, 0, 0), 4)

            pil_img = Image.fromarray(img_input)
            
            current_joints = []
            for j_name in joint_names:
                if j_name in joint_map:
                    state = p.getJointState(robot_id, joint_map[j_name])[0]
                    current_joints.append(state)
                else:
                    current_joints.append(0.0)
            cj = current_joints[:5]
            
            prompt = f"In: What action should the robot take to pick up the red cube and move it to the blue plate? State: [{cj[0]:.2f}, {cj[1]:.2f}, {cj[2]:.2f}, {cj[3]:.2f}, {cj[4]:.2f}]\nOut:"
            
            inputs = processor(prompt, pil_img, return_tensors="pt")
            for k, v in inputs.items():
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
                
                # [BUG FIX] 최신 버전 transformers(4.57.6)에서 bfloat16 연산 중 발생하는 NaN 오버플로우를 float32 강제 연산으로 억제
                with torch.autocast(device_type="cuda", dtype=torch.float32):
                    outputs = vla_model(**inputs, output_hidden_states=True)
                    last_hidden = outputs.hidden_states[-1][:, -1, :]
                pred_actions_norm = action_head.sample(last_hidden).cpu().to(torch.float32).numpy()[0]
                
                # Unnormalize
                action = (pred_actions_norm + 1.0) / 2.0 * (q99 - q01) + q01
            
            target_joints_rad = action[:5]
            gripper_action = action[5]
            
            print(f"[{step}/300] 🤖 예측된 목표 관절: {target_joints_rad.round(3)} | Grip:{gripper_action:.2f}")

            for i, j_name in enumerate(joint_names[:5]):
                p.setJointMotorControl2(robot_id, joint_map[j_name], p.POSITION_CONTROL, targetPosition=target_joints_rad[i], force=20.0, positionGain=0.05, velocityGain=1.0)
            gripper_angle = 1.5 if gripper_action > 0.0 else 0.0
            p.setJointMotorControl2(robot_id, joint_map["gripper"], p.POSITION_CONTROL, targetPosition=gripper_angle, force=25.0, positionGain=0.05, velocityGain=1.0)

        p.stepSimulation()
        time.sleep(1./100.)

    out_video.release()
    print("\n[INFO] ⏹️ 평가 종료! 'test_result.mp4' 비디오가 저장되었습니다.")

if __name__ == "__main__":
    main()
