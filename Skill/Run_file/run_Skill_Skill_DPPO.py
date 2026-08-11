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
from PIL import Image

import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
from peft import PeftModel

from action_head import DiffusionActionHead
import sapien.core as sapien
import sapien.utils.viewer as sapien_viewer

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

def setup_env():
    scene = sapien.Scene()
    scene.set_timestep(1 / 500.0)
    
    scene.set_ambient_light([0.5, 0.5, 0.5])
    scene.add_directional_light([0, 1, -1], [0.8, 0.8, 0.8], shadow=True) # 메인 조명 & 그림자
    scene.add_directional_light([0, -1, -0.5], [0.3, 0.3, 0.3], shadow=False) # 보조 광원 추가
    
    scene.add_ground(altitude=0)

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
    
    builder = scene.create_actor_builder()
    phys_mat = scene.create_physical_material(static_friction=5.0, dynamic_friction=5.0, restitution=0.0)
    builder.add_box_collision(half_size=[0.05, 0.0125, 0.02], material=phys_mat, density=2000) # 밀도 2000 -> 무게 200g
    builder.add_box_visual(half_size=[0.05, 0.0125, 0.02], material=mat_red if mat_red else [1.0, 0.0, 0.0])
    cube = builder.build(name="cube")
    
    red_x, red_y = 0.25, 0.15
    blue_x, blue_y = 0.25, -0.15
    
    green_table.set_pose(sapien.Pose([red_x, red_y, 0.025]))
    blue_table.set_pose(sapien.Pose([blue_x, blue_y, 0.025]))
    cube.set_pose(sapien.Pose([red_x, red_y, 0.10]))

    # 로봇 추가
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    robot = loader.load("so101/so_arm101.urdf")
    robot.set_pose(sapien.Pose([0, 0, 0]))
    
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
        
    # 카메라 세팅
    cam_front = scene.add_camera(name="camera_front", width=480, height=480, fovy=np.deg2rad(47), near=0.01, far=100)
    cam_front.set_entity_pose(look_at_pose(eye=[-0.5, -0.25, 0.25], target=[0.25, 0.0, 0.025]))
    
    cam_side = scene.add_camera(name="camera_side", width=480, height=480, fovy=np.deg2rad(47), near=0.01, far=100)
    cam_side.set_entity_pose(look_at_pose(eye=[0.0, 0.6, 0.3], target=[0.25, 0.0, 0.025]))
    
    return scene, robot, cam_front, cam_side

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("==================================================")
    print("1. Loading OpenVLA (7B) in bfloat16...")
    print("==================================================")
    processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)
    vla_model = AutoModelForVision2Seq.from_pretrained(
        "openvla/openvla-7b",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)

    lora_path = os.path.join(
        _base_dir, "saved_weights", "vla_lora_Skill_BC_best"
    )
    if os.path.exists(lora_path):
        print(f"[INFO] 🏆 Skill DPPO 가중치를 불러옵니다: {lora_path}")
        vla_model = PeftModel.from_pretrained(vla_model, lora_path)
    else:
        print(f"[WARNING] 🚨 가중치가 없습니다: {lora_path}")

    vla_model.eval()

    print("[INFO] Continuous Action Head 가중치를 불러옵니다...")
    action_head = DiffusionActionHead(input_dim=4096, action_dim=6, hidden_dim=256, num_layers=4, num_train_timesteps=100).to(device, dtype=torch.float32)
    head_path = os.path.join(
        _base_dir, "saved_weights", "action_head_Skill_DPPO_best.pt"
    )
    if os.path.exists(head_path):
        print(f"[INFO] 🎯 Skill Action Head 가중치를 불러옵니다: {head_path}")
        action_head.load_state_dict(torch.load(head_path, map_location=device, weights_only=True))
    else:
        print(f"[WARNING] 🚨 Action Head 가중치가 없습니다: {head_path}")

    action_head.eval()

    # 정규화 파라미터 로드
    # Skill 정책은 반드시 Skill 데이터의 정규화 통계를 사용해야 합니다.
    stats_path = os.path.join(_base_dir, "dataset_stats.json")
    if os.path.exists(stats_path):
        with open(stats_path, "r") as f:
            stats = json.load(f)
        q01 = np.array(stats["q01"], dtype=np.float32)
        q99 = np.array(stats["q99"], dtype=np.float32)
    else:
        q01 = np.zeros(6, dtype=np.float32)
        q99 = np.ones(6, dtype=np.float32)

    print("==================================================")
    print("2. Starting SAPIEN 3 Environment (ManiSkill)...")
    print("==================================================")
    scene, robot, cam_front, cam_side = setup_env()
    
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    active_joints = robot.get_active_joints()
    joint_map = {j.name: idx for idx, j in enumerate(active_joints) if j.name in joint_names}
    
    step = 0
    while True:
        # 카메라 렌더링
        scene.update_render()
        cam_front.take_picture()
        cam_side.take_picture()
        
        img1 = (cam_front.get_picture("Color")[:, :, :3] * 255).astype(np.uint8)
        img2 = (cam_side.get_picture("Color")[:, :, :3] * 255).astype(np.uint8)
        
        # OpenVLA 모델 추론은 10스텝(10Hz) 마다 수행
        if step % 10 == 0:
            img1_resized = cv2.resize(img1, (240, 480))
            img2_resized = cv2.resize(img2, (240, 480))
            img_np = np.hstack((img1_resized, img2_resized))
            cv2.line(img_np, (240, 0), (240, 480), (0, 0, 0), 4)
            
            # Headless 서버용 실시간 이미지 저장
            cv2.imwrite("Screen/Skill_Screen.jpg", cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))

            qpos = robot.get_qpos()
            cj = [qpos[joint_map[j]] for j in joint_names[:5]]

            prompt = f"In: What action should the robot take to pick up the red cube and move it to the blue plate? State: [{cj[0]:.2f}, {cj[1]:.2f}, {cj[2]:.2f}, {cj[3]:.2f}, {cj[4]:.2f}]\nOut:"
            
            pil_img = Image.fromarray(img_np)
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
                
                with torch.autocast(device_type="cuda", dtype=torch.float32):
                    outputs = vla_model(**inputs, output_hidden_states=True)
                    last_hidden = outputs.hidden_states[-1][:, -1, :]
                
                pred_actions_norm = action_head.sample(last_hidden).cpu().to(torch.float32).numpy()[0]
                action = (pred_actions_norm + 1.0) / 2.0 * (q99 - q01) + q01
            
            target_joints_rad = action[:5]
            gripper_action = 1.0 if action[5] > 0.0 else -1.0
            
            print(f"🤖 [VLA] 예측된 목표 관절: {np.round(target_joints_rad, 3)} | Grip: {gripper_action}")
            
            targets = robot.get_qpos()
            for i, j_name in enumerate(joint_names[:5]):
                targets[joint_map[j_name]] = target_joints_rad[i]
            targets[joint_map["gripper"]] = 1.5 if gripper_action > 0.0 else 0.0
            
            for j_idx, joint in enumerate(active_joints):
                joint.set_drive_target(targets[j_idx])
        # 충돌 폭발 방지를 위해 500Hz 연산
        for _ in range(5):
            scene.step()
        step += 1

if __name__ == "__main__":
    main()
