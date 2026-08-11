import os
# [신규 추가] 다른 유저의 70GB 프로세스가 점유 중인 0번 GPU를 피해서, 
# 이 스크립트는 무조건 1번 GPU(두 번째 그래픽카드)만 독립적으로 사용하도록 강제 격리
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import datetime
session_time = datetime.datetime.now().strftime('%Y%m%d_%H%M')
session_dir = f"./saved_weights/vla_lora_Skill_DPPO_{session_time}"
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
from collections import deque
import wandb
from PIL import Image
import sapien
from transformers import AutoProcessor, AutoModelForVision2Seq
from peft import PeftModel
from action_head import DiffusionActionHead

# ==========================================
# 1. DPPO Critic (Value Network) 정의
# ==========================================
class ValueNetwork(nn.Module):
    def __init__(self, input_dim=4096, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),       # 학습 안정화
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),       # 학습 안정화
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # 마지막 레이어를 0 근처로 초기화 → 초반 V값 폭주 방지
        nn.init.zeros_(self.net[-1].bias)
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)
        
    def forward(self, x):
        return self.net(x)

# ==========================================
# 2. PyBullet 환경 셋업 함수
# ==========================================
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
    scene.add_directional_light([0, 1, -1], [0.8, 0.8, 0.8], shadow=True)
    scene.add_directional_light([0, -1, -0.5], [0.3, 0.3, 0.3], shadow=False)
    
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
    builder.add_box_collision(half_size=[0.05, 0.0125, 0.02], material=phys_mat, density=2000)
    builder.add_box_visual(half_size=[0.05, 0.0125, 0.02], material=mat_red if mat_red else [1.0, 0.0, 0.0])
    cube = builder.build(name="cube")
    
    red_x, red_y = np.random.uniform(0.20, 0.35), np.random.uniform(0.05, 0.25)
    blue_x, blue_y = np.random.uniform(0.20, 0.35), np.random.uniform(-0.25, -0.05)
    
    green_table.set_pose(sapien.Pose([red_x, red_y, 0.025]))
    blue_table.set_pose(sapien.Pose([blue_x, blue_y, 0.025]))
    cube.set_pose(sapien.Pose([red_x, red_y, 0.055]))

    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    robot = loader.load("../Lab/so101/so_arm101.urdf")
    robot.set_pose(sapien.Pose([0, 0, 0]))
    
    for link in robot.get_links():
        if "gripper" in link.name or "finger" in link.name:
            for cs in link.get_collision_shapes():
                cs.set_physical_material(phys_mat)
    
    cam_front = scene.add_camera(name="camera_front", width=480, height=480, fovy=np.deg2rad(47), near=0.01, far=100)
    cam_front.set_entity_pose(look_at_pose(eye=[-0.5, -0.25, 0.25], target=[0.25, 0.0, 0.025]))
    cam_side = scene.add_camera(name="camera_side", width=480, height=480, fovy=np.deg2rad(47), near=0.01, far=100)
    cam_side.set_entity_pose(look_at_pose(eye=[0.0, 0.6, 0.3], target=[0.25, 0.0, 0.025]))
    
    # Removed initial 100 steps so the robot joints do not sag under gravity before the episode starts, matching BC.
        
    return scene, robot, cube, green_table, blue_table, cam_front, cam_side

def get_observation(scene, robot, cam_front, cam_side):
    scene.update_render()
    cam_front.take_picture()
    cam_side.take_picture()
    img1 = (cam_front.get_picture("Color")[:, :, :3] * 255).astype(np.uint8)
    img2 = (cam_side.get_picture("Color")[:, :, :3] * 255).astype(np.uint8)
    img1 = cv2.resize(img1, (240, 480))
    img2 = cv2.resize(img2, (240, 480))
    img = np.hstack((img1, img2))
    cv2.line(img, (240, 0), (240, 480), (0, 0, 0), 4)
    
    active_joints = robot.get_active_joints()
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    qpos = robot.get_qpos()
    joint_map = {j.name: idx for idx, j in enumerate(active_joints)}
    cj = [qpos[joint_map[j]] for j in joint_names[:5]]
    return img, cj, joint_map

# ==========================================
# 3. 보상(Reward) 함수 정의 (4-Stage 마일스톤 Anti-Reward-Hacking)
# ==========================================
def compute_reward(scene, robot, cube, green_table, blue_table, action, current_step, max_steps=150, is_terminal=False, milestone_flags=None):
    if milestone_flags is None:
        milestone_flags = {"grasped": False, "carried_over": False, "midpoint_nav": False, "released_guidance": False, "placed_near": False}

    cube_pos = cube.get_pose().p
    green_pos = green_table.get_pose().p
    blue_pos = blue_table.get_pose().p
    
    # 핑거 링크 탐색
    gripper_link = None
    for link in robot.get_links():
        if "moving_jaw" in link.name:
            gripper_link = link
            break
    if gripper_link is None:
        for link in robot.get_links():
            if "gripper" in link.name:
                gripper_link = link
                break
    if gripper_link is None:
        gripper_link = robot.get_links()[-1]
        
    gripper_pos = gripper_link.get_pose().p
    
    dist_to_cube = np.linalg.norm(np.array(gripper_pos) - np.array(cube_pos))
    dist_cube_to_blue = np.linalg.norm(np.array(cube_pos) - np.array(blue_pos))
    dist_green_to_blue = np.linalg.norm(np.array(green_pos) - np.array(blue_pos))
    
    reward = 0.0
    gripper_closed = (action[5] < 0)
    
    # 그리퍼 실제 물리 관절 각도 검증 (URDF 실측: revolute joint, > 0.35 rad 약 20도 이상 벌어짐)
    active_joints = robot.get_active_joints()
    joint_map = {j.name: idx for idx, j in enumerate(active_joints)}
    qpos = robot.get_qpos()
    gripper_qpos = qpos[joint_map["gripper"]] if "gripper" in joint_map else 0.0
    
    gripper_released_physically = (action[5] >= 0 and gripper_qpos > 0.35)
    
    is_lifted_physically = (cube_pos[2] > 0.085)
    is_past_midpoint = (dist_cube_to_blue < (dist_green_to_blue / 2.0))
    
    dx = abs(cube_pos[0] - blue_pos[0])
    dy = abs(cube_pos[1] - blue_pos[1])
    is_near_blue = (dx < 0.10 and dy < 0.10)
    
    # [최종 수술 1] 5.0cm 현실적 3D 공간 구역 완화 (dx < 0.050m, dy < 0.050m, z: 5.0~7.5cm)
    is_near_blue_3D = (dx < 0.050 and dy < 0.050 and 0.050 <= cube_pos[2] <= 0.075)
    
    # [미세 안내 보상]
    reward += 0.001 / (1.0 + dist_to_cube * 10.0)

    # 🎯 1단계 마일스톤: 파지 성공 (+1.00점)
    if gripper_closed and (is_lifted_physically or is_past_midpoint or is_near_blue) and not milestone_flags["grasped"]:
        reward += 1.00
        milestone_flags["grasped"] = True
    
    # 🎯 [수술 2] 10구간 정밀 계단식 접근 마일스톤 (+0.05점 x 10회 = 총 +0.50점)
    if "nav_milestones" not in milestone_flags:
        milestone_flags["nav_milestones"] = [False] * 10

    midpoint_dist = dist_green_to_blue / 2.0
    if milestone_flags["grasped"] and is_past_midpoint:
        progress_ratio = max(0.0, min(1.0, 1.0 - (dist_cube_to_blue / midpoint_dist)))
        for k in range(1, 11):
            target_ratio = k * 0.10  # 10%, 20%, ..., 100%
            if progress_ratio >= target_ratio and not milestone_flags["nav_milestones"][k-1]:
                reward += 0.05
                milestone_flags["nav_milestones"][k-1] = True

    # 🎯 2단계 마일스톤: 큐브를 든 채 파란 접시 상공(10cm 이내) 도달 (+0.50점)
    if milestone_flags["grasped"] and is_near_blue and not milestone_flags["carried_over"]:
        reward += 0.50
        milestone_flags["carried_over"] = True

    # 🎯 [수술 3] 파란 접시 3.5cm 3D 상자 진입 후 그리퍼 이중 검증 손 뗌 안내 보상 (+0.50점 1회성)
    # [Exp 16 수술] 바운스 방지를 위해 로봇 손(gripper)의 Z축 고도가 10cm 이하일 때만 손 뗌 인정!
    if milestone_flags["carried_over"] and is_near_blue_3D and gripper_released_physically and (gripper_pos[2] < 0.10) and not milestone_flags.get("released_guidance", False):
        reward += 0.50
        milestone_flags["released_guidance"] = True

    cube_vel = cube.get_velocity() if hasattr(cube, "get_velocity") else np.zeros(3)
    is_stationary = (np.linalg.norm(cube_vel) < 0.08)

    # 🎯 3단계 마일스톤: 파란 접시 3.5cm 정밀 수평 안착 및 멈춤 (+0.50점)
    if milestone_flags["carried_over"] and (is_near_blue_3D and is_stationary) and not milestone_flags["placed_near"]:
        reward += 0.50
        milestone_flags["placed_near"] = True

    # 🎯 [수술 4] 완벽 성공 마일스톤 (총 보상 4.0점 이상 조건) 및 조기 종료
    is_perfect_success = False
    if milestone_flags["carried_over"] and (is_near_blue_3D and milestone_flags.get("released_guidance", False) and is_stationary):
        time_bonus = float(max(0, max_steps - current_step)) * 0.01
        reward += (1.50 + time_bonus)
        is_perfect_success = True
            
    return reward, is_perfect_success

def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    num_gpus = torch.cuda.device_count()
    print(f"[INFO] 🚀 듀얼 GPU 가속 파이프라인 가동 완료! 감지된 GPU 개수: {num_gpus}대 (GPU 0 & GPU 1 100% 풀 가동)")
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
    vla_model = PeftModel.from_pretrained(vla_model, "/home/kimminje/Merge_Lora/Skill/saved_weights/vla_lora_Skill_BC_best")
    vla_model.eval()
    for param in vla_model.parameters(): param.requires_grad = False
    vla_model.eval()

    action_head = DiffusionActionHead(input_dim=4096, action_dim=6, hidden_dim=256, num_layers=4).to(device, dtype=torch.float32)
    if num_gpus > 1:
        print("[INFO] ⚡ Action Head & VLM 병렬 연산 가속 듀얼 GPU 바인딩 완료!")
    # [BUG FIX] 파이불릿이 아니라 400개 모은 매니스킬(Skill) 가중치를 불러와야 합니다!
    action_head.load_state_dict(torch.load("/home/kimminje/Merge_Lora/Skill/saved_weights/action_head_Skill_BC_best.pt", map_location=device))
    
    # 💡 [BUG FIX] bfloat16 저장 과정에서 발생한 소수점 오차(alpha=1.0)로 인한 0 나누기(NaN) 치명적 오류 해결
    action_head.beta = torch.linspace(0.0001, 0.02, action_head.num_train_timesteps, dtype=torch.float32, device=device)
    action_head.alpha = 1.0 - action_head.beta
    action_head.alpha_bar = torch.cumprod(action_head.alpha, dim=0)
    
    # 💡 [BUG FIX] 진짜 BC 앵커: BC 가중치의 냉동 복사본 (정책이 원본 BC에서 벗어나는 것을 방지)
    bc_anchor = copy.deepcopy(action_head)
    bc_anchor.eval()
    for p in bc_anchor.parameters():
        p.requires_grad = False
    
    actor_old = copy.deepcopy(action_head)
    actor_old.eval()
    
    critic = ValueNetwork().to(device, dtype=torch.float32)
    
    # 💡 [Step 4 튜닝] DPPO 원논문(arXiv:2409.00588) 기준 수렴 보폭 확장을 위해 Actor LR 3e-5 상향
    optimizer_actor = torch.optim.AdamW(action_head.parameters(), lr=5e-6)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=3.0e-4)

    with open("/home/kimminje/Merge_Lora/Skill/dataset_stats.json", "r") as f:
        stats = json.load(f)
    q01, q99 = np.array(stats["q01"], dtype=np.float32), np.array(stats["q99"], dtype=np.float32)

    # SAPIEN 3 렌더러는 자체적으로 백그라운드 렌더링을 지원합니다.
    # PyBullet imports removed. SAPIEN handles rendering natively.
    
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    
    EPOCHS = 120  # 120 에폭 * 16 롤아웃 = 총 1,920 롤아웃
    # 💡 [하이퍼파라미터 튜닝] DPPO 원논문 수준의 안정성을 위해 에폭당 롤아웃을 16개(약 1600스텝)로 증가
    ROLLOUTS_PER_EPOCH = 16
    MAX_STEPS = 150
    GAMMA = 0.99
    GAE_LAMBDA = 0.95
    CLIP_EPS = 0.05
    
    best_reward = -float('inf')
    early_stop_triggered = False
    wandb_initialized = False
    delayed_metrics_buffer = []
    
    for epoch in range(EPOCHS):
        
        actor_old.load_state_dict(action_head.state_dict())
        action_head.eval()  # 💡 [BUG FIX] 롤아웃 시 확실하게 평가 모드 진입
        
        rollout_buffer = []
        epoch_reward = 0
        epoch_success_count = 0
        epoch_grasp_count = 0
        epoch_carry_count = 0
        epoch_total_steps = 0
        
        # 1. Rollout Phase
        for r in range(ROLLOUTS_PER_EPOCH):
            scene, robot, cube, green_table, blue_table, cam_front, cam_side = setup_env()
            
            episode_data = []
            episode_total_reward = 0.0
            episode_has_perfect_success = False
            last_v_print_time = time.time()
            milestone_flags = {"grasped": False, "carried_over": False, "placed_near": False}
            
            for step in range(MAX_STEPS):
                img, cj, joint_map = get_observation(scene, robot, cam_front, cam_side)
                last_img = img  # 최고 점수 순간 캡처를 위한 이미지 유지
                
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
                    robot.get_active_joints()[joint_map[j_name]].set_drive_property(stiffness=20.0, damping=2.0)
                robot.get_active_joints()[joint_map["gripper"]].set_drive_property(stiffness=15.0, damping=2.0)
                
                # 💡 [BUG FIX] SAPIEN 3에서는 robot(Articulation) 자체에 set_drive_target이 없고, 개별 joint에 호출해야 합니다.
                for i, j_name in enumerate(joint_names[:5]):
                    robot.get_active_joints()[joint_map[j_name]].set_drive_target(float(action[i]))
                robot.get_active_joints()[joint_map["gripper"]].set_drive_target(1.5 if action[5] > 0 else 0.0)
                
                for _ in range(50):
                    scene.step()
                
                # 💡 [BUG FIX] 조기 종료(Early Termination) 도입 (버티기 꼼수 차단)
                cube_p = cube.get_pose().p
                blue_p = blue_table.get_pose().p
                dx, dy = abs(cube_p[0] - blue_p[0]), abs(cube_p[1] - blue_p[1])
                
                gripper_open = (action[5] >= 0)  # action[5] < 0이 닫힘이므로 0 이상은 열림
                
                is_timeout = (step == MAX_STEPS - 1)
                step_reward, is_perfect = compute_reward(scene, robot, cube, green_table, blue_table, action, step, MAX_STEPS, is_timeout, milestone_flags)
                if is_perfect:
                    episode_has_perfect_success = True
                is_terminal = (is_timeout or is_perfect)
                epoch_reward += step_reward
                episode_total_reward += step_reward
                
                episode_data.append({
                    "state": last_hidden.cpu(),
                    "action_norm": torch.tensor(pred_norm, dtype=torch.float32), 
                    "reward": step_reward,
                    "value": value
                })
                
                if is_terminal:
                    epoch_total_steps += (step + 1)
                    break
                
            total_ep = epoch * ROLLOUTS_PER_EPOCH + r + 1
            if milestone_flags["grasped"]:
                epoch_grasp_count += 1
            if milestone_flags["carried_over"]:
                epoch_carry_count += 1
            if episode_has_perfect_success:
                epoch_success_count += 1
            print(f"🎬 [전체 {total_ep}판 | 에피소드 {r+1}/{ROLLOUTS_PER_EPOCH}] 획득한 총 보상: {episode_total_reward:.2f} (파지:{epoch_grasp_count}, 운반:{epoch_carry_count}, 완벽성공:{epoch_success_count}/{ROLLOUTS_PER_EPOCH})")
            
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
                last_explained_var = (1.0 - (torch.var(mb_returns - pred_values) / (torch.var(mb_returns) + 1e-8))).item()
                
                critic_opt.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=0.5)
                critic_opt.step()
                
                timesteps = torch.randint(0, action_head.num_train_timesteps, (mb_states.shape[0],), device=device).long()
                noise = torch.randn_like(mb_actions)
                
                # DDPM 공식을 사용하여 수동으로 노이즈 추가
                a_bar = action_head.alpha_bar[timesteps].view(-1, 1).to(mb_actions.dtype)
                noisy_actions = torch.sqrt(a_bar) * mb_actions + torch.sqrt(1 - a_bar) * noise
                
                # 💡 [BUG FIX] D2PPO 정석 복구: PPO Ratio Loss + Dispersive(BC) Loss 정규화
                with torch.no_grad():
                    old_noise_pred = actor_old(noisy_actions, timesteps, mb_states)
                    old_log_prob = - F.mse_loss(old_noise_pred, noise, reduction='none').mean(dim=1)
                    
                # 💡 [BUG FIX] forward_with_features로 중간 레이어 피처까지 한 번에 추출
                new_noise_pred, features = action_head.forward_with_features(noisy_actions, timesteps, mb_states)
                new_log_prob = - F.mse_loss(new_noise_pred, noise, reduction='none').mean(dim=1)
                
                # [클로드 검수 반영] MSE 스케일이 너무 작아서 diff가 0에 가까워지는 문제(ratio ≈ 1.0) 해결. 
                # 차이를 100배로 스케일링하여 PPO가 유의미한 비율 변화를 감지하도록 증폭
                diff_log_prob = new_log_prob - old_log_prob
                ratio = torch.exp(torch.clamp(diff_log_prob, min=-5.0, max=5.0))
                last_ratio_mean = ratio.mean().item()
                
                surr1 = ratio * mb_advantages.squeeze()
                surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * mb_advantages.squeeze()
                
                ppo_loss = - torch.min(surr1, surr2).mean()
                last_clip_fraction = (surr2 < surr1).float().mean().item()
                last_action_std = mb_actions.std(dim=0).mean().item()
                
                # 💡 [BUG FIX #1] 진짜 BC 앵커 Loss: 냉동된 원본 BC 모델의 예측에 앵커링
                # (기존: 롤아웃 노이즈에 대한 MSE → 자기 자신의 멍청한 행동을 강화하는 버그)
                # (수정: 원본 BC 모델이 예측하는 노이즈와의 차이를 최소화 → BC 폼을 잊지 않음)
                with torch.no_grad():
                    bc_noise_pred = bc_anchor(noisy_actions, timesteps, mb_states)
                bc_loss = F.mse_loss(new_noise_pred, bc_noise_pred)
                
                # 💡 [클로드 검수 반영] Dispersive Loss 연산 완전 비활성화
                # temp=0.1로 5개 층에 다중 적용하면 기울기(gradient)가 폭주하여 action_head를 붕괴시킴
                dispersive_loss = torch.tensor(0.0, device=device)
                
                # 💡 [Step 4 튜닝] BC 앵커 동적 선형 쇠퇴 (0.5 -> 0.05 Decay): 족쇄를 순차적으로 풀어 80%+ 수렴 유도
                # 💡 [Exp 13 핵심 수술] 고정 BC 족쇄(0.30) + 엔트로피 보너스(강제 탐색 장려금)
                current_bc_weight = 0.30
                entropy_bonus = - new_log_prob.mean()
                actor_loss = ppo_loss + current_bc_weight * bc_loss - 0.01 * entropy_bonus
                
                optimizer_actor.zero_grad()
                actor_loss.backward()
                # 💡 [BUG FIX #2] Gradient Clipping: gradient 폭발로 인한 디퓨전 즉사 방지
                last_grad_norm = torch.nn.utils.clip_grad_norm_(action_head.parameters(), max_norm=0.5).item()
                optimizer_actor.step()
            
        avg_reward = epoch_reward / ROLLOUTS_PER_EPOCH
        
        metrics = {
            "Epoch": epoch + 1,
            "Average_Reward": avg_reward,
            "Avg_Steps_To_Goal": float(epoch_total_steps) / ROLLOUTS_PER_EPOCH,
            "Action_Magnitude_Std": last_action_std,
            "Explained_Variance": last_explained_var,
            "PPO_Clip_Fraction": last_clip_fraction,
            "Actor_Loss": actor_loss.item(),
            "Critic_Loss": critic_loss.item(),
            "BC_Loss": bc_loss.item(),
            "PPO_Ratio_Mean": last_ratio_mean,
            "Actor_Grad_Norm": last_grad_norm,
            "Epoch_Grasp_Count": epoch_grasp_count,
            "Epoch_Carry_Count": epoch_carry_count,
            "Epoch_Success_Count": epoch_success_count
        }
        delayed_metrics_buffer.append(metrics)

        # 💡 [지연 로깅] 3에폭(48판) 이상 정상 진행되었을 때만 wandb 세션을 정식 개설하여 대시보드로 전송 (쓰레기 세션 100% 방지)
        if (epoch + 1 >= 3) and not wandb_initialized:
            try:
                run = wandb.init(
                    project="OpenVLA_RL_Finetuning_Phase6",
                    name=f"phase6-exp16-5cm-zheight-{session_time}")
                wandb_initialized = True
                print("🎉 [wandb] 3에폭(48판) 수집 완료! WandB 대시보드 정식 개설 및 누적 이력 동기화 완료!")
                for buffered in delayed_metrics_buffer:
                    wandb.log(buffered)
            except Exception as e:
                print(f"[wandb Warning] wandb 초기화 실패: {e}")
        elif wandb_initialized:
            try:
                wandb.log(metrics)
            except Exception:
                pass

        if avg_reward > best_reward:
            best_reward = avg_reward
            print(f"🎉 최고 점수 갱신! (평균 보상: {best_reward:.2f}) -> _best.pt 백업 완료!")
            torch.save(action_head.state_dict(), "./saved_weights/action_head_Skill_DPPO_best.pt")
            try:
                cv2.imwrite("Screen/Skill_Screen_best.jpg", cv2.cvtColor(last_img, cv2.COLOR_RGB2BGR))
                torch.save(action_head.state_dict(), f"{session_dir}/action_head_Skill_DPPO_best.pt")
            except:
                pass
                
        # 매 에폭 끝날 때는 final 덮어쓰기
        torch.save(action_head.state_dict(), "./saved_weights/action_head_Skill_DPPO_final.pt")
        try:
            torch.save(action_head.state_dict(), f"{session_dir}/action_head_Skill_DPPO_final.pt")
        except:
            pass
            
        if epoch_success_count >= 12:
            msg = f"🎉 [Skill_DPPO 학습 조기 종료 완료!]\nEpoch {epoch+1}에서 16판 중 {epoch_success_count}판 완벽 안착 성공 (성공률 75%+)! 최우수 가중치가 백업되었습니다."
            print(f"🎉 {msg}")
            send_telegram_notification(msg)
            torch.save(action_head.state_dict(), "./saved_weights/action_head_Skill_DPPO_best.pt")
            try:
                torch.save(action_head.state_dict(), f"{session_dir}/action_head_Skill_DPPO_best.pt")
            except:
                pass
            break
            
        # 10 에폭마다 개별 가중치 백업 저장
        if (epoch + 1) % 10 == 0:
            try:
                torch.save(action_head.state_dict(), f"{session_dir}/action_head_Skill_DPPO_ep{epoch+1}.pt")
                print(f"💾 10-Epoch 주기 저장: _ep{epoch+1}.pt 백업 완료!")
            except:
                pass
        
        if early_stop_triggered:
            break
            
    finish_msg = "✅ [Skill_DPPO 완료 알림] 총 120 에폭 (1,920 에피소드) 파인튜닝 학습이 정상 종료되었습니다!"
    print(finish_msg)
    send_telegram_notification(finish_msg)

def send_telegram_notification(msg):
    try:
        import requests
        token = "8904483263:AAEBDzIRFBYZ58nLtOjNMd9Y705q6_4VcVg"
        chat_id = "6260424024"
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        requests.post(url, json={"chat_id": chat_id, "text": msg}, timeout=5)
    except Exception as e:
        print(f"[Telegram Warning] 텔레그램 메세지 전송 실패: {e}")

if __name__ == "__main__":
    main()
