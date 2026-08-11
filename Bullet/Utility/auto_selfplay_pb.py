import sys, os, time, math, json
import numpy as np, cv2, torch
import pybullet as p, pybullet_data
from PIL import Image

sys.path.insert(0, os.path.abspath("../Lab"))
from action_head import DiffusionActionHead
from transformers import AutoProcessor, AutoModelForVision2Seq
from peft import PeftModel

def get_cam_image(cam_pos, target_pos, fov, width=480, height=480, up_vector=[0, 0, 1]):
    view_matrix = p.computeViewMatrix(cameraEyePosition=cam_pos, cameraTargetPosition=target_pos, cameraUpVector=up_vector)
    projection_matrix = p.computeProjectionMatrixFOV(fov=fov, aspect=width/height, nearVal=0.01, farVal=100)
    w, h, rgb, depth, seg = p.getCameraImage(width, height, view_matrix, projection_matrix, renderer=p.ER_BULLET_HARDWARE_OPENGL)
    return rgb[:, :, :3]

def main():
    print("=" * 50)
    print(" 🤖 [PyBullet] 자가 진화(Self-Play) 자동 수집기 실행")
    print("=" * 50)
    
    device = "cuda:0"
    os.environ["HF_HOME"] = "./vla_cache"
    model_id = "openvla/openvla-7b"
    
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    vla_model = AutoModelForVision2Seq.from_pretrained(model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True).to(device)
    
    pb_best_weights_path = "./saved_weights/vla_lora_Bullet_BC_best"
    if os.path.exists(pb_best_weights_path):
        vla_model = PeftModel.from_pretrained(vla_model, pb_best_weights_path).merge_and_unload()
    else:
        print("[ERROR] 학습된 가중치가 없습니다! 학습을 먼저 완료해주세요.")
        return

    action_head = DiffusionActionHead(input_dim=4096, action_dim=6, hidden_dim=256, num_layers=4, num_train_timesteps=100).to(device, dtype=torch.bfloat16)
    action_head.load_state_dict(torch.load("./saved_weights/action_head_Bullet_BC_best.pt", map_location=device, weights_only=True))
    action_head.eval()

    with open("dataset_stats.json", "r") as f:
        stats = json.load(f)
    q01, q99 = np.array(stats["q01"], dtype=np.float32), np.array(stats["q99"], dtype=np.float32)

    p.connect(p.DIRECT)
    import pkgutil
    if pkgutil.get_loader('eglRenderer'): p.loadPlugin(pkgutil.get_loader('eglRenderer').get_filename(), "_eglRendererPlugin")
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)

    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF("../Lab/so101/so_arm101.urdf", basePosition=[0, 0, 0], useFixedBase=True)
    
    col_cube = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05, 0.0125, 0.02])
    col_table = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.06, 0.06, 0.01])
    
    red_table = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col_table, basePosition=[0.25, 0.2, 0.025])
    blue_table = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col_table, basePosition=[0.25, -0.2, 0.025])
    cube_id = p.createMultiBody(baseMass=0.01, baseCollisionShapeIndex=col_cube, basePosition=[0.25, 0.2, 0.10])
    
    p.changeDynamics(cube_id, -1, lateralFriction=5.0, spinningFriction=0.5, rollingFriction=0.1)
    p.changeDynamics(red_table, -1, lateralFriction=5.0)
    p.changeDynamics(blue_table, -1, lateralFriction=5.0)
    
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    joint_map = {p.getJointInfo(robot_id, i)[1].decode("utf-8"): i for i in range(p.getNumJoints(robot_id))}

    os.makedirs("pybullet_image/demonstrations", exist_ok=True)
    start_ep = len(os.listdir("pybullet_image/demonstrations"))
    
    success_count = 0
    TARGET_SUCCESS = 300

    print(f"\n🚀 [목표: 성공 데이터 {TARGET_SUCCESS}개 수집] 시작합니다!")
    
    for ep in range(1000):
        if success_count >= TARGET_SUCCESS: break
        
        red_x, red_y = np.random.uniform(0.20, 0.35), np.random.uniform(0.05, 0.25)
        p.resetBasePositionAndOrientation(cube_id, [red_x, red_y, 0.10], [0,0,0,1])
        
        for i in range(p.getNumJoints(robot_id)):
            p.resetJointState(robot_id, i, 0.0)
            
        episode_buffer = []
        
        for step in range(1500):
            if step % 3 == 0:
                img1_np = get_cam_image([-0.5, -0.25, 0.25], [0.25, 0.0, 0.025], 47)
                img2_np = get_cam_image([0.0, 0.6, 0.3], [0.25, 0.0, 0.025], 47)
                img1_r = cv2.resize(img1_np, (240, 480))
                img2_r = cv2.resize(img2_np, (240, 480))
                img_train = np.hstack((img1_r, img2_r))
                
                cj = [p.getJointState(robot_id, joint_map[j])[0] if j in joint_map else 0.0 for j in joint_names]
                prompt = f"In: What action should the robot take to pick up the red cube and move it to the blue plate? State: [{cj[0]:.2f}, {cj[1]:.2f}, {cj[2]:.2f}, {cj[3]:.2f}, {cj[4]:.2f}]\nOut:"
                
                inputs = processor(prompt, Image.fromarray(img_train), return_tensors="pt")
                for k, v in inputs.items(): inputs[k] = v.to(device, dtype=torch.bfloat16) if torch.is_floating_point(v) else v.to(device)
                
                with torch.no_grad():
                    inputs["input_ids"] = torch.cat([inputs["input_ids"], torch.tensor([[29871]]).to(device)], dim=1)
                    inputs["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones((1, 1)).to(device)], dim=1)
                    last_hidden = vla_model(**inputs, output_hidden_states=True).hidden_states[-1][:, -1, :]
                    pred_norm = action_head.sample(last_hidden).cpu().to(torch.float32).numpy()[0]
                    action = (pred_norm + 1.0) / 2.0 * (q99 - q01) + q01
                
                for i, j_name in enumerate(joint_names[:5]):
                    p.setJointMotorControl2(robot_id, joint_map[j_name], p.POSITION_CONTROL, targetPosition=action[i], force=20.0, positionGain=0.05, velocityGain=1.0)
                p.setJointMotorControl2(robot_id, joint_map["gripper"], p.POSITION_CONTROL, targetPosition=1.5 if action[5]>0 else 0.0, force=25.0, positionGain=0.05, velocityGain=1.0)
                
                action_saved = list(action[:5]) + [1.0 if action[5]>0 else -1.0]
                episode_buffer.append({"image": img_train, "joint_state": cj, "action": action_saved})
            p.stepSimulation()

        cube_pos, _ = p.getBasePositionAndOrientation(cube_id)
        blue_pos, _ = p.getBasePositionAndOrientation(blue_table)
        dx = abs(cube_pos[0] - blue_pos[0])
        dy = abs(cube_pos[1] - blue_pos[1])
        
        # 파란 탁자 크기(0.12x0.12) 안에서 큐브가 삐져나오지 않도록 아주 깐깐하게 검사 (반경 3cm 이내 안착)
        if dx < 0.03 and dy < 0.03 and cube_pos[2] > 0.02:
            ep_dir = f"pybullet_image/demonstrations/episode_{start_ep:04d}"
            os.makedirs(ep_dir)
            data_list = []
            for i, step_data in enumerate(episode_buffer):
                cv2.imwrite(f"{ep_dir}/camera_0_{i}.jpg", cv2.cvtColor(step_data["image"], cv2.COLOR_RGB2BGR))
                data_list.append({"action": step_data["action"], "joint_state": step_data["joint_state"]})
            with open(f"{ep_dir}/data.json", "w") as f: json.dump(data_list, f, indent=4)
            success_count += 1
            start_ep += 1
            print(f"✅ 성공! (누적: {success_count}/{TARGET_SUCCESS})")
        else:
            print(f"❌ 실패 (버림)")

if __name__ == "__main__": main()
