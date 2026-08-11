import torch
import numpy as np

class InverseKinematicsTranslator:
    def __init__(self, robot_entity, device="cuda:0"):
        self.device = device
        self.robot = robot_entity 
        
        print("[IK_SOLVER] 🚀 독자적인 자코비안 미분 역기구학(DLS-IK) 엔진 가동! (버전 호환성 100%)")

        # 손끝(집게) 프레임 이름
        self.ee_frame_name = "gripper_link"
        self.gripper_joint_idx = self.robot.find_joints("gripper")[0][0]
        
        # 제어할 팔 관절들의 이름과 인덱스 (그리퍼 제외)
        self.arm_joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
        self.arm_joint_idx = [self.robot.find_joints(name)[0][0] for name in self.arm_joint_names]

    def translate_to_joints(self, target_action_numpy, current_joint_positions):
        print(f"🤖 [VLA] Delta XYZ: {target_action_numpy[:3].round(3)} | Grip:{target_action_numpy[6]:.2f}")
        
        # 로봇 대수를 직접 세어냅니다!
        num_envs = current_joint_positions.shape[0]  
        
        # 1. 인공지능이 내린 Delta 명령(상대 이동량) 텐서화
        # VLA는 [X, Y, Z, Roll, Pitch, Yaw, Gripper] 7개를 줍니다. 앞의 6개를 가져옵니다.
        delta_pose = torch.tensor(target_action_numpy[:6], device=self.device, dtype=torch.float32)
        
        # 16대 로봇이 동시에 똑같이 춤을 출 수 있도록 복사 (16, 6)
        delta_pose = delta_pose.unsqueeze(0).repeat(num_envs, 1)
        
        # 🔥 스피드 조절 (너무 빠르면 기괴하게 움직이니 일단 1.0으로 안전하게 테스트하세요)
        SPEED_MULTIPLIER = 1.0  
        delta_pose[:, :3] *= SPEED_MULTIPLIER  
        
        # 2. 로봇의 현재 상태 및 자코비안 행렬 추출
        ee_body_idx = self.robot.find_bodies(self.ee_frame_name)[0][0]
        
        # 전체 자코비안 중에서, 우리가 조종하려는 '팔 관절' 부분만 정밀하게 잘라냅니다.
        full_jacobian = self.robot.root_physx_view.get_jacobians()[:, ee_body_idx, :, :]
        arm_jacobian = full_jacobian[:, :, self.arm_joint_idx] # 모양: (16, 6, 5)
        
        curr_arm_joints = current_joint_positions[:, self.arm_joint_idx]
        
        # 3. 🌟 순수 파이토치 수학을 이용한 DLS 미분 역기구학 연산! 🌟
        # J * delta_theta = delta_pose 공식을 풀어냅니다. (자코비안 역행렬 계산)
        lambda_val = 0.05  # 관절이 마비되는 특이점(Singularity)을 막아주는 안전 댐핑 계수
        
        J = arm_jacobian
        J_T = J.transpose(1, 2)  # 자코비안 전치 행렬
        
        # DLS(Damped Least Squares) 역행렬 공식: J^T * (J * J^T + lambda^2 * I)^-1
        J_J_T = torch.bmm(J, J_T)
        I = torch.eye(6, device=self.device).unsqueeze(0).repeat(num_envs, 1, 1)
        
        inv_term = torch.linalg.inv(J_J_T + (lambda_val**2) * I)
        J_dls = torch.bmm(J_T, inv_term)
        
        # 최종 관절 각도 변화량(ik_action) 계산 완료!
        ik_action = torch.bmm(J_dls, delta_pose.unsqueeze(2)).squeeze(2)
        
        # 4. 최종 관절 각도 업데이트
        target_angles = current_joint_positions.clone()
        target_angles[:, self.arm_joint_idx] = curr_arm_joints + ik_action
        
        # 5. 그리퍼(집게) 열고 닫기
        gripper_action = target_action_numpy[6]
        if gripper_action > 0.5:
            target_angles[:, self.gripper_joint_idx] = 1.5 
        else:
            target_angles[:, self.gripper_joint_idx] = 0.0 
            
        return target_angles
