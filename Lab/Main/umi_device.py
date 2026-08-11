import os
import sys
import time
import math
import numpy as np
import cv2
import pyrealsense2 as rs
from server_teleop import TCPClient

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ==============================================================================
# 1. UMI Teleop 설정 및 로직
# ==============================================================================
MARKER_SIZE_M   = 0.07          
VALID_IDS       = [0,1,2,3,4]   
WORKSPACE = {"x": (-25.0,  25.0), "y": (-20.0,  20.0), "z": ( 20.0,  80.0)}
JOINT_LIMITS = {
    "shoulder_pan":  (-100.0, 100.0),
    "shoulder_lift": (-100.0, 100.0),
    "elbow_flex":    (-100.0, 100.0),
    "wrist_flex":    (-100.0, 100.0),
    "wrist_roll":    (-144.0, 144.0), 
    "gripper":       (  0.0,  80.0),
}
SCALE_PAN = -4.4  
IK_MATRIX = {"lift_for_frontback": -4.4, "elbow_for_frontback": 4.4, "lift_for_updown": 4.4, "elbow_for_updown": 0.0}
SCALE_WRIST = {"wrist_flex": 1.9, "wrist_roll": 1.9}
MIN_CUTOFF, BETA, DCUTOFF, DEADZONE_DEG = 0.3, 0.03, 1.0, 0.5  

class OneEuroFilter:
    def __init__(self, mincutoff=1.0, beta=0.0, dcutoff=1.0):
        self.mincutoff, self.beta, self.dcutoff = mincutoff, beta, dcutoff
        self.x_prev, self.dx_prev, self.t_prev = None, 0.0, None
    def smoothing_factor(self, te, cutoff):
        r = 2 * math.pi * cutoff * te
        return r / (r + 1)
    def __call__(self, x, t):
        if self.t_prev is None:
            self.x_prev, self.t_prev = x, t
            return x
        te = t - self.t_prev
        if te <= 0.0: return self.x_prev
        self.t_prev = t
        dx = (x - self.x_prev) / te
        edx = self.dx_prev + self.smoothing_factor(te, self.dcutoff) * (dx - self.dx_prev)
        self.dx_prev = edx
        cutoff = self.mincutoff + self.beta * abs(edx)
        x_hat = self.x_prev + self.smoothing_factor(te, cutoff) * (x - self.x_prev)
        self.x_prev = x_hat
        return x_hat

_half = MARKER_SIZE_M / 2.0
MARKER_OBJ_PTS = np.array([[-_half, _half, 0], [_half, _half, 0], [_half, -_half, 0], [-_half, -_half, 0]], dtype=np.float32)

def clamp(v, lo, hi): return max(lo, min(hi, v))
def in_ws(x, y, z): return (WORKSPACE["x"][0] <= x <= WORKSPACE["x"][1] and WORKSPACE["y"][0] <= y <= WORKSPACE["y"][1] and WORKSPACE["z"][0] <= z <= WORKSPACE["z"][1])

_prev_pose = {"rvec": None, "tvec": None}
def estimate_pose(corner, cam_mat, dist_c):
    global _prev_pose
    img_pts = corner[0].astype(np.float32)
    use_guess = (_prev_pose["rvec"] is not None and abs(cv2.Rodrigues(_prev_pose["rvec"])[0][2, 2]) > 0.866)
    if use_guess:
        success, rvec, tvec = cv2.solvePnP(MARKER_OBJ_PTS, img_pts, cam_mat, dist_c, rvec=_prev_pose["rvec"].copy(), tvec=_prev_pose["tvec"].copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if not success: success, rvec, tvec = cv2.solvePnP(MARKER_OBJ_PTS, img_pts, cam_mat, dist_c, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    else:
        success, rvec, tvec = cv2.solvePnP(MARKER_OBJ_PTS, img_pts, cam_mat, dist_c, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if success:
        _prev_pose["rvec"], _prev_pose["tvec"] = rvec.copy(), tvec.copy()
        return rvec.flatten(), tvec.flatten()
    return None, None

def calc_targets(x, y, z, rx, ry, rz, home, curr_rvec=None, ref_rvec=None):
    dx, dy, dz = x - rx, y - ry, z - rz
    t = dict(home)
    t["shoulder_pan"]  += dx * SCALE_PAN
    t["shoulder_lift"] += (dz * IK_MATRIX["lift_for_frontback"]) + (dy * IK_MATRIX["lift_for_updown"])
    t["elbow_flex"]    += (dz * IK_MATRIX["elbow_for_frontback"]) + (dy * IK_MATRIX["elbow_for_updown"])
    if curr_rvec is not None and ref_rvec is not None:
        R_curr, _ = cv2.Rodrigues(curr_rvec)
        R_ref, _  = cv2.Rodrigues(ref_rvec)
        euler_angles, _, _, _, _, _ = cv2.RQDecomp3x3(R_curr @ R_ref.T)
        t["wrist_flex"] += euler_angles[0] * SCALE_WRIST["wrist_flex"]
        t["wrist_roll"] += euler_angles[2] * SCALE_WRIST["wrist_roll"]
    for j, (lo, hi) in JOINT_LIMITS.items():
        if j in t: t[j] = clamp(t[j], lo, hi)
    return t

def draw_workspace_box(img, cam_mat, dist_c, z_cm):
    # 안전장치: z_cm이 없거나 범위를 크게 벗어나면 기본값으로 고정하여 화면 밖으로 밀려나지 않게 함
    if z_cm is None or z_cm < 1.0 or z_cm > 150.0:
        z_cm = (WORKSPACE["z"][0] + WORKSPACE["z"][1]) / 2.0
    
    z_m = z_cm / 100.0
    x_min, x_max = WORKSPACE["x"][0]/100.0, WORKSPACE["x"][1]/100.0
    y_min, y_max = WORKSPACE["y"][0]/100.0, WORKSPACE["y"][1]/100.0
    pts_3d = np.array([
        [x_min, y_min, z_m], [x_max, y_min, z_m], [x_max, y_max, z_m], [x_min, y_max, z_m]
    ], dtype=np.float32)
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)
    pts_2d, _ = cv2.projectPoints(pts_3d, rvec, tvec, cam_mat, dist_c)
    pts_2d = np.int32(pts_2d).reshape(-1, 1, 2)
    pts_2d[:, 0, 0] = img.shape[1] - pts_2d[:, 0, 0]
    
    # 선 굵기를 3으로 키워서 무조건 눈에 띄게 그림
    cv2.polylines(img, [pts_2d], True, (0, 0, 255), 3, cv2.LINE_AA)
    text_x = int(np.min(pts_2d[:, 0, 0]))
    text_y = int(max(20, pts_2d[0][0][1] - 10))
    cv2.putText(img, f"Workspace (Z: {WORKSPACE['z'][0]}~{WORKSPACE['z'][1]}cm)", 
                (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

def draw_overlay(img, x, y, z, rx, ry, rz, ok, home_set, robot_ok, is_homing=False, homing_t=0.0, is_recording=False):
    h = img.shape[0]
    ws_color = (0, 200, 0) if ok else (0, 0, 255)
    ws_text  = "범위 내 — 이동 중" if ok else "범위 초과 — 정지!"
    if x is not None:
        cv2.putText(img, f"Raw X:{x:+6.1f} Y:{y:+6.1f} Z:{z:+6.1f} cm", (15, 40),  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    if rx is not None and x is not None:
        cv2.putText(img, f"Delta dX:{x-rx:+5.1f}  dY:{y-ry:+5.1f}  dZ:{z-rz:+5.1f}", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
    cv2.putText(img, ws_text, (15, 100),  cv2.FONT_HERSHEY_SIMPLEX, 0.7, ws_color, 2)
    if is_homing:
        cv2.putText(img, f"중앙 복귀 중... {3.0 - homing_t:.1f}s", (15, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,180,255), 2)
    else:
        cv2.putText(img, "홈 설정 완료 ✓" if home_set else "스페이스바 → 홈 설정", (15, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0) if home_set else (0,180,255), 2)
    cv2.putText(img, "Isaac Sim 로봇 연결됨 ✓" if robot_ok else "로봇 미연결", (15, h-30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,0) if robot_ok else (0,130,255), 2)
    cv2.putText(img, "SPACE=홈/정지   Enter=저장   BS=취소   T=학습   Q=종료", (15, h-8),  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1)
    if is_recording:
        cv2.putText(img, "[🔴 RECORDING] ...", (15, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

import argparse

def main():
    parser = argparse.ArgumentParser(description="UMI Teleop Client")
    parser.add_argument("--ip", type=str, default="127.0.0.1", help="Target Server IP (default: 127.0.0.1)")
    args = parser.parse_args()

    print("=" * 50)
    print("  UMI (ArUco) -> TCP 양방향 텔레옵 클라이언트")
    print("=" * 50)

    # TCP 클라이언트 접속 (포트 충돌을 피하기 위해 6000, 6001로 변경)
    client = TCPClient(target_ip=args.ip, port_action=6000, port_video=6001)

    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    profile = pipeline.start(cfg)
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    cam_mat = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=np.float64)
    dist_c  = np.array(intr.coeffs, dtype=np.float64)

    aruco_dict   = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    aruco_params = cv2.aruco.DetectorParameters()
    detector     = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    
    start_joints, target_joints = {}, {}
    ref_x = ref_y = ref_z = ref_rvec = None
    home_joints = None
    is_homing = False
    is_recording = False
    homing_start_time = 0.0
    current_gripper = 80.0  
    one_euro_filters, last_sent_joints = {}, {}
    prev_id, prev_x, prev_y, prev_z, prev_rvec = None, None, None, None, None

    print("\n준비 완료! SPACE=홈설정(현재 각도를 0으로 가정한 영점조절)  Z=그리퍼  Q=종료\n")
    window_name = "UMI Tracker & Sim Video"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 640 + 480, 480) 

    try:
        while True:
            frames = pipeline.wait_for_frames()
            if True: # wait_for_frames always returns frames if successful
                color_frame = frames.get_color_frame()
                if color_frame:
                    img = np.asanyarray(color_frame.get_data())
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    corners, ids, _ = detector.detectMarkers(gray)

                    x_cm = y_cm = z_cm = rvec = None
                    ok = False

                    if ids is not None and len(ids) > 0:
                        best_i, max_a = -1, 0.0
                        for i, mid in enumerate(ids.flatten()):
                            if int(mid) in VALID_IDS:
                                a = cv2.contourArea(corners[i])
                                if a > max_a: max_a, best_i = a, i

                        if best_i >= 0:
                            current_id = ids[best_i][0]
                            rvec, tvec = estimate_pose(corners[best_i], cam_mat, dist_c)
                            x_cm, y_cm, z_cm = tvec[0]*100, tvec[1]*100, tvec[2]*100

                            if prev_id is not None and current_id != prev_id:
                                if ref_x is not None:
                                    ref_x += (x_cm - prev_x)
                                    ref_y += (y_cm - prev_y)
                                    ref_z += (z_cm - prev_z)
                                if ref_rvec is not None:
                                    R_curr, _ = cv2.Rodrigues(rvec)
                                    R_prev, _ = cv2.Rodrigues(prev_rvec)
                                    R_ref,  _ = cv2.Rodrigues(ref_rvec)
                                    ref_rvec, _ = cv2.Rodrigues(R_ref @ (R_prev.T @ R_curr))

                            prev_id, prev_x, prev_y, prev_z, prev_rvec = current_id, x_cm, y_cm, z_cm, rvec.copy()
                            ok = in_ws(x_cm, y_cm, z_cm)

                            cv2.aruco.drawDetectedMarkers(img, [corners[best_i]], np.array([[ids[best_i][0]]]))
                            cv2.drawFrameAxes(img, cam_mat, dist_c, rvec, tvec, 0.05)

                            if is_homing:
                                t_elapsed = time.time() - homing_start_time
                                if t_elapsed >= 3.0:
                                    is_homing = False
                                    ref_x, ref_y, ref_z, ref_rvec = x_cm, y_cm, z_cm, rvec.copy()
                                    home_joints = target_joints
                                    one_euro_filters, last_sent_joints = {}, {}
                                    
                                    if not is_recording:
                                        client.send_action("status", "RECORD_START")
                                        is_recording = True
                                        print("[UMI] 🔴 녹화 시작!")
                                else:
                                    alpha = t_elapsed / 3.0
                                    curr_joints = {j: start_joints[j] + (target_joints[j] - start_joints[j]) * alpha for j in start_joints}
                                    client.send_action("joint_position", curr_joints)

                            elif home_joints is not None and ok:
                                tgt = calc_targets(x_cm, y_cm, z_cm, ref_x, ref_y, ref_z, home_joints, rvec, ref_rvec)
                                tgt["gripper"] = current_gripper

                                action_joints = {}
                                current_t = time.time()
                                for j, target_val in tgt.items():
                                    if j == "gripper":
                                        action_joints[j] = target_val
                                    else:
                                        if j not in one_euro_filters:
                                            one_euro_filters[j] = OneEuroFilter(MIN_CUTOFF, BETA, DCUTOFF)
                                        filtered_val = one_euro_filters[j](target_val, current_t)
                                        prev_val = last_sent_joints.get(j, filtered_val)
                                        action_joints[j] = prev_val if abs(filtered_val - prev_val) < DEADZONE_DEG else filtered_val
                                        if abs(filtered_val - prev_val) >= DEADZONE_DEG: last_sent_joints[j] = filtered_val
                                
                                client.send_action("joint_position", action_joints)

                    else:
                        img = cv2.flip(img, 1)
                        cv2.putText(img, "No Marker - Holding", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

                    if ids is not None and len(ids) > 0:
                        img = cv2.flip(img, 1)

                    homing_t = (time.time() - homing_start_time) if is_homing else 0.0
                    
                    # ↓ 여기서 원본 코드와 동일하게 상태 텍스트와 3D 빨간 박스를 그립니다!
                    draw_overlay(img, x_cm, y_cm, z_cm, ref_x, ref_y, ref_z, ok, home_joints is not None, True, is_homing, homing_t, is_recording)
                    draw_workspace_box(img, cam_mat, dist_c, z_cm)
                    
                    # 서버(Isaac)에서 전송해준 최신 영상 가져오기
                    sim_frame = client.get_latest_video_frame()
                    if sim_frame is not None:
                        h1, w1 = img.shape[:2]
                        h2, w2 = sim_frame.shape[:2]
                        if h1 != h2:
                            # 높이를 Realsense(480)에 맞추고 비율에 맞게 너비 조절
                            new_w2 = int(w2 * (h1 / h2))
                            sim_frame = cv2.resize(sim_frame, (new_w2, h1))
                        combined_img = np.hstack((img, sim_frame))
                        cv2.imshow(window_name, combined_img)
                    else:
                        cv2.imshow(window_name, img)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q')):
                client.send_action("status", "QUIT")
                print("\n[UMI] 🛑 q키 입력! 클라이언트와 서버를 모두 안전하게 종료합니다.")
                break
            elif key in (ord('z'), ord('Z')):
                current_gripper = 0.0 if current_gripper > 40.0 else 80.0
                if home_joints is not None: home_joints["gripper"] = current_gripper
                if "gripper" in target_joints: target_joints["gripper"] = current_gripper
                
                immediate_joints = {j: last_sent_joints.get(j, 0.0) for j in joint_names if j != "gripper"}
                immediate_joints["gripper"] = current_gripper
                client.send_action("joint_position", immediate_joints)
                
            elif key == ord(' '):
                if is_recording:
                    client.send_action("status", "RECORD_STOP")
                    is_recording = False
                    home_joints = None  # 멈춤
                    print("[UMI] ⏸️ 녹화 중지. 엔터(저장) 또는 백스페이스(취소)를 누르세요.")
                else:
                    start_joints = {j: last_sent_joints.get(j, 0.0) for j in joint_names}
                    target_joints = {j: 0.0 for j in joint_names}
                    target_joints["gripper"] = current_gripper
                    
                    is_homing = True
                    homing_start_time = time.time()
                    
            elif key == 13 or key == 10:  # Enter
                if not is_recording:
                    client.send_action("status", "SAVE")
                    print("[UMI] ✅ 에피소드 저장 성공! 다음 녹화를 위해 스페이스바를 누르시면 제자리(Home)로 돌아간 후 녹화가 시작됩니다.")
                    
            elif key in (8, 127):  # Backspace
                if not is_recording:
                    client.send_action("status", "DISCARD")
                    print("[UMI] 🗑️ 에피소드 폐기 완료! 스페이스바를 누르시면 제자리(Home)로 돌아간 후 다시 녹화가 시작됩니다.")
                    
            elif key in (ord('t'), ord('T')):
                client.send_action("status", "TRAIN")
                print("\n[UMI] 🚀 T키 입력! 데이터 수집을 멈추고 모방 학습 단계로 넘어갑니다.")
                break

    except Exception as e:
        print(f"\n[ERROR] {e}")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
