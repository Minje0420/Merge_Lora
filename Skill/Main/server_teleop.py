import socket
import json
import struct
import threading
import cv2
import numpy as np

def send_msg(sock, msg):
    # 메시지 길이를 4바이트(Big Endian)로 묶어서 앞에 붙임
    msg_len = struct.pack('>I', len(msg))
    sock.sendall(msg_len + msg)

def recvall(sock, n):
    data = bytearray()
    while len(data) < n:
        try:
            packet = sock.recv(n - len(data))
            if not packet:
                return None
            data.extend(packet)
        except Exception:
            return None
    return data

def recv_msg(sock):
    raw_msglen = recvall(sock, 4)
    if not raw_msglen:
        return None
    msglen = struct.unpack('>I', raw_msglen)[0]
    return recvall(sock, msglen)

class TCPServer:
    """ Isaac Lab (서버) 쪽에서 실행되며 양방향 통신(수신: 조인트, 송신: 영상)을 담당합니다. """
    def __init__(self, port_action=5000, port_video=5001):
        self.latest_action = None
        
        print("=" * 50)
        print(f"  [Server] 원격 접속 대기 중... (액션: {port_action}, 비디오: {port_video})")
        print("=" * 50)

        # 액션 수신용 소켓
        self.action_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.action_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.action_sock.bind(("0.0.0.0", port_action))
        self.action_sock.listen(1)
        
        # 비디오 송신용 소켓
        self.video_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.video_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.video_sock.bind(("0.0.0.0", port_video))
        self.video_sock.listen(1)

        # 클라이언트 접속 대기 (블로킹)
        self.action_conn, addr1 = self.action_sock.accept()
        print(f"[TCP Server] 액션 채널 연결됨: {addr1}")
        self.video_conn, addr2 = self.video_sock.accept()
        print(f"[TCP Server] 비디오 채널 연결됨: {addr2}")
        
        # 액션 수신을 위한 백그라운드 스레드 시작
        self.recv_thread = threading.Thread(target=self._action_recv_loop, daemon=True)
        self.recv_thread.start()

    def _action_recv_loop(self):
        while True:
            data = recv_msg(self.action_conn)
            if not data:
                print("[TCP Server] 클라이언트와의 액션 연결이 끊어졌습니다.")
                break
            try:
                payload = json.loads(data.decode('utf-8'))
                self.latest_action = payload
            except Exception as e:
                print(f"[TCP Server] 액션 디코딩 에러: {e}")

    def get_latest_action(self):
        action = self.latest_action
        self.latest_action = None
        return action

    def send_video(self, img_bgr):
        # JPEG 압축 후 전송
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 60]
        success, encoded_img = cv2.imencode('.jpg', img_bgr, encode_param)
        if success:
            try:
                send_msg(self.video_conn, encoded_img.tobytes())
            except Exception:
                pass


class TCPClient:
    """ 로컬 PC (UMI/VLA) 쪽에서 실행되며 양방향 통신(송신: 조인트, 수신: 영상)을 담당합니다. """
    def __init__(self, target_ip="127.0.0.1", port_action=5000, port_video=5001):
        print(f"[TCP Client] 서버({target_ip})에 접속 시도 중...")
        
        self.action_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.action_sock.connect((target_ip, port_action))
        
        self.video_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.video_sock.connect((target_ip, port_video))
        
        print("[TCP Client] 서버에 성공적으로 연결되었습니다!")
        self.latest_frame = None
        self.latest_joints = [0.0] * 5
        
        # 비디오 수신을 위한 백그라운드 스레드 시작
        self.recv_thread = threading.Thread(target=self._video_recv_loop, daemon=True)
        self.recv_thread.start()

        # 조인트 상태 수신을 위한 백그라운드 스레드 시작
        self.state_recv_thread = threading.Thread(target=self._state_recv_loop, daemon=True)
        self.state_recv_thread.start()

    def _video_recv_loop(self):
        while True:
            data = recv_msg(self.video_sock)
            if not data:
                print("[TCP Client] 비디오 수신 연결이 끊어졌습니다.")
                break
            try:
                nparr = np.frombuffer(data, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if img is not None:
                    self.latest_frame = img
            except Exception as e:
                print(f"[TCP Client] 비디오 디코딩 에러: {e}")

    def _state_recv_loop(self):
        while True:
            data = recv_msg(self.action_sock)
            if not data:
                break
            try:
                payload = json.loads(data.decode('utf-8'))
                if "current_joints" in payload:
                    self.latest_joints = payload["current_joints"]
            except Exception:
                pass

    def send_action(self, msg_type, data_dict_or_list):
        payload = {"type": msg_type, "data": data_dict_or_list}
        try:
            msg_bytes = json.dumps(payload).encode('utf-8')
            send_msg(self.action_sock, msg_bytes)
        except Exception as e:
            print(f"[TCP Client] 액션 전송 실패: {e}")

    def get_latest_video_frame(self):
        return self.latest_frame
        
    def get_latest_joints(self):
        return self.latest_joints
