import cv2
import zmq
import numpy as np

class RealSenseReceiver:
    def __init__(self, port=5555):
        """
        ZMQ SUB 소켓을 열어 로컬 PC에서 쏘는 이미지를 기다립니다. (가장 최신 프레임만 유지)
        """
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        
        # 네트워크 지연 방지: 큐에 쌓인 옛날 프레임을 버리고 가장 최신 프레임 1개만 유지 (Conflate)
        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.setsockopt_string(zmq.SUBSCRIBE, "") # 모든 토픽 수신
        
        # 서버에서 포트를 열고 연결을 대기합니다.
        self.socket.bind(f"tcp://*:{port}")
        print(f"[Info] 서버 포트 {port} 개방 완료. 로컬 PC의 카메라 영상(ZMQ SUB) 수신 대기 중...")

    def get_frames(self):
        """
        로컬 PC에서 네트워크를 통해 날아온 JPEG 압축 이미지를 받아서 배열로 변환합니다.
        """
        try:
            # 1. ZMQ로 전송된 바이트(byte) 데이터 수신
            jpg_bytes = self.socket.recv()
            
            # 2. 바이트 데이터를 1차원 numpy 배열로 변환
            np_arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            
            # 3. OpenCV를 사용해 이미지 디코딩 (압축 해제) -> 480x480 사이즈 획득
            img_combined = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            
            if img_combined is None:
                return None
                
            # 학습 모델은 RGB를 사용하므로 BGR -> RGB 변환
            img_combined_rgb = cv2.cvtColor(img_combined, cv2.COLOR_BGR2RGB)
            
            return img_combined_rgb
            
        except Exception as e:
            print(f"[Error] 이미지 수신 중 오류 발생: {e}")
            return None

    def stop(self):
        self.socket.close()
        self.context.term()

# --- 테스트용 실행 블록 ---
if __name__ == "__main__":
    receiver = RealSenseReceiver(port=5555)
    print("🚀 수신 준비 완료! 이제 로컬 PC에서 송신기 코드를 실행해주세요.")
    try:
        while True:
            combined_img = receiver.get_frames()
            if combined_img is not None:
                # 모니터에 띄우기 위해 BGR로 임시 변환
                display_img = cv2.cvtColor(combined_img, cv2.COLOR_RGB2BGR)
                cv2.imshow("Server View (PUB/SUB)", display_img)
            
            # 'q' 키를 누르면 종료
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except KeyboardInterrupt:
        print("수신 종료")
    finally:
        receiver.stop()
        cv2.destroyAllWindows()

