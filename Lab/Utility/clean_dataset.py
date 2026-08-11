import os
import json
import numpy as np

def clean_dataset(base_dir="isaac_image/demonstrations"):
    threshold = 0.01  # 0.01 radian (약 0.5도) 이상의 움직임을 유의미한 동작으로 간주
    
    if not os.path.exists(base_dir):
        print(f"Error: {base_dir} directory not found.")
        return

    episodes = sorted(os.listdir(base_dir))
    total_original = 0
    total_cleaned = 0

    print(f"Found {len(episodes)} episodes. Starting cleanup process...")

    for ep in episodes:
        ep_dir = os.path.join(base_dir, ep)
        if not os.path.isdir(ep_dir):
            continue
            
        json_path = os.path.join(ep_dir, "data.json")
        backup_path = os.path.join(ep_dir, "data_backup.json")
        
        if not os.path.exists(json_path):
            continue
            
        # 기존 데이터 백업 (최초 1회만 생성하여 원본 보호)
        if not os.path.exists(backup_path):
            with open(json_path, "r") as f:
                data = json.load(f)
            with open(backup_path, "w") as f:
                json.dump(data, f, indent=4)
        else:
            with open(backup_path, "r") as f:
                data = json.load(f)
                
        if len(data) < 2:
            continue
            
        total_original += len(data)
        
        # 유의미한 첫 움직임 찾기 (앞부분 뜸 들이는 시간 제거)
        start_idx = 0
        j_initial = np.array(data[0]["joint_state"][:5])
        for i in range(1, len(data)):
            j_curr = np.array(data[i]["joint_state"][:5])
            if np.max(np.abs(j_curr - j_initial)) > threshold:
                start_idx = max(0, i - 5) # 동작 시작 0.5초 전부터 살려둠
                break
                
        # 유의미한 마지막 움직임 찾기 (목표 도달 후 멈춰있는 시간 제거)
        end_idx = len(data) - 1
        j_final = np.array(data[-1]["joint_state"][:5])
        for i in range(len(data)-1, 0, -1):
            j_curr = np.array(data[i]["joint_state"][:5])
            if np.max(np.abs(j_curr - j_final)) > threshold:
                end_idx = min(len(data), i + 5) # 동작 종료 후 0.5초까지만 살려둠
                break
                
        # 모든 프레임이 멈춰있었던 경우 (실패한 에피소드 등)
        if start_idx >= end_idx:
            cleaned_data = data
        else:
            cleaned_data = data[start_idx:end_idx]
            
        total_cleaned += len(cleaned_data)
        
        # 정제된 데이터로 덮어쓰기
        with open(json_path, "w") as f:
            json.dump(cleaned_data, f, indent=4)
            
    print("-" * 50)
    print("✅ 데이터 정제 완료!")
    print(f"📊 원본 총 프레임 수: {total_original} 장")
    print(f"🧹 정제 후 프레임 수: {total_cleaned} 장")
    print(f"🗑️ 삭제된 쓰레기 프레임: {total_original - total_cleaned} 장 (무의미한 정지 구간)")
    print("-" * 50)

if __name__ == '__main__':
    clean_dataset()
