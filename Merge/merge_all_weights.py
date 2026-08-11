import os
import torch
from peft import PeftModel
from transformers import AutoModelForVision2Seq, AutoProcessor
from peft import LoraConfig, get_peft_model
import random
import numpy as np

# ⚠️ ActionHead 모듈을 불러오기 위해 경로 추가
import sys
sys.path.append("/home/kimminje/Merge_Lora/Lab/Main")
from action_head import DiffusionActionHead

# =================================================================================
# 1. Action Head 가중치 병합 함수 (Linear, Task Arithmetic, TIES)
# =================================================================================
def merge_action_heads(dict_a, dict_b, dict_0, method="linear", density=0.2):
    """
    dict_a: 아이작랩 학습 가중치
    dict_b: 파이불릿 학습 가중치
    dict_0: 태초의 초기 가중치 (Seed 42)
    """
    merged_dict = {}
    for key in dict_a.keys():
        wa = dict_a[key].float()
        wb = dict_b[key].float()
        w0 = dict_0[key].float()
        
        if method == "linear":
            # [방법 1] 단순 5:5 평균
            merged_dict[key] = 0.5 * wa + 0.5 * wb
            
        elif method == "task_arithmetic":
            # [방법 2] 초기 가중치를 빼서 핵심 지식(Task Vector)만 추출 후 덧셈
            ta = wa - w0
            tb = wb - w0
            merged_dict[key] = w0 + 0.5 * ta + 0.5 * tb
            
        elif method == "ties":
            # [방법 3] TIES-Merging: 가지치기(Pruning) 후 충돌 해결(Sign Consensus)하여 병합
            ta = wa - w0
            tb = wb - w0
            
            def prune(t, d):
                if t.numel() == 0: return t
                k = max(1, int(t.numel() * d))
                vals, _ = torch.topk(t.abs().flatten(), k)
                thresh = vals[-1]
                return torch.where(t.abs() >= thresh, t, torch.zeros_like(t))
                
            # 1. 상위 20%(density)의 중요한 지식만 남기고 잔가지는 0으로 만듦
            ta_p = prune(ta, density)
            tb_p = prune(tb, density)
            
            # 2. 둘이 의견이 충돌할 때 강한 쪽의 부호(방향)를 따름
            sum_t = ta_p + tb_p
            sign_t = torch.sign(sum_t)
            
            # 3. 투표된 방향과 일치하는 지식만 남김
            ta_m = torch.where(torch.sign(ta_p) == sign_t, ta_p, torch.zeros_like(ta_p))
            tb_m = torch.where(torch.sign(tb_p) == sign_t, tb_p, torch.zeros_like(tb_p))
            
            # 4. 살아남은 지식들만 덧셈하여 초기 뇌에 이식
            count = (ta_m != 0).float() + (tb_m != 0).float()
            count = torch.clamp(count, min=1.0)
            merged_t = (ta_m + tb_m) / count
            
            merged_dict[key] = w0 + merged_t
            
        # 원래 데이터 타입으로 복구
        merged_dict[key] = merged_dict[key].to(dict_a[key].dtype)
        
    return merged_dict

# =================================================================================
# 2. 메인 병합 로직
# =================================================================================
def main():
    print("🚀 [가중치 병합 마스터 스크립트] 시작!")
    device = torch.device("cpu") # 메모리 절약을 위해 CPU에서 병합 수행 (RAM 약 30GB 필요)
    
    # 파일 경로 설정 (내일 학습이 끝나면 생성될 최종 가중치들)
    isaac_lora = "../Lab/saved_weights/vla_lora_Lab_BC_best" # 또는 final
    pb_lora = "../Bullet/saved_weights/vla_lora_Bullet_BC_best"
    
    isaac_head = "../Lab/saved_weights/action_head_Lab_BC_best.pt"
    pb_head = "../Bullet/saved_weights/action_head_Bullet_BC_best.pt"
    
    output_base_dir = "./merged_weights"
    os.makedirs(output_base_dir, exist_ok=True)
    
    # -----------------------------------------------------------------------------
    # Step A: Action Head 병합 (Seed 42를 복원하여 W0 생성)
    # -----------------------------------------------------------------------------
    print(f"\\n[1/2] 🧠 Diffusion Action Head 병합 준비 중...")
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    
    # 깡통 뇌 (초기 상태 W0)
    head_0 = DiffusionActionHead(input_dim=4096, action_dim=6, hidden_dim=256, num_layers=4, num_train_timesteps=100)
    dict_0 = head_0.state_dict()
    
    # 학습된 두 뇌 불러오기
    print("  -> 아이작랩 및 파이불릿 Action Head 가중치 로드 중...")
    dict_a = torch.load(isaac_head, map_location="cpu", weights_only=True)
    dict_b = torch.load(pb_head, map_location="cpu", weights_only=True)
    
    methods = ["linear", "task_arithmetic", "ties"]
    
    for method in methods:
        print(f"  -> [{method}] 방식으로 Action Head 병합 중...")
        merged_dict = merge_action_heads(dict_a, dict_b, dict_0, method=method, density=0.2)
        
        # 저장
        save_dir = os.path.join(output_base_dir, f"action_head_{method}.pt")
        torch.save(merged_dict, save_dir)
        print(f"     ✅ 저장 완료: {save_dir}")
        
    # -----------------------------------------------------------------------------
    # Step B: OpenVLA LoRA 병합 (PEFT 활용)
    # -----------------------------------------------------------------------------
    print(f"\\n[2/2] 👁️ OpenVLA LoRA 병합 준비 중... (Base 모델 다운로드/로드로 인해 시간이 다소 걸립니다)")
    
    # Base 모델 로드 (가중치 병합의 도화지 역할)
    vla_base = AutoModelForVision2Seq.from_pretrained(
        "openvla/openvla-7b", 
        torch_dtype=torch.bfloat16, 
        low_cpu_mem_usage=True, 
        trust_remote_code=True
    )
    
    # PEFT 라이브러리로 두 개의 LoRA를 동시 로드
    print("  -> 아이작랩 및 파이불릿 LoRA 어댑터 로드 중...")
    model = PeftModel.from_pretrained(vla_base, isaac_lora, adapter_name="isaac")
    model.load_adapter(pb_lora, adapter_name="pybullet")
    
    for method in methods:
        print(f"  -> [{method}] 방식으로 LoRA 병합 중...")
        
        peft_method = method
        if method == "ties":
            peft_method = "ties" # PEFT natively supports ties
            
        # PEFT의 add_weighted_adapter로 3가지 방식 모두 지원!
        model.add_weighted_adapter(
            adapters=["isaac", "pybullet"],
            weights=[0.5, 0.5],
            adapter_name=f"merged_{method}",
            combination_type=peft_method,
            density=0.2 if method == "ties" else None
        )
        
        # 병합된 어댑터를 활성화 후 저장
        model.set_adapter(f"merged_{method}")
        save_dir = os.path.join(output_base_dir, f"vla_lora_merged_{method}")
        model.save_pretrained(save_dir)
        print(f"     ✅ 저장 완료: {save_dir}")
        
        # 다음 병합을 위해 현재 생성된 어댑터 삭제
        model.delete_adapter(f"merged_{method}")

    print(f"\\n🎉 [완료] 총 3가지 버전의 가중치 병합 및 저장이 모두 완료되었습니다!")
    print(f"   확인 경로: {output_base_dir}")

if __name__ == "__main__":
    main()
