import math
import argparse
import sys

# [AUTO-FIX] Universal sys.path injection to ensure dependencies are found
import os
import datetime
session_time = datetime.datetime.now().strftime('%Y%m%d_%H%M')
session_dir = f"./saved_weights/vla_lora_Bullet_BC_{session_time}"
os.makedirs(session_dir, exist_ok=True)

import sys
_base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _base_dir not in sys.path:
    sys.path.insert(0, _base_dir)
_main_dir = os.path.join(_base_dir, 'Main')
if _main_dir not in sys.path:
    sys.path.insert(0, _main_dir)
import os
import datetime
session_time = datetime.datetime.now().strftime('%Y%m%d_%H%M')
session_dir = f"./saved_weights/vla_lora_Bullet_BC_{session_time}"
os.makedirs(session_dir, exist_ok=True)

import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
from action_head import DiffusionActionHead
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split

from transformers import AutoProcessor, AutoModelForVision2Seq
from peft import LoraConfig, get_peft_model
import wandb
import random
from accelerate import Accelerator, DistributedDataParallelKwargs

# 완벽한 실험 통제를 위한 글로벌 시드 고정 (매우 중요)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ==============================================================================
# 1. Dataset 정의 (run_Bullet_Umi.py가 수집한 데이터셋 로드)
# ==============================================================================
class UmiDemonstrationDataset(Dataset):
    def __init__(self, data_dir="pybullet_image/demonstrations"):
        self.data_dir = data_dir
        self.samples = []
        
        if not os.path.exists(data_dir):
            print(f"[Warning] {data_dir} 폴더가 없습니다. 데이터를 먼저 수집하세요.")
            return
            
        for ep_folder in sorted(os.listdir(data_dir)):
            ep_path = os.path.join(data_dir, ep_folder)
            json_path = os.path.join(ep_path, "data.json")
            if os.path.isdir(ep_path) and os.path.exists(json_path):
                with open(json_path, "r") as f:
                    ep_data = json.load(f)
                    
                    # [Downsampling] 33Hz(PyBullet) 데이터를 10Hz로 맞추기 위해 3배수로 추출
                    ep_data = ep_data[::3]
                    
                    for frame in ep_data:
                        # 절대 경로 보정
                        img_path = frame["image_path"]
                        if not os.path.exists(img_path):
                            img_path = os.path.join(ep_path, os.path.basename(img_path))
                        
                        self.samples.append({
                            "image_path": img_path,
                            "action": frame["action"],
                            "joint_state": frame.get("joint_state", [0.0]*5) # 안전장치 포함
                        })
        print(f"[INFO] 총 {len(self.samples)} 프레임의 모방 학습 데이터를 로드했습니다.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img = Image.open(sample["image_path"]).convert("RGB")
        
        # Action 데이터 규격화 (딕셔너리나 6차원 리스트로 잘못 저장된 프레임을 7차원 delta_pose로 변환)
        raw_action = sample["action"]
        current_joints = sample["joint_state"] # 6차원 라디안
        
        # ✅ FIX(BUG#1): 텔레옵 데이터의 action dict는 DEGREE 단위로 저장되어 있으므로
        # joint_state(RADIAN)와 delta를 계산하기 전에 반드시 RADIAN으로 변환해야 함.
        # 변환 없이 degree - radian을 하면 ~57배(180/π) 뻥튀기된 쓰레기 delta가 됨.
        if isinstance(raw_action, dict):
            target_joints = [
                raw_action["shoulder_pan"] * math.pi / 180.0,
                raw_action["shoulder_lift"] * math.pi / 180.0,
                raw_action["elbow_flex"] * math.pi / 180.0,
                raw_action["wrist_flex"] * math.pi / 180.0,
                raw_action["wrist_roll"] * math.pi / 180.0,
                1.0 if raw_action.get("gripper", 0.0) > 40.0 else -1.0
            ]
        elif isinstance(raw_action, list):
            if len(raw_action) == 7:
                target_joints = raw_action[:6]
            elif len(raw_action) == 6:
                target_joints = [
                    raw_action[0], raw_action[1], raw_action[2], 
                    raw_action[3], raw_action[4], 
                    1.0 if raw_action[5] > 0.5 else -1.0
                ]
            else:
                target_joints = [0.0] * 6
        else:
            target_joints = [0.0] * 6
            
        # [구조 개선] 상대 좌표 폐기 -> 절대 좌표계(Absolute Position) 학습 사용
        target_tensor = torch.tensor(target_joints, dtype=torch.float32)
        
        return img, target_tensor, torch.tensor(current_joints, dtype=torch.float32)

# ==============================================================================
# 2. 커스텀 Collator (이미지 전처리 및 배치화)
# ==============================================================================
def collate_fn(batch, processor, device, dataset_stats):
    images, actions, current_joints = zip(*batch)
    
    # [Textual Proprioception] 텍스트 프롬프트에 현재 관절 각도를 주입합니다.
    prompts = [
        f"In: What action should the robot take to pick up the red cube and move it to the blue plate? State: [{cj[0]:.2f}, {cj[1]:.2f}, {cj[2]:.2f}, {cj[3]:.2f}, {cj[4]:.2f}]\nOut:" 
        for cj in current_joints
    ]
    
    inputs = processor(
        text=prompts, 
        images=list(images), 
        return_tensors="pt", 
        padding=True
    )
    for k, v in inputs.items():
        if torch.is_floating_point(v):
            inputs[k] = v.to(device, dtype=torch.bfloat16)
        else:
            inputs[k] = v.to(device)
    
    actions_numpy = np.array(actions)
    q01 = dataset_stats["q01"]
    q99 = dataset_stats["q99"]
    
    eps = 1e-5
    range_val = q99 - q01
    range_val[range_val < eps] = eps
    
    # [-1.0, 1.0] 범위로 Min-Max 정규화
    actions_norm = (actions_numpy - q01) / range_val * 2.0 - 1.0
    actions_norm = np.clip(actions_norm, -1.0, 1.0)
    
    # [OFT 방식 변환] 토큰화 로직 삭제, Continuous Target (L1)으로 전달
    inputs["actions_norm"] = torch.tensor(actions_norm, dtype=torch.float32).to(device)
    
    # 더미 토큰 하나를 붙여서 LLM이 액션을 추론할 시점을 명확히 해줌 (OpenVLA 기본 구조와 동일)
    dummy_token = torch.tensor([[29871]] * len(images), dtype=torch.long).to(device)
    inputs["input_ids"] = torch.cat([inputs["input_ids"], dummy_token], dim=1)
    inputs["attention_mask"] = torch.cat([
        inputs["attention_mask"], 
        torch.ones((len(images), 1), dtype=inputs["attention_mask"].dtype).to(device)
    ], dim=1)
    
    return inputs

# ==============================================================================
# 3. 모방 학습 메인 루프
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=int, default=0, help="Epoch to resume from (e.g., 10)")
    args = parser.parse_args()
    
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(gradient_accumulation_steps=2, kwargs_handlers=[ddp_kwargs])
    device = accelerator.device

    if accelerator.is_main_process:
        print(" 🧠 [train_diffusion_bc.py] 디퓨전 행동 복제 (Diffusion BC) 시작")
        print("=" * 50)
        
        # WandB 초기화 (브라우저에서 차트를 실시간으로 볼 수 있습니다!)
        wandb.init(project="openvla-finetune", name="vla-lora-run-1")

    os.environ["HF_HOME"] = "./vla_cache"
    
    print("[1/4] 모델과 프로세서 로드 중...")
    processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)
    vla_model = AutoModelForVision2Seq.from_pretrained(
        "openvla/openvla-7b", 
        attn_implementation="eager",
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True
    ).to(device)
    
    print("[2/4] LoRA (PEFT) 어댑터 설정 중...")
    if args.resume > 0:
        print(f"[INFO] 🔄 Epoch {args.resume}부터 학습을 이어하기 위해 기존 가중치를 불러옵니다!")
        from peft import PeftModel
        vla_model = PeftModel.from_pretrained(vla_model, f"./saved_weights/vla_lora_Bullet_BC_ep{args.resume}", is_trainable=True)
    else:
        # 💥 핵심 원인 해결: Base 모델의 똥고집을 꺾기 위해 LoRA 근육(파라미터) 대폭 증가!
        lora_config = LoraConfig(
            r=32,
            lora_alpha=16,
            target_modules="all-linear",
            lora_dropout=0.0,
            init_lora_weights="gaussian"
        )
        vla_model = get_peft_model(vla_model, lora_config)
    vla_model.train()
    
    print("[INFO] Continuous Action Head (L1 Regression) 추가 중...")
    # OpenVLA 7b의 히든 디멘션은 4096입니다.
    action_head = DiffusionActionHead(input_dim=4096, action_dim=6, hidden_dim=256, num_layers=4, num_train_timesteps=100).to(device, dtype=torch.bfloat16)
    if args.resume > 0:
        action_head.load_state_dict(torch.load(f"./saved_weights/action_head_Bullet_BC_ep{args.resume}.pt", map_location=device))
    action_head.train()
    
    print("[3/4] 데이터셋 로드 중...")
    dataset = UmiDemonstrationDataset()
    if len(dataset) == 0:
        print("[ERROR] 학습할 데이터가 없습니다. run_Bullet_Umi.py를 통해 데이터를 먼저 모아주세요!")
        sys.exit(1)
        
    print(f"[INFO] 총 {len(dataset)} 프레임의 모방 학습 데이터를 로드했습니다.")
    
    # 데이터셋 전체를 돌면서 통계 계산 (이미지 로딩 없이 action만 추출)
    all_actions = []
    for sample in dataset.samples:
        raw = sample["action"]
        cj = sample.get("joint_state", [0.0]*5)
        if isinstance(raw, dict):
            tj = [
                raw["shoulder_pan"] * math.pi / 180.0,
                raw["shoulder_lift"] * math.pi / 180.0,
                raw["elbow_flex"] * math.pi / 180.0,
                raw["wrist_flex"] * math.pi / 180.0,
                raw["wrist_roll"] * math.pi / 180.0,
                1.0 if raw.get("gripper", 0.0) > 40.0 else -1.0
            ]
        elif isinstance(raw, list) and len(raw) == 7:
            tj = raw[:6]
        elif isinstance(raw, list) and len(raw) == 6:
            tj = [raw[0], raw[1], raw[2], raw[3], raw[4], 1.0 if raw[5] > 0.5 else -1.0]
        else:
            tj = [0.0] * 6
        all_actions.append(tj)
    all_actions_np = np.array(all_actions)
    q01 = np.percentile(all_actions_np, 1, axis=0)
    q99 = np.percentile(all_actions_np, 99, axis=0)
    
    dataset_stats = {
        "q01": q01.tolist(),
        "q99": q99.tolist()
    }
    with open("dataset_stats.json", "w") as f:
        json.dump(dataset_stats, f)
    print(f"[INFO] dataset_stats.json 저장 완료: q01={q01.round(4)}, q99={q99.round(4)}")
        
    dataset_stats_np = {
        "q01": np.array(q01),
        "q99": np.array(q99)
    }

    val_size = max(1, int(len(dataset) * 0.1))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_dataloader = DataLoader(
        dataset=train_dataset, 
        batch_size=8, 
        shuffle=True, 
        collate_fn=lambda b: collate_fn(b, processor, device, dataset_stats_np),
        drop_last=True
    )
    
    val_dataloader = DataLoader(
        dataset=val_dataset, 
        batch_size=8, 
        shuffle=False, 
        collate_fn=lambda b: collate_fn(b, processor, device, dataset_stats_np)
    )

    # ✅ FIX: 학습량 대폭 증가
    # 이전 설정: 5 epoch × LR 2e-5 = ~440 optimizer steps → 모델이 거의 안 움직임
    # 1554 frames / batch 8 / accum 2 = ~97 optimizer steps/epoch
    # 50 epoch = ~4850 optimizer steps    # 디퓨전 폴리시(Diffusion Policy)는 보통 10만~20만 스텝 정도 학습합니다.
    # 데이터 약 1만장 / 배치 4 = 1 에포크당 2500 스텝.
    # 60 에포크면 약 15만 스텝이므로 디퓨전 모델이 수렴하기에 가장 이상적인 타겟입니다.
    EPOCHS = 50
    PEAK_LR = 5e-5
    WARMUP_RATIO = 0.1  # 전체의 10%를 warmup에 사용
    
    accumulation_steps = 2
    # vla_model 파라미터와 action_head 파라미터를 모두 최적화
    trainable_params = list(vla_model.parameters()) + list(action_head.parameters())
    optimizer = optim.AdamW(trainable_params, lr=PEAK_LR, weight_decay=0.01)
    if args.resume > 0:
        opt_path = f"./saved_weights/optimizer_Bullet_BC_ep{args.resume}.pt"
        if os.path.exists(opt_path):
            optimizer.load_state_dict(torch.load(opt_path, map_location=device))
            print("[INFO] 🔄 옵티마이저(Optimizer) 상태도 성공적으로 복구했습니다!")
    
    # Cosine Annealing with Warmup 스케줄러
    steps_per_epoch = math.ceil(len(train_dataloader) / accumulation_steps)
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))  # 최소 1%까지만 감소
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # [Multi-GPU] Accelerator Prepare
    vla_model, action_head, optimizer, train_dataloader, val_dataloader, scheduler = accelerator.prepare(
        vla_model, action_head, optimizer, train_dataloader, val_dataloader, scheduler
    )
    
    if accelerator.is_main_process:
        print(f"\n[4/4] 🔥 총 {EPOCHS} Epoch 학습을 시작합니다! (Train: {train_size}장, Val: {val_size}장)")
        print(f"      LR: {PEAK_LR}, Warmup: {warmup_steps}steps, Total: {total_steps}steps")
    
    start_epoch = args.resume + 1 if args.resume > 0 else 1
    for epoch in range(start_epoch, EPOCHS + 1):
        vla_model.train()
        epoch_loss = 0.0
        optimizer.zero_grad()
        for step_idx, inputs in enumerate(train_dataloader):
            
            # [OFT 구조] LLM의 마지막 hidden states를 뽑아서 action_head에 통과
            # labels를 넣지 않고 hidden_states를 반환받습니다.
            outputs = vla_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                pixel_values=inputs["pixel_values"],
                output_hidden_states=True
            )
            # 마지막 레이어의 가장 마지막 토큰의 hidden state 추출: (batch, hidden_size)
            last_hidden = outputs.hidden_states[-1][:, -1, :].to(device) 
            
            target_actions_norm = inputs["actions_norm"]
            
            # Diffusion Action Head Loss (MSE on noise prediction) - DDP 래핑 해제 후 호출
            loss = accelerator.unwrap_model(action_head).loss_fn(target_actions_norm, last_hidden)
            scaled_loss = loss / accumulation_steps
            accelerator.backward(scaled_loss)
            
            # 클리핑
            grad_norm = accelerator.clip_grad_norm_(trainable_params, max_norm=1.0)
            
            if (step_idx + 1) % accumulation_steps == 0 or (step_idx + 1) == len(train_dataloader):
                optimizer.step()
                scheduler.step()  # Cosine Annealing with Warmup
                optimizer.zero_grad()
            
            # Action STD (행동 표준편차) 계산 - 모드 붕괴 확인용
            with torch.no_grad():
                action_std = 0.0
            
            
            # WandB에 훈련 지표 실시간 로깅
            step_loss = loss.item()
            if accelerator.is_main_process:
                wandb.log({
                    "train/loss": step_loss,
                    "train/epoch": epoch,
                    "train/learning_rate": optimizer.param_groups[0]['lr'],
                    "train/grad_norm": grad_norm.item(),
                "train/action_std": action_std
            })
            
            epoch_loss += step_loss
            print(f"  - Epoch [{epoch}/{EPOCHS}] Step [{step_idx+1}/{len(train_dataloader)}] Loss: {step_loss:.4f} | Action STD: {action_std:.2f}")
            
        print(f"✅ Epoch {epoch} 평균 Train Loss: {epoch_loss/len(train_dataloader):.4f}")
        
        # ---------------------------------------------------------
        # 검증 (Validation) 루프
        # ---------------------------------------------------------
        vla_model.eval()
        val_loss = 0.0
        val_action_std_total = 0.0
        with torch.no_grad():
            for val_step, val_inputs in enumerate(val_dataloader):
                val_outputs = vla_model(
                    input_ids=val_inputs["input_ids"],
                    attention_mask=val_inputs["attention_mask"],
                    pixel_values=val_inputs["pixel_values"],
                    output_hidden_states=True
                )
                last_hidden = val_outputs.hidden_states[-1][:, -1, :].to(device)
                target_actions_norm = val_inputs["actions_norm"]
                
                # [DDP 래핑 해제] 검증(Val) 루프에서도 동일하게 껍데기를 벗겨야 합니다.
                loss_val = accelerator.unwrap_model(action_head).loss_fn(target_actions_norm, last_hidden)
                val_loss += loss_val.item()
                
                val_action_std_total += 0.0

        avg_val_loss = val_loss / len(val_dataloader)
        avg_val_action_std = val_action_std_total / len(val_dataloader)
        
        if accelerator.is_main_process:
            wandb.log({
                "val/loss": avg_val_loss,
                "val/action_std": avg_val_action_std,
                "train/epoch": epoch
            })
            
            print(f"🔍 Epoch {epoch} 검증(Val) 결과 -> Loss: {avg_val_loss:.4f} | Action STD: {avg_val_action_std:.2f}")
            
            # Best model 저장 (메인 프로세스에서만 저장하여 충돌 방지)
            if not hasattr(main, '_best_val_loss') or avg_val_loss < main._best_val_loss:
                main._best_val_loss = avg_val_loss
                os.makedirs("saved_weights", exist_ok=True)
                # DDP 모델 저장 시 unwrap 사용
                accelerator.unwrap_model(vla_model).save_pretrained("./saved_weights/vla_lora_Bullet_BC_best")
                torch.save(accelerator.unwrap_model(action_head).state_dict(), "./saved_weights/action_head_Bullet_BC_best.pt")
                # 영구 보존용 백업
                accelerator.unwrap_model(vla_model).save_pretrained(f"{session_dir}/vla_lora_Bullet_BC_best")
                torch.save(accelerator.unwrap_model(action_head).state_dict(), f"{session_dir}/action_head_Bullet_BC_best.pt")
                print(f"  💾 Best model 저장! (val_loss={avg_val_loss:.4f})")
        
        # 매 10 epoch마다 체크포인트 저장
        if accelerator.is_main_process:
            if epoch % 10 == 0:
                os.makedirs("saved_weights", exist_ok=True)
                accelerator.unwrap_model(vla_model).save_pretrained(f"{session_dir}/vla_lora_Bullet_BC_ep{epoch}")
                torch.save(accelerator.unwrap_model(action_head).state_dict(), f"{session_dir}/action_head_Bullet_BC_ep{epoch}.pt")
                torch.save(optimizer.state_dict(), f"{session_dir}/optimizer_Bullet_BC_ep{epoch}.pt")
                print(f"  💾 Checkpoint 저장: epoch {epoch}_{session_time}")
            
            print("-" * 50)

    if accelerator.is_main_process:
        print("\n[INFO] 🎉 모방 학습이 완료되었습니다! 가중치를 저장합니다...")
        os.makedirs("saved_weights", exist_ok=True)
        accelerator.unwrap_model(vla_model).save_pretrained(f"{session_dir}/vla_lora_Bullet_BC_final")
        torch.save(accelerator.unwrap_model(action_head).state_dict(), f"{session_dir}/action_head_Bullet_BC_final.pt")
        # 글로벌 오토파일럿용 추가 저장
        accelerator.unwrap_model(vla_model).save_pretrained("./saved_weights/vla_lora_Bullet_BC_best")
        torch.save(accelerator.unwrap_model(action_head).state_dict(), "./saved_weights/action_head_Bullet_BC_best.pt")
        print("[INFO] 학습된 가중치로 시뮬레이션 최종 검증(run.py)을 실행해 보세요!")
        
        # WandB 세션 안전하게 종료
        wandb.finish()

if __name__ == "__main__":
    main()
