# Skill DPPO

이 저장소의 현재 DPPO 학습 경로는 아래 세 파일로 통일한다.

- 학습: `Train/Train_DPPO.py`
- 백그라운드 실행: `Run_file/Run_DPPO.sh`
- 고정 시드 평가: `Run_file/Evaluate_DPPO.py`

별도의 수정판명이나 단계별 실험명은 알고리즘 이름 또는 현재 실행 경로로 쓰지
않는다. 실험마다 Python 또는 셸 파일을 새로 만들지 않고, 한 학습기에 모든
하이퍼파라미터를 `--옵션 값`으로 전달한다. `--run-label`은 결과 식별용 이름일
뿐 학습 동작을 바꾸지 않는다.

## 현재 DPPO 구현 계약

학습기는 실제 역확산 체인과 Gaussian transition log-probability를 저장하고,
마지막 `--ft-denoising-steps` transition에 PPO를 적용한다. 앞쪽 transition은
고정된 BC action head가, 뒤쪽 transition은 학습 가능한 `actor_ft`가 담당한다.
이전 action과 gripper state는 zero-initialized residual conditioner를 통해
학습 가능한 branch에만 들어간다.

보상은 현재의 contact-gated milestone 방식을 그대로 사용한다. critic은
학습 중에만 simulator geometry/contact를 추가로 받는 asymmetric critic이고,
policy에는 해당 privileged state가 들어가지 않는다. 시간 제한 종료는 terminal
실패로 처리하지 않고 bootstrap한다.

BC 데이터 기록과 DPPO의 action 간격은 동일하게 맞춘다. 물리는 500 Hz이고,
action 하나를 15 physics substep 동안 유지하므로 제어 주기는 33.33 Hz, 한 step은
0.03초이다. episode는 정확히 500 action step, 즉 물리 시간 15초이다. 이 timing은
학습과 자동·수동 평가에서 동일한 고정 환경 계약이며 마찰과 큐브 초기 높이는
변경하지 않았다. `time_bonus` 계수는 0.0이므로 step 수에 따른 실제 보상은 없다.

10 Hz에서 쓰던 gamma 0.99와 GAE lambda 0.95의 초 단위 감쇠를 보존하기 위해
33.33 Hz 기본값은 각각 약 0.99699와 0.98473으로 환산한다. diffusion 내부의
`--gamma-denoising`은 환경 제어 주기와 무관하므로 0.99를 유지한다.

checkpoint format v10에는 고정 actor, `actor_ft`, conditioner, critic, optimizer,
하이퍼파라미터 계약과 고정 시드 평가 결과가 함께 저장된다. resume 시 `--epochs`를
제외한 학습 계약이 저장값과 달라지면 즉시 거부한다. 따라서 이어서 학습할 때도
원래 명령의 모든 하이퍼파라미터를 동일하게 다시 적어야 한다.

best checkpoint는 고정 시드 최종 성공률을 최우선으로 선택한다. 동률이면
lower/align/navigation/lift/grasp 순서, floor failure, 평균 보상으로 비교한다.
자동 평가는 기본적으로 매 5 epoch마다 32개 고정 시드를 사용한다. 탐색 중에는
후보마다 동일한 budget을 보장하도록 `--disable-early-stop`을 사용한다.

## 실행 방법

작업 디렉터리는 `/home/kimminje/Merge_Lora/Skill`이다. 다음처럼 실행하면 GPU
하나에 한 작업이 백그라운드로 올라가며, launcher가 고유 log와 PID 파일을 만든다.

```bash
./Run_file/Run_DPPO.sh \
  --gpu 0 \
  --run-label hpo01-bc000-lr2p5e6 \
  --epochs 20 \
  --disable-early-stop \
  --bc-coef 0.00 \
  --actor-lr 2.5e-6 \
  --conditioner-lr 1.0e-5
```

`--gpu`만 launcher가 소비하고, 나머지 옵션은 전부 `Train_DPPO.py`로 그대로
전달된다. GPU당 3개씩 실행할 때도 위 명령을 GPU 0에서 세 번, GPU 1에서 세 번
서로 다른 `--run-label`로 호출하면 된다. 저장 경로는 실행마다 고유하다.

```text
logs/dppo_<run-label>_<session-start>.log
saved_weights/<session-start>/checkpoints/dppo_best.pt
saved_weights/<session-start>/checkpoints/dppo_final.pt
```

20 epoch screening checkpoint를 총 60 epoch까지 이어서 학습하는 예시는 다음과
같다. `--epochs 60`은 추가 60회가 아니라 최종 목표 epoch이다.

```bash
./Run_file/Run_DPPO.sh \
  --gpu 0 \
  --run-label hpo01-continue60 \
  --epochs 60 \
  --disable-early-stop \
  --bc-coef 0.00 \
  --actor-lr 2.5e-6 \
  --conditioner-lr 1.0e-5 \
  --resume saved_weights/<session-start>/checkpoints/dppo_epoch_0020.pt
```

평가는 학습과 겹치지 않는 별도 seed offset으로 100 episode를 실행한다.

```bash
/home/kimminje/miniconda3/envs/env_maniskill_vla/bin/python \
  Run_file/Evaluate_DPPO.py \
  saved_weights/<session-start>/checkpoints/dppo_best.pt \
  --episodes 100 \
  --seed-offset 5000000
```

## 42회 하이퍼파라미터 탐색 기록

기본값은 BC=`--bc-coef`, LR=`--actor-lr`, C-LR=`--conditioner-lr`이다.
BC가 0보다 크면 frozen BC actor가 동일 관측에서 counterfactual diffusion
chain을 샘플링하고, 현재 `actor_ft`와 conditioner가 그 teacher transition의
log-probability를 높이도록 학습한다. BC가 0이면 이 teacher sampling과 loss를
완전히 생략하는 순수 DPPO이다.
1~36번은 seed 42로 20 epoch screening하고, 각 묶음에서 결과를 본 뒤 범위를
좁힌다. 별표(`BC*`, `LR*`)는 앞선 결과로 정하는 현재 최적값이다.

| 번호 | 변경값 | 한 줄 목적 |
|---:|---|---|
| 1 | BC 0.00, LR 2.5e-6, C-LR 1e-5 | 낮은 LR의 순수 PPO 기준선 |
| 2 | BC 0.00, LR 5e-6, C-LR 2e-5 | 중간 LR의 순수 PPO 기준선 |
| 3 | BC 0.00, LR 1e-5, C-LR 4e-5 | 높은 LR의 순수 PPO 기준선 |
| 4 | BC 0.10, LR 2.5e-6, C-LR 1e-5 | 약한 teacher BC와 낮은 LR |
| 5 | BC 0.10, LR 5e-6, C-LR 2e-5 | 약한 teacher BC와 중간 LR |
| 6 | BC 0.10, LR 1e-5, C-LR 4e-5 | 약한 teacher BC와 높은 LR |
| 7 | BC 0.30, LR 2.5e-6, C-LR 1e-5 | 강한 teacher BC와 낮은 LR |
| 8 | BC 0.30, LR 5e-6, C-LR 2e-5 | 강한 teacher BC와 중간 LR |
| 9 | BC 0.30, LR 1e-5, C-LR 4e-5 | 강한 teacher BC와 높은 LR |
| 10 | BC 0.05, LR 5e-6, C-LR 2e-5 | BC 0과 0.1 사이를 세분화 |
| 11 | BC 0.20, LR 5e-6, C-LR 2e-5 | BC 0.1과 0.3 사이를 세분화 |
| 12 | BC 0.50, LR 5e-6, C-LR 2e-5 | 더 강한 teacher BC의 상한 확인 |
| 13 | BC* 아래쪽 중간값, LR* | 현재 최적 BC의 아래 구간 축소 |
| 14 | BC* 위쪽 중간값, LR* | 현재 최적 BC의 위 구간 축소 |
| 15 | BC*, LR* 아래쪽 중간값 | 현재 최적 actor LR의 아래 구간 축소 |
| 16 | BC*, LR* 위쪽 중간값 | 현재 최적 actor LR의 위 구간 축소 |
| 17 | 13~16 최적점의 BC 아래 중간값 | 새 최적 BC 주변을 한 번 더 축소 |
| 18 | 13~16 최적점의 BC 위 중간값 | 새 최적 BC 주변을 한 번 더 축소 |
| 19 | sampling std 0.02, clip 0.05 | 낮은 탐색량 확인 |
| 20 | sampling std 0.10, clip 0.05 | 높은 탐색량 확인 |
| 21 | sampling std 0.05, clip 0.025 | 더 보수적인 PPO update 확인 |
| 22 | sampling std 0.05, clip 0.10 | 더 큰 PPO update 허용성 확인 |
| 23 | sampling std 0.02, clip 0.025 | 낮은 탐색과 보수 update 조합 |
| 24 | sampling std 0.10, clip 0.10 | 높은 탐색과 큰 update 조합 |
| 25 | C-LR = actor LR의 2배 | conditioner의 느린 적응 확인 |
| 26 | C-LR = actor LR의 8배 | conditioner의 빠른 적응 확인 |
| 27 | target KL 0.01 | KL 조기 중단을 더 엄격하게 적용 |
| 28 | target KL 0.04 | KL 조기 중단을 더 느슨하게 적용 |
| 29 | PPO epochs 1 | rollout 재사용 감소 효과 확인 |
| 30 | PPO epochs 4 | rollout 재사용 증가 효과 확인 |
| 31 | gamma 0.994, GAE 0.969 | 구 10 Hz의 0.98/0.90을 33.33 Hz로 환산 |
| 32 | gamma 0.994, GAE 0.994 | 구 10 Hz의 0.98/0.98을 33.33 Hz로 환산 |
| 33 | gamma 0.9985, GAE 0.969 | 구 10 Hz의 0.995/0.90을 33.33 Hz로 환산 |
| 34 | gamma 0.9985, GAE 0.994 | 구 10 Hz의 0.995/0.98을 33.33 Hz로 환산 |
| 35 | critic LR 1e-4 | critic의 느린 학습이 안정적인지 확인 |
| 36 | critic LR 1e-3 | critic의 빠른 학습이 유리한지 확인 |
| 37 | 최종 후보 A, seed 43 | 1위 설정의 seed 재현성 확인 |
| 38 | 최종 후보 A, seed 44 | 1위 설정의 두 번째 재현성 확인 |
| 39 | 최종 후보 B, seed 43 | 2위 설정의 seed 재현성 확인 |
| 40 | 최종 후보 B, seed 44 | 2위 설정의 두 번째 재현성 확인 |
| 41 | 최종 후보 C, seed 43 | 3위 설정의 seed 재현성 확인 |
| 42 | 최종 후보 C, seed 44 | 3위 설정의 두 번째 재현성 확인 |

실행 순서는 다음으로 고정한다.

1. 1~12: BC와 actor LR의 넓은 범위를 확인한다.
2. 13~18: 앞선 결과의 인접 중간값만 선택해 범위를 줄인다.
3. 19~36: 확정한 BC/LR에서 탐색량, PPO update, return/GAE, critic을 한 축씩 비교한다.
4. screening 상위 6개는 같은 checkpoint에서 60 epoch까지 이어서 학습한다.
5. 상위 3개는 120 epoch까지 이어서 학습한다.
6. 37~42는 상위 3개를 seed 43/44로 각각 120 epoch 검증한다.
7. 최종 후보는 학습에 사용하지 않은 seed 5,000,000부터 100 episode로 판단한다.

최종 선택 기준은 평균 보상이 아니라 고정 시드 `milestones/6_success_rate`이며,
목표는 80% 이상이다. 중간 milestone과 conversion, floor failure, timeout,
success CI는 원인 분석 및 동률 판정에 사용한다. 13~18과 37~42의 실제 값은 앞선
결과를 보고 정하며, 정한 즉시 이 표와 실행 명령을 함께 기록한다.
