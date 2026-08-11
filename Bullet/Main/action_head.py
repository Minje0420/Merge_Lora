import torch
import torch.nn as nn
import math

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class ResidualBlock(nn.Module):
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.act = nn.Mish()
        self.fc2 = nn.Linear(dim, dim)
        # FiLM conditioning (Feature-wise Linear Modulation)
        # 논문(DiffusionVLA)에서 자주 사용하는 방식: 시간(t)과 이미지/텍스트 조건(cond)를 행동 예측 레이어에 주입
        self.cond_proj = nn.Linear(cond_dim, dim * 2)

    def forward(self, x, cond):
        h = self.fc1(x)
        h = self.norm1(h)
        # cond_proj를 통해 scale과 shift를 예측하여 피처를 조정합니다 (FiLM 기법)
        scale, shift = self.cond_proj(cond).chunk(2, dim=-1)
        h = h * (1 + scale) + shift
        h = self.act(h)
        h = self.fc2(h)
        return x + h

class DiffusionActionHead(nn.Module):
    def __init__(self, input_dim=4096, action_dim=6, hidden_dim=256, num_layers=4, num_train_timesteps=100):
        super().__init__()
        self.action_dim = action_dim
        self.num_train_timesteps = num_train_timesteps
        
        # DDPM 노이즈 스케줄 파라미터 (Linear Schedule)
        beta = torch.linspace(0.0001, 0.02, num_train_timesteps)
        alpha = 1.0 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)
        
        self.register_buffer('beta', beta)
        self.register_buffer('alpha', alpha)
        self.register_buffer('alpha_bar', alpha_bar)
        
        # 네트워크 컴포넌트
        self.time_emb = SinusoidalPosEmb(hidden_dim)
        # OpenVLA의 4096차원 Hidden State를 줄여서 계산 속도 확보
        self.vla_proj = nn.Linear(input_dim, hidden_dim)
        
        self.action_proj = nn.Linear(action_dim, hidden_dim)
        
        # 여러 층의 Residual Block을 통과하며 노이즈를 예측
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, cond_dim=hidden_dim * 2) for _ in range(num_layers)
        ])
        
        self.final_proj = nn.Linear(hidden_dim, action_dim)

    def forward(self, noisy_action, timesteps, vla_hidden):
        """
        noisy_action: [Batch, 6] - 노이즈가 낀 관절 목표값
        timesteps: [Batch] - 현재 디퓨전 타임스텝
        vla_hidden: [Batch, 4096] - OpenVLA가 내뱉은 시각+언어 결합 벡터
        """
        t_emb = self.time_emb(timesteps).to(vla_hidden.dtype)
        v_emb = self.vla_proj(vla_hidden)
        
        # Time 임베딩과 VLA 임베딩을 결합하여 Condition 생성
        cond = torch.cat([t_emb, v_emb], dim=-1) 
        
        x = self.action_proj(noisy_action)
        for block in self.blocks:
            x = block(x, cond)
            
        return self.final_proj(x)
        
    def loss_fn(self, clean_action, vla_hidden):
        """
        학습용 함수: 깔끔한 원본 데이터에 노이즈를 씌운 뒤, 모델이 그 노이즈를 정확히 맞추는지 MSE Loss 계산
        """
        batch_size = clean_action.shape[0]
        device = clean_action.device
        
        # dtype 맞추기 (Float32 -> BFloat16)
        clean_action = clean_action.to(vla_hidden.dtype)
        
        # 1. 랜덤 타임스텝 샘플링
        t = torch.randint(0, self.num_train_timesteps, (batch_size,), device=device).long()
        
        # 2. 정답 행동(clean_action)에 스케줄에 맞춰 노이즈 섞기
        noise = torch.randn_like(clean_action)
        a_bar = self.alpha_bar[t].view(-1, 1).to(clean_action.dtype)
        noisy_action = torch.sqrt(a_bar) * clean_action + torch.sqrt(1 - a_bar) * noise
        
        # 3. 모델이 혼합된 노이즈를 예측
        noise_pred = self.forward(noisy_action, t, vla_hidden)
        
        # 4. 정답 노이즈와 예측된 노이즈 간의 차이(MSE) 계산
        loss = nn.functional.mse_loss(noise_pred, noise)
        return loss

    @torch.no_grad()
    def sample(self, vla_hidden):
        self.eval()
        device = vla_hidden.device
        batch_size = vla_hidden.shape[0]
        
        # [BUG FIX] bfloat16 텐서로 100번 반복 샘플링 시 수치 불안정(NaN) 폭발 방지를 위해 float32 강제 변환
        vla_hidden = vla_hidden.to(torch.float32)
        
        # [CRITICAL FIX] 가중치(checkpoint)에 저장된 bfloat16 버퍼(alpha_bar)가 1.0으로 깎여서 0으로 나누어지는 버그 방지
        # 샘플링할 때마다 32비트 고정밀도로 스케줄러를 즉석에서 새로 계산하여 사용합니다.
        beta = torch.linspace(0.0001, 0.02, self.num_train_timesteps, dtype=torch.float32, device=device)
        alpha = 1.0 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)
        
        # 순수한 랜덤 노이즈 생성
        action = torch.randn((batch_size, self.action_dim), device=device, dtype=torch.float32)
        
        # DDPM 역방향 샘플링 (100 -> 0)
        for t in reversed(range(self.num_train_timesteps)):
            t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)
            noise_pred = self.forward(action, t_tensor, vla_hidden)
            
            alpha_t = alpha[t]
            alpha_bar_t = alpha_bar[t]
            
            if t > 0:
                alpha_bar_t_prev = alpha_bar[t-1]
                sigma_t = torch.sqrt((1 - alpha_bar_t_prev) / (1 - alpha_bar_t) * (1 - alpha_t))
                noise = torch.randn_like(action)
            else:
                sigma_t = 0.0
                noise = torch.zeros_like(action)
                
            # 노이즈를 덜어내는 수식
            mean = (1 / torch.sqrt(alpha_t)) * (action - ((1 - alpha_t) / torch.sqrt(1 - alpha_bar_t)) * noise_pred)
            action = mean + sigma_t * noise
            
        return action
