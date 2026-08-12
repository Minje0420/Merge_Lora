import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class DiffusionChainSample:
    """A sampled action together with the exact reverse-diffusion trajectory."""

    action: torch.Tensor
    unclipped_action: torch.Tensor
    chain: torch.Tensor
    timesteps: torch.Tensor
    log_probs: torch.Tensor
    log_prob_components: torch.Tensor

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
    EXPLORATION_MODE = "exploration"
    DDPM_EVAL_MODE = "ddpm_eval"
    NATIVE_DDPM_MIN_STD = 1e-3
    FINAL_ACTION_CLIP_VALUE = 1.0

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
    
    def forward_with_features(self, noisy_action, timesteps, vla_hidden):
        """
        forward와 동일하지만, Dispersive Loss 계산용 중간 레이어 피처를 함께 반환합니다.
        Returns: (noise_pred, [v_emb, block0_out, block1_out, ...])
        """
        t_emb = self.time_emb(timesteps).to(vla_hidden.dtype)
        v_emb = self.vla_proj(vla_hidden)
        cond = torch.cat([t_emb, v_emb], dim=-1)
        x = self.action_proj(noisy_action)
        features = [v_emb]
        for block in self.blocks:
            x = block(x, cond)
            features.append(x)
        return self.final_proj(x), features
        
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

    def _float_schedule(self, device):
        """Rebuild the schedule in fp32 to avoid bfloat16 alpha_bar rounding."""
        beta = torch.linspace(
            0.0001,
            0.02,
            self.num_train_timesteps,
            dtype=torch.float32,
            device=device,
        )
        alpha = 1.0 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)
        return beta, alpha, alpha_bar

    def reverse_transition_stats(
        self,
        x_t,
        timesteps,
        vla_hidden,
        min_std=0.05,
    ):
        """Return p_theta(x_{t-1} | x_t, observation) mean and std.

        DPPO needs this Gaussian transition distribution for every denoising
        step.  A small standard-deviation floor keeps the likelihood finite at
        late denoising steps, including t=0, and provides on-manifold
        exploration during RL fine-tuning.
        """
        x_t = x_t.to(torch.float32)
        vla_hidden = vla_hidden.to(torch.float32)
        timesteps = timesteps.long()
        beta, alpha, alpha_bar = self._float_schedule(x_t.device)

        noise_pred = self.forward(x_t, timesteps, vla_hidden).to(torch.float32)
        alpha_t = alpha[timesteps].view(-1, 1)
        alpha_bar_t = alpha_bar[timesteps].view(-1, 1)
        mean = (1.0 / torch.sqrt(alpha_t)) * (
            x_t
            - ((1.0 - alpha_t) / torch.sqrt(1.0 - alpha_bar_t)) * noise_pred
        )

        prev_inds = torch.clamp(timesteps - 1, min=0)
        alpha_bar_prev = alpha_bar[prev_inds].view(-1, 1)
        posterior_var = (
            beta[timesteps].view(-1, 1)
            * (1.0 - alpha_bar_prev)
            / (1.0 - alpha_bar_t)
        )
        posterior_var = torch.where(
            (timesteps > 0).view(-1, 1),
            posterior_var,
            torch.zeros_like(posterior_var),
        )
        std = torch.sqrt(torch.clamp(posterior_var, min=0.0))
        std = torch.clamp(std, min=float(min_std))
        return mean, std

    @staticmethod
    def gaussian_transition_log_prob_components(x_prev, mean, std):
        """Gaussian log probability before reducing action dimensions."""
        return (
            -0.5 * ((x_prev - mean) / std).square()
            - torch.log(std)
            - 0.5 * math.log(2.0 * math.pi)
        )

    @classmethod
    def gaussian_transition_log_prob(cls, x_prev, mean, std):
        """Mean Gaussian log probability over action dimensions."""
        return cls.gaussian_transition_log_prob_components(
            x_prev, mean, std
        ).mean(dim=-1)

    @classmethod
    def sampling_std(cls, native_std, timesteps, sampling_mode, min_sampling_std):
        """Select training-exploration or native-DDPM evaluation noise."""
        if sampling_mode == cls.EXPLORATION_MODE:
            if float(min_sampling_std) <= 0.0:
                raise ValueError("min_sampling_std must be positive for exploration")
            return torch.clamp(native_std, min=float(min_sampling_std))
        if sampling_mode == cls.DDPM_EVAL_MODE:
            eval_std = torch.clamp(native_std, min=cls.NATIVE_DDPM_MIN_STD)
            return torch.where(
                (timesteps > 0).view(-1, 1),
                eval_std,
                torch.zeros_like(eval_std),
            )
        raise ValueError(
            f"Unknown sampling_mode={sampling_mode!r}; expected "
            f"{cls.EXPLORATION_MODE!r} or {cls.DDPM_EVAL_MODE!r}"
        )

    @staticmethod
    def clipped_transition_noise(reference, generator, randn_clip_value):
        """Draw reverse-process noise with the truncation used by DPPO."""
        if float(randn_clip_value) <= 0.0:
            raise ValueError("randn_clip_value must be positive")
        noise = torch.randn(
            reference.shape,
            device=reference.device,
            dtype=reference.dtype,
            generator=generator,
        )
        return torch.clamp(
            noise,
            -float(randn_clip_value),
            float(randn_clip_value),
        )

    def transition_log_prob(
        self,
        x_t,
        x_prev,
        timesteps,
        vla_hidden,
        min_std=0.05,
    ):
        mean, std = self.reverse_transition_stats(
            x_t,
            timesteps,
            vla_hidden,
            min_std=min_std,
        )
        return self.gaussian_transition_log_prob(x_prev, mean, std)

    def transition_log_prob_components(
        self,
        x_t,
        x_prev,
        timesteps,
        vla_hidden,
        min_std=0.05,
    ):
        mean, std = self.reverse_transition_stats(
            x_t,
            timesteps,
            vla_hidden,
            min_std=min_std,
        )
        return self.gaussian_transition_log_prob_components(x_prev, mean, std)

    @torch.no_grad()
    def sample_with_chain(
        self,
        vla_hidden,
        sampling_mode=EXPLORATION_MODE,
        min_sampling_std=0.05,
        min_logprob_std=None,
        randn_clip_value=3.0,
        final_action_clip_value=FINAL_ACTION_CLIP_VALUE,
        initial_noise=None,
        generator=None,
    ):
        """Sample an action and retain the chain/log-probs required by DPPO.

        Chain order is x_T, x_{T-1}, ..., x_0.  ``log_probs[:, i]`` is the
        likelihood of ``chain[:, i + 1]`` conditioned on ``chain[:, i]``.
        """
        was_training = self.training
        self.eval()
        vla_hidden = vla_hidden.to(torch.float32)
        batch_size = vla_hidden.shape[0]
        device = vla_hidden.device

        if min_logprob_std is None:
            min_logprob_std = min_sampling_std
        if float(min_logprob_std) <= 0.0:
            raise ValueError("min_logprob_std must be positive")
        if (
            final_action_clip_value is not None
            and float(final_action_clip_value) <= 0.0
        ):
            raise ValueError("final_action_clip_value must be positive or None")

        if initial_noise is not None:
            x_t = initial_noise.to(device=device, dtype=torch.float32)
        else:
            x_t = torch.randn(
                (batch_size, self.action_dim),
                device=device,
                dtype=torch.float32,
                generator=generator,
            )

        chain = [x_t]
        log_probs = []
        log_prob_components = []
        unclipped_action = None
        ordered_timesteps = list(reversed(range(self.num_train_timesteps)))
        for t in ordered_timesteps:
            t_batch = torch.full(
                (batch_size,), t, device=device, dtype=torch.long
            )
            mean, native_std = self.reverse_transition_stats(
                x_t,
                t_batch,
                vla_hidden,
                min_std=0.0,
            )
            sampling_std = self.sampling_std(
                native_std,
                t_batch,
                sampling_mode,
                min_sampling_std,
            )
            transition_noise = self.clipped_transition_noise(
                mean,
                generator,
                randn_clip_value,
            )
            x_prev = mean + sampling_std * transition_noise
            if t == 0:
                unclipped_action = x_prev
                if final_action_clip_value is not None:
                    x_prev = torch.clamp(
                        x_prev,
                        -float(final_action_clip_value),
                        float(final_action_clip_value),
                    )
            logprob_std = torch.clamp(native_std, min=float(min_logprob_std))
            components = self.gaussian_transition_log_prob_components(
                x_prev, mean, logprob_std
            )
            log_prob_components.append(components)
            log_probs.append(components.mean(dim=-1))
            chain.append(x_prev)
            x_t = x_prev

        if was_training:
            self.train()
        return DiffusionChainSample(
            action=x_t,
            unclipped_action=unclipped_action,
            chain=torch.stack(chain, dim=1),
            timesteps=torch.tensor(
                ordered_timesteps, device=device, dtype=torch.long
            ),
            log_probs=torch.stack(log_probs, dim=1),
            log_prob_components=torch.stack(log_prob_components, dim=1),
        )

    @torch.no_grad()
    def sample(self, vla_hidden):
        return self.sample_with_chain(
            vla_hidden,
            sampling_mode=self.DDPM_EVAL_MODE,
            min_logprob_std=0.1,
            randn_clip_value=3.0,
        ).action


class DPPOFineTuningPolicy(nn.Module):
    """Official-style DPPO actor split for partial denoising fine-tuning.

    ``actor`` is the frozen BC policy used for the early reverse-diffusion
    transitions. ``actor_ft`` starts as an exact copy and is used only for the
    final ``ft_denoising_steps`` transitions, where PPO log probabilities are
    optimized. Keeping the early actor frozen is required because those
    transitions are omitted from the PPO likelihood ratio.
    """

    STRUCTURE_NAME = "frozen_base_last_k"

    def __init__(self, actor, ft_denoising_steps):
        super().__init__()
        if not isinstance(actor, DiffusionActionHead):
            raise TypeError("actor must be a DiffusionActionHead")
        if not 1 <= int(ft_denoising_steps) <= actor.num_train_timesteps:
            raise ValueError(
                "ft_denoising_steps must be between 1 and num_train_timesteps"
            )

        self.actor = actor
        self.actor_ft = copy.deepcopy(actor)
        self.ft_denoising_steps = int(ft_denoising_steps)

        self.actor.eval()
        for parameter in self.actor.parameters():
            parameter.requires_grad = False
        for parameter in self.actor_ft.parameters():
            parameter.requires_grad = True

    @property
    def action_dim(self):
        return self.actor.action_dim

    @property
    def num_train_timesteps(self):
        return self.actor.num_train_timesteps

    def train(self, mode=True):
        """Train only the fine-tuned branch; the BC actor always stays in eval."""
        super().train(mode)
        self.actor.eval()
        self.actor_ft.train(mode)
        return self

    def reverse_transition_stats(self, *args, **kwargs):
        """Return transition statistics from the trainable final-step actor."""
        return self.actor_ft.reverse_transition_stats(*args, **kwargs)

    def transition_log_prob(self, *args, **kwargs):
        """Evaluate PPO likelihoods only under the trainable final-step actor."""
        return self.actor_ft.transition_log_prob(*args, **kwargs)

    def transition_log_prob_components(self, *args, **kwargs):
        """Return unreduced PPO likelihoods for official per-dimension clipping."""
        return self.actor_ft.transition_log_prob_components(*args, **kwargs)

    @torch.no_grad()
    def sample_with_chain(
        self,
        base_vla_hidden,
        ft_vla_hidden,
        sampling_mode=DiffusionActionHead.EXPLORATION_MODE,
        min_sampling_std=0.05,
        min_logprob_std=None,
        randn_clip_value=3.0,
        final_action_clip_value=DiffusionActionHead.FINAL_ACTION_CLIP_VALUE,
        initial_noise=None,
        generator=None,
    ):
        """Sample with frozen early steps and fine-tuned final steps.

        For DDPM timesteps ``T-1, ..., 0``, the frozen BC actor handles
        ``t >= ft_denoising_steps`` and ``actor_ft`` handles
        ``t < ft_denoising_steps``. The returned chain keeps the same ordering
        and likelihood convention as :meth:`DiffusionActionHead.sample_with_chain`.
        """
        if base_vla_hidden.shape != ft_vla_hidden.shape:
            raise ValueError("base and fine-tuned VLA hidden states must match")

        ft_was_training = self.actor_ft.training
        self.actor.eval()
        self.actor_ft.eval()
        base_vla_hidden = base_vla_hidden.to(torch.float32)
        ft_vla_hidden = ft_vla_hidden.to(torch.float32)
        batch_size = base_vla_hidden.shape[0]
        device = base_vla_hidden.device

        if min_logprob_std is None:
            min_logprob_std = min_sampling_std
        if float(min_logprob_std) <= 0.0:
            raise ValueError("min_logprob_std must be positive")
        if (
            final_action_clip_value is not None
            and float(final_action_clip_value) <= 0.0
        ):
            raise ValueError("final_action_clip_value must be positive or None")

        if initial_noise is not None:
            x_t = initial_noise.to(device=device, dtype=torch.float32)
            expected_shape = (batch_size, self.action_dim)
            if tuple(x_t.shape) != expected_shape:
                raise ValueError(
                    f"initial_noise must have shape {expected_shape}, got {tuple(x_t.shape)}"
                )
        else:
            x_t = torch.randn(
                (batch_size, self.action_dim),
                device=device,
                dtype=torch.float32,
                generator=generator,
            )

        chain = [x_t]
        log_probs = []
        log_prob_components = []
        unclipped_action = None
        ordered_timesteps = list(reversed(range(self.num_train_timesteps)))
        for t in ordered_timesteps:
            t_batch = torch.full(
                (batch_size,), t, device=device, dtype=torch.long
            )
            if t < self.ft_denoising_steps:
                active_actor = self.actor_ft
                active_hidden = ft_vla_hidden
            else:
                active_actor = self.actor
                active_hidden = base_vla_hidden
            mean, native_std = active_actor.reverse_transition_stats(
                x_t,
                t_batch,
                active_hidden,
                min_std=0.0,
            )
            sampling_std = active_actor.sampling_std(
                native_std,
                t_batch,
                sampling_mode,
                min_sampling_std,
            )
            transition_noise = active_actor.clipped_transition_noise(
                mean,
                generator,
                randn_clip_value,
            )
            x_prev = mean + sampling_std * transition_noise
            if t == 0:
                unclipped_action = x_prev
                if final_action_clip_value is not None:
                    x_prev = torch.clamp(
                        x_prev,
                        -float(final_action_clip_value),
                        float(final_action_clip_value),
                    )
            logprob_std = torch.clamp(native_std, min=float(min_logprob_std))
            components = active_actor.gaussian_transition_log_prob_components(
                x_prev, mean, logprob_std
            )
            log_prob_components.append(components)
            log_probs.append(components.mean(dim=-1))
            chain.append(x_prev)
            x_t = x_prev

        if ft_was_training:
            self.actor_ft.train()
        return DiffusionChainSample(
            action=x_t,
            unclipped_action=unclipped_action,
            chain=torch.stack(chain, dim=1),
            timesteps=torch.tensor(
                ordered_timesteps, device=device, dtype=torch.long
            ),
            log_probs=torch.stack(log_probs, dim=1),
            log_prob_components=torch.stack(log_prob_components, dim=1),
        )
