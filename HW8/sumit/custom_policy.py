from typing import Any, Optional, Union, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
from gymnasium import spaces
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import explained_variance


class VisionBackboneExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Box):
        super().__init__(observation_space, features_dim=512)
        assert len(observation_space.shape) == 3, f"Expect (C,H,W), got {observation_space.shape}"
        n_input_channels = observation_space.shape[0]

        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            sample = torch.zeros((1,) + observation_space.shape, dtype=torch.float32)
            n_flatten = self.cnn(sample).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, 512), nn.ReLU())
        self._features_dim = 512

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        if observations.dtype != torch.float32:
            observations = observations.float()
        return self.linear(self.cnn(observations))


class VisionScalarExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Dict):
        assert isinstance(observation_space, spaces.Dict), "VisionScalarExtractor expects a Dict observation space"
        image_space = observation_space["image"]
        scalar_space = observation_space["scalars"]
        super().__init__(observation_space, features_dim=1)

        self.image_extractor = VisionBackboneExtractor(image_space)

        scalar_dim = int(np.prod(scalar_space.shape))
        self.scalar_net = nn.Sequential(
            nn.Linear(scalar_dim, 64),
            nn.ReLU(),
        )
        self._features_dim = self.image_extractor.features_dim + 64

    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        img = observations["image"]
        sc = observations["scalars"]
        if img.dtype != torch.float32:
            img = img.float()
        if sc.dtype != torch.float32:
            sc = sc.float()
        image_feats = self.image_extractor(img)
        scalar_feats = self.scalar_net(sc)
        return torch.cat([image_feats, scalar_feats], dim=1)


class VisionBackbonePolicy(ActorCriticPolicy):
    def __init__(self, *args: Any, **kwargs: Any):
        kwargs["features_extractor_class"] = VisionScalarExtractor
        super().__init__(*args, **kwargs)


class CustomPPO(OnPolicyAlgorithm):
    def __init__(
        self,
        policy: Union[str, type[ActorCriticPolicy]],
        env: Union[GymEnv, str],
        learning_rate: Union[float, Schedule] = 3e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: Union[float, Schedule] = 0.2,
        normalize_advantage: bool = True,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        kl_coef: float = 0.0,
        max_grad_norm: float = 0.5,
        use_sde: bool = False,
        sde_sample_freq: int = -1,
        rollout_buffer_class: Optional[type[RolloutBuffer]] = None,
        rollout_buffer_kwargs: Optional[dict[str, Any]] = None,
        stats_window_size: int = 100,
        tensorboard_log: Optional[str] = None,
        policy_kwargs: Optional[dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[torch.device, str] = "cuda:0",
        _init_setup_model: bool = True,
    ):
        super().__init__(
            policy,
            env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            gamma=gamma,
            gae_lambda=gae_lambda,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            rollout_buffer_class=rollout_buffer_class,
            rollout_buffer_kwargs=rollout_buffer_kwargs,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            device=device,
            seed=seed,
            _init_setup_model=_init_setup_model,
            supported_action_spaces=(spaces.Box, spaces.Discrete, spaces.MultiDiscrete, spaces.MultiBinary),
        )

        if normalize_advantage:
            assert batch_size > 1, "Cannot normalize advantage with batch_size=1"

        if self.env is not None:
            buffer_size = self.env.num_envs * self.n_steps
            assert buffer_size > 1 or (not normalize_advantage), "`n_steps * n_envs` must be > 1."
            if buffer_size % batch_size > 0:
                warnings.warn("Truncated batch warning.")

        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.clip_range = clip_range
        self.normalize_advantage = normalize_advantage
        self.kl_coef = kl_coef

    def _current_clip_range(self) -> float:
        if callable(self.clip_range):
            return float(self.clip_range(self._current_progress_remaining))
        return float(self.clip_range)

    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        entropy_losses, pg_losses, value_losses = [], [], []
        clip_fractions = []
        clip_range_now = self._current_clip_range()

        for _epoch in range(self.n_epochs):
            approx_kl_divs = []

            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()

                advantages = rollout_data.advantages
                if self.normalize_advantage and advantages.numel() > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratio = torch.exp(log_prob - rollout_data.old_log_prob)

                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * torch.clamp(ratio, 1 - clip_range_now, 1 + clip_range_now)
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()
                pg_losses.append(policy_loss.item())

                clip_fraction = torch.mean((torch.abs(ratio - 1) > clip_range_now).float()).item()
                clip_fractions.append(clip_fraction)

                value_loss = F.mse_loss(rollout_data.returns, values)
                value_losses.append(value_loss.item())

                entropy_loss = -torch.mean(entropy) if entropy is not None else -torch.mean(-log_prob)
                entropy_losses.append(entropy_loss.item())

                approx_kl_div = torch.mean(rollout_data.old_log_prob - log_prob)
                approx_kl_divs.append(float(approx_kl_div.item()))

                if self.kl_coef == 0:
                    loss = policy_loss + self.vf_coef * value_loss + self.ent_coef * entropy_loss
                else:
                    loss = policy_loss + self.vf_coef * value_loss + self.ent_coef * entropy_loss + self.kl_coef * approx_kl_div

                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1

        explained_variance_ = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())
        self.logger.record("train/entropy_loss", float(np.mean(entropy_losses)))
        self.logger.record("train/policy_gradient_loss", float(np.mean(pg_losses)))
        self.logger.record("train/value_loss", float(np.mean(value_losses)))
        self.logger.record("train/approx_kl", float(np.mean(approx_kl_divs)))
        self.logger.record("train/clip_fraction", float(np.mean(clip_fractions)))
        self.logger.record("train/loss", float(loss.item()))
        self.logger.record("train/explained_variance", float(explained_variance_))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range_now)

    def learn(
        self,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        tb_log_name: str = "MyPPO",
        reset_num_timesteps: bool = True,
        progress_bar: bool = True
    ):
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )
