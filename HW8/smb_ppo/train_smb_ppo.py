import os
import time
import argparse
from typing import Callable, Optional, Dict, Any, Union

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import moviepy.video.io.ImageSequenceClip

# 1. 基礎套件
import gymnasium as gym
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from shimmy.openai_gym_compatibility import GymV21CompatibilityV0

# Stable Baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, BaseCallback
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecFrameStack,
    VecMonitor,
)
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

ENV_ID = "SuperMarioBros-1-1-v0"

SIMPLE_MOVEMENT = [
    ["NOOP"],
    ["right"],
    ["right", "A"],
    ["right", "B"],
    ["right", "A", "B"],
    ["left"],
]

# --- 2. Wrappers & Helpers ---

class VisionBackboneExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 512):
        super().__init__(observation_space, features_dim)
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
            sample = torch.zeros((1, *observation_space.shape))
            n_flatten = self.cnn(sample).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations))

class CustomRewardWrapper(gym.Wrapper):
    def __init__(self, env, *, win_reward=300.0, death_penalty=8.0, time_penalty=0.003,
                 progress_coef_max=0.06, progress_coef_dx=0.002, score_coef=0.5, coin_coef=2.0, gate_dx_norm=8.0,
                 milestone_step=256, milestone_bonus=1.0, stagnation_grace=90, stagnation_penalty=0.05,
                 reward_scale=0.1, print_on_end=True):
        super().__init__(env)
        self.win_reward = win_reward
        self.death_penalty = death_penalty
        self.time_penalty = time_penalty
        self.progress_coef_max = progress_coef_max
        self.progress_coef_dx = progress_coef_dx
        self.score_coef = score_coef
        self.coin_coef = coin_coef
        self.gate_dx_norm = gate_dx_norm
        self.milestone_step = milestone_step
        self.milestone_bonus = milestone_bonus
        self.stagnation_grace = stagnation_grace
        self.stagnation_penalty = stagnation_penalty
        self.reward_scale = reward_scale
        self.print_on_end = print_on_end
        self._prev_x = 0; self._max_x = 0; self._prev_score = 0; self._prev_coins = 0
        self._stagnant_steps = 0; self._next_milestone = 10**9; self._episode_reward = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        x = int(info.get("x_pos", 0))
        self._prev_x = x; self._max_x = x; self._prev_score = int(info.get("score", 0)); self._prev_coins = int(info.get("coins", 0))
        self._stagnant_steps = 0; self._episode_reward = 0.0
        self._next_milestone = (x // self.milestone_step + 1) * self.milestone_step if self.milestone_step > 0 else 10**9
        return obs, info

    def step(self, action):
        obs, orig_reward, terminated, truncated, info = self.env.step(action)
        x = int(info.get("x_pos", self._prev_x))
        score = int(info.get("score", self._prev_score))
        coins = int(info.get("coins", self._prev_coins))
        is_win = info.get("flag_get", False)
        is_dead = (terminated or truncated) and not is_win
        dx = max(0, x - self._prev_x)
        new_max = 0
        if x > self._max_x: new_max = x - self._max_x; self._max_x = x
        
        reward = 0.0
        reward += self.progress_coef_max * new_max
        reward += self.progress_coef_dx * dx
        
        if new_max > 0:
            gate = min(1.0, new_max / self.gate_dx_norm)
            if score > self._prev_score: reward += gate * self.score_coef * (score - self._prev_score)
            if coins > self._prev_coins: reward += gate * self.coin_coef * (coins - self._prev_coins)
            self._stagnant_steps = 0
        else:
            self._stagnant_steps += 1
            
        if self.milestone_step > 0:
            while self._max_x >= self._next_milestone: reward += self.milestone_bonus; self._next_milestone += self.milestone_step
            
        if self._stagnant_steps > self.stagnation_grace: reward -= self.stagnation_penalty
        reward -= self.time_penalty
        if is_dead: reward -= self.death_penalty
        if is_win: reward += self.win_reward
        
        self._prev_x = x; self._prev_score = score; self._prev_coins = coins
        reward *= self.reward_scale
        self._episode_reward += reward
        
        if terminated or truncated:
            info["max_x"] = self._max_x; info["final_score"] = score; info["flag_get"] = is_win
            info["status"] = "win" if is_win else ("dead" if is_dead else "timeout")
            
        return obs, reward, terminated, truncated, info

# [關鍵] Proxy Wrapper: 騙過 Shimmy，解決 render_mode 錯誤
class ForceRenderModeWrapper:
    def __init__(self, env):
        self.env = env
        self.render_mode = "rgb_array"
        self.metadata = getattr(env, "metadata", {})
        if not self.metadata: self.metadata = {}
        self.metadata["render_modes"] = ["rgb_array"]
        self.metadata["render_fps"] = 60
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self.reward_range = getattr(env, "reward_range", None)
        self.spec = getattr(env, "spec", None)
        
        if hasattr(env, "screen"): self.screen = env.screen

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, action):
        return self.env.step(action)

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)

    def close(self):
        return self.env.close()

# [標準] SkipFrame: 用於訓練，效率高，不保存額外畫面
class SkipFrame(gym.Wrapper):
    def __init__(self, env, skip: int = 4):
        super().__init__(env); self._skip = int(skip)
    def step(self, action):
        total_reward = 0.0
        terminated = False; truncated = False; info = {}
        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += float(reward)
            if terminated or truncated: break
        return obs, total_reward, terminated, truncated, info

# [錄影專用] RecordingSkipFrame: 用於 Eval/Video，會保存被 Skip 的畫面
class RecordingSkipFrame(gym.Wrapper):
    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip
        self.current_step_frames = [] 

    def step(self, action):
        total_reward = 0.0
        terminated = False; truncated = False; info = {}
        self.current_step_frames = [] 
        
        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += float(reward)
            
            # 抓取畫面
            frame = self._capture()
            if frame is not None:
                self.current_step_frames.append(frame)

            if terminated or truncated: break
            
        return obs, total_reward, terminated, truncated, info

    def _capture(self):
        # 1. 嘗試直接 render
        try: return self.env.render()
        except: pass
        # 2. 鑽到底層找 .screen (nes_py 專屬)
        curr = self.env
        while hasattr(curr, 'env'):
            if hasattr(curr, 'screen'):
                return curr.screen.copy()
            curr = curr.env
        return None

class StyleObservation(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env); self.shape = (84, 84)
        self.observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1, 84, 84), dtype=np.float32)
    def observation(self, observation):
        img = Image.fromarray(observation).convert("L").resize(self.shape, resample=Image.BILINEAR)
        return ((np.array(img, dtype=np.float32) / 127.5) - 1.0)[None, :, :]

class TensorboardCallback(BaseCallback):
    def __init__(self, verbose=0): super().__init__(verbose)
    def _on_step(self) -> bool:
        if "dones" in self.locals:
             for idx, done in enumerate(self.locals["dones"]):
                 if done:
                     info = self.locals["infos"][idx]
                     if "max_x" in info: self.logger.record("game/max_x", info["max_x"])
                     if "final_score" in info: self.logger.record("game/score", info["final_score"])
                     if "flag_get" in info: self.logger.record("game/flag_get", float(info["flag_get"]))
        return True

class FilteredVecMonitor(VecMonitor):
    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        self.episode_returns += rewards
        self.episode_lengths += 1
        new_infos = list(infos[:])
        for i in range(len(dones)):
            if dones[i]:
                info = infos[i].copy()
                episode_return = self.episode_returns[i]
                episode_length = self.episode_lengths[i]
                episode_info = {"r": episode_return, "l": episode_length, "t": round(time.time() - self.t_start, 6)}
                for key in self.info_keywords: episode_info[key] = info.get(key)
                self.results_writer.write_row(episode_info)
                new_infos[i]["episode"] = episode_info
                self.episode_returns[i] = 0; self.episode_lengths[i] = 0
        return obs, rewards, dones, new_infos

# --- Env Factories ---

# 1. 訓練用環境 (使用標準 SkipFrame)
def _make_train_env(rank: int, seed: int) -> Callable[[], gym.Env]:
    def _thunk():
        try:
            env = gym_super_mario_bros.make(ENV_ID)
        except OverflowError as exc:
            raise RuntimeError("nes-py 與 NumPy 2.x 不相容") from exc

        if "TimeLimit" in str(type(env)): env = env.env
        
        env = JoypadSpace(env, SIMPLE_MOVEMENT)
        
        # 使用 Proxy Wrapper 解決相容性
        env = ForceRenderModeWrapper(env)
        env = GymV21CompatibilityV0(env=env)
        
        env = CustomRewardWrapper(env)
        env = SkipFrame(env, skip=4) # 訓練用，不錄影
        env = StyleObservation(env)
        env.reset(seed=seed + rank)
        return env
    return _thunk

# 2. 錄影用環境 (使用 RecordingSkipFrame)
def _make_video_env(seed: int) -> Callable[[], gym.Env]:
    def _thunk():
        env = gym_super_mario_bros.make(ENV_ID)
        if "TimeLimit" in str(type(env)): env = env.env
        
        env = JoypadSpace(env, SIMPLE_MOVEMENT)
        env = ForceRenderModeWrapper(env)
        env = GymV21CompatibilityV0(env=env)
        
        # 這裡不加 RewardWrapper，因為 Eval/Video 通常看原始分數
        # [關鍵] 使用 RecordingSkipFrame
        env = RecordingSkipFrame(env, skip=4)
        env = StyleObservation(env)
        env.reset(seed=seed)
        return env
    return _thunk

def make_vec_env(n_envs: int, seed: int = 0):
    env_fns = [_make_train_env(i, seed) for i in range(n_envs)]
    return SubprocVecEnv(env_fns, start_method="spawn") if n_envs > 1 else DummyVecEnv(env_fns)

def linear_schedule(initial_value: float, final_value: float) -> Callable[[float], float]:
    def func(progress_remaining: float) -> float:
        return final_value + (initial_value - final_value) * progress_remaining
    return func

# --- [關鍵修復] Manual Video Callback ---
class ManualVideoRecorderCallback(BaseCallback):
    def __init__(self, render_freq: int, n_eval_episodes: int = 1, deterministic: bool = True):
        super().__init__()
        self.render_freq = render_freq
        self.n_eval_episodes = n_eval_episodes
        self.deterministic = deterministic

    def _on_step(self) -> bool:
        if self.n_calls % self.render_freq == 0:
            # 建立錄影專用環境 (使用 RecordingSkipFrame)
            env_fn = _make_video_env(seed=12345)
            env = DummyVecEnv([env_fn])
            env = VecFrameStack(env, n_stack=4, channels_order="first")
            
            video_folder = os.path.join(self.logger.get_dir(), "videos")
            os.makedirs(video_folder, exist_ok=True)
            
            print(f"[{self.num_timesteps}] 開始手動錄影 (60fps mode)...")
            
            for i in range(self.n_eval_episodes):
                frames = []
                obs = env.reset()
                done = False
                
                # 尋找 Recorder Wrapper
                def get_recorder(venv):
                    curr = venv.envs[0]
                    while hasattr(curr, 'env'):
                        if isinstance(curr, RecordingSkipFrame): return curr
                        curr = curr.env
                    return None

                recorder = get_recorder(env)
                
                while not done:
                    action, _ = self.model.predict(obs, deterministic=self.deterministic)
                    obs, _, dones, _ = env.step(action)
                    done = dones[0]
                    
                    # 從 Recorder 取出補幀畫面
                    if recorder and recorder.current_step_frames:
                        frames.extend(recorder.current_step_frames)
                
                if len(frames) > 0:
                    filename = os.path.join(video_folder, f"step-{self.num_timesteps}-ep-{i}.mp4")
                    try:
                        # [關鍵] 使用 60 FPS 輸出
                        clip = moviepy.video.io.ImageSequenceClip.ImageSequenceClip(frames, fps=60)
                        clip.write_videofile(filename, logger=None)
                        print(f"錄影已儲存: {filename} (Frames: {len(frames)})")
                    except Exception as e:
                        print(f"存檔失敗: {e}")
                else:
                    print("警告：frames 為空")

            env.close()
        return True

# --- Main ---

def record_final_video(model: PPO, out_dir: str, name_prefix: str = "final"):
    os.makedirs(out_dir, exist_ok=True)
    
    # 建立錄影環境
    env_fn = _make_video_env(seed=456)
    env = DummyVecEnv([env_fn])
    env = VecFrameStack(env, n_stack=4, channels_order="first")
    
    print(f"開始錄製推論影片 ({name_prefix})...")
    
    def get_recorder(venv):
        curr = venv.envs[0]
        while hasattr(curr, 'env'):
            if isinstance(curr, RecordingSkipFrame): return curr
            curr = curr.env
        return None
    
    recorder = get_recorder(env)

    for i in range(3): # 錄 3 局
        frames = []
        obs = env.reset()
        done = False
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, _ = env.step(action)
            done = dones[0]
            
            if recorder and recorder.current_step_frames:
                frames.extend(recorder.current_step_frames)

        if len(frames) > 0:
            filename = os.path.join(out_dir, f"{name_prefix}-ep-{i}.mp4")
            try:
                clip = moviepy.video.io.ImageSequenceClip.ImageSequenceClip(frames, fps=60)
                clip.write_videofile(filename, logger=None)
                print(f"Saved: {filename}")
            except Exception as e:
                print(e)
    env.close()
    print("錄製完成")

def main(args):
    actual_eval_freq = max(args.eval_freq // args.n_envs, 1)
    
    print(f"=== 訓練設定 (High Performance) ===")
    print(f"Total Steps: {args.total_steps}, Envs: {args.n_envs}")
    print(f"LR Schedule: {args.lr_start} -> {args.lr_end}")
    
    run_dir = os.path.join("smb_ppo", "runs_smb")
    for d in ["checkpoints", "best", "eval", "videos", "tb"]: os.makedirs(os.path.join(run_dir, d), exist_ok=True)

    # 1. Train Env (使用標準 SkipFrame, Subproc 加速)
    train_env = make_vec_env(n_envs=args.n_envs, seed=args.seed)
    train_env = VecFrameStack(train_env, n_stack=4, channels_order="first")
    train_env = FilteredVecMonitor(train_env, filename=os.path.join(run_dir, "monitor.csv"), info_keywords=("max_x", "final_score", "flag_get", "status"))

    # 2. Eval Env (標準評估用，不錄影)
    eval_env = make_vec_env(n_envs=1, seed=args.seed + 123)
    eval_env = VecFrameStack(eval_env, n_stack=4, channels_order="first")
    eval_env = VecMonitor(eval_env)

    model = PPO(
        "CnnPolicy",
        train_env,
        learning_rate=linear_schedule(args.lr_start, args.lr_end),
        n_steps=1024,
        batch_size=2048,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=args.ent_coef,
        verbose=1,
        tensorboard_log=os.path.join(run_dir, "tb"),
        seed=args.seed,
        policy_kwargs=dict(
            features_extractor_class=VisionBackboneExtractor,
            features_extractor_kwargs=dict(features_dim=512),
            normalize_images=False, 
        ),
    )

    save_freq = max(args.eval_freq, 50000)

    eval_cb = EvalCallback(
        eval_env, 
        best_model_save_path=os.path.join(run_dir, "best"), 
        log_path=os.path.join(run_dir, "eval"), 
        eval_freq=actual_eval_freq, 
        n_eval_episodes=1, 
        deterministic=True
    )
    
    # 手動錄影 Callback (使用 60fps 邏輯)
    video_cb = ManualVideoRecorderCallback(
        render_freq=actual_eval_freq, 
        n_eval_episodes=1,
        deterministic=True
    )

    start_time = time.time()
    try:
        model.learn(total_timesteps=args.total_steps, callback=[
            CheckpointCallback(save_freq=save_freq, save_path=os.path.join(run_dir, "checkpoints"), name_prefix="PPO_SMB"),
            eval_cb,
            video_cb,
            TensorboardCallback()
        ])
    finally:
        train_env.close(); eval_env.close()

    if os.path.exists(os.path.join(run_dir, "best", "best_model.zip")):
        record_final_video(PPO.load(os.path.join(run_dir, "best", "best_model.zip")), os.path.join(run_dir, "videos"), "inference-best")
    else:
        record_final_video(model, os.path.join(run_dir, "videos"), "inference-final")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--total_steps", type=int, default=15_000_000)
    parser.add_argument("--eval_freq", type=int, default=500_000)
    parser.add_argument("--n_envs", type=int, default=20) 
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr_start", type=float, default=1e-4)
    parser.add_argument("--lr_end", type=float, default=5e-5)
    parser.add_argument("--ent_coef", type=float, default=0.02)
    main(parser.parse_args())