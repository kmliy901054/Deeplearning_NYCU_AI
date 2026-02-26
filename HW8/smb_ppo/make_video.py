import os
import glob
import re
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import moviepy.video.io.ImageSequenceClip

# 基礎環境
import gymnasium as gym
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from shimmy.openai_gym_compatibility import GymV21CompatibilityV0

# Stable Baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# --- 1. 必要設定 ---
ENV_ID = "SuperMarioBros-1-1-v0"
SIMPLE_MOVEMENT = [
    ["NOOP"], ["right"], ["right", "A"], ["right", "B"], ["right", "A", "B"], ["left"],
]

# --- 2. 模型架構 ---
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

class StyleObservation(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env); self.shape = (84, 84)
        self.observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1, 84, 84), dtype=np.float32)
    def observation(self, observation):
        img = Image.fromarray(observation).convert("L").resize(self.shape, resample=Image.BILINEAR)
        return ((np.array(img, dtype=np.float32) / 127.5) - 1.0)[None, :, :]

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
        self.spec = getattr(env, "spec", None)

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

# --- 3. [核心修改] 可錄影的 SkipFrame ---
# 這個 Wrapper 會在執行 skip 的同時，把每一幀都存下來
class RecordingSkipFrame(gym.Wrapper):
    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip
        self.current_step_frames = [] # 用來暫存這一步驟的所有畫面

    def step(self, action):
        total_reward = 0.0
        terminated = False; truncated = False; info = {}
        self.current_step_frames = [] # 清空暫存
        
        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += float(reward)
            
            # --- 抓取當下的畫面 ---
            frame = self._capture()
            if frame is not None:
                self.current_step_frames.append(frame)
            # --------------------

            if terminated or truncated: break
            
        return obs, total_reward, terminated, truncated, info

    def _capture(self):
        # 嘗試從底層抓圖 (與之前成功的邏輯相同)
        try:
            # 1. 嘗試直接 render
            return self.env.render()
        except:
            pass
        
        # 2. 鑽到底層找 .screen (nes_py 專屬)
        curr = self.env
        while hasattr(curr, 'env'):
            if hasattr(curr, 'screen'):
                return curr.screen.copy()
            curr = curr.env
        return None

# --- 4. 環境工廠 ---
def make_env():
    env = gym_super_mario_bros.make(ENV_ID)
    if "TimeLimit" in str(type(env)): env = env.env
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = ForceRenderModeWrapper(env)
    env = GymV21CompatibilityV0(env=env)
    
    # [修改] 使用 RecordingSkipFrame 取代原本的 SkipFrame
    env = RecordingSkipFrame(env, skip=4)
    
    env = StyleObservation(env)
    return env

# --- 5. 錄影流程 ---
def run_and_record(model_path, output_path):
    print(f"   正在載入: {os.path.basename(model_path)}")
    
    env = DummyVecEnv([make_env])
    env = VecFrameStack(env, n_stack=4, channels_order="first")
    
    try:
        model = PPO.load(model_path)
    except Exception as e:
        print(f"   ❌ 權重載入失敗: {e}")
        env.close()
        return

    frames = []
    obs = env.reset()
    done = False
    step = 0
    total_reward = 0
    
    # 為了抓到 RecordingSkipFrame，我們需要一個小工具
    def get_recorder(venv):
        curr = venv.envs[0]
        while hasattr(curr, 'env'):
            if isinstance(curr, RecordingSkipFrame):
                return curr
            curr = curr.env
        return None

    recorder = get_recorder(env)
    if not recorder:
        print("   ❌ 錯誤：找不到 RecordingSkipFrame，無法錄影")
        return

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _ = env.step(action)
        total_reward += reward[0]
        step += 1
        
        # [關鍵] 從 Wrapper 中取出剛剛這 4 個微步產生的 4 張圖
        # 這樣我們就有了完整的動作，沒有任何遺漏
        if recorder.current_step_frames:
            frames.extend(recorder.current_step_frames)
        
        if step > 6000:
            print("      ⚠️ 超過步數上限，強制停止")
            break
            
    env.close()
    
    if len(frames) > 0:
        if len(frames) > 10 and np.array_equal(frames[0], frames[-1]):
             print("      ⚠️ [警告] 畫面可能卡住 (Start == End)")
        else:
             print(f"      ✅ 畫面變化檢測通過，共收集 {len(frames)} 幀")

        try:
            # [修改] FPS 改回 60，因為我們現在每一幀都抓到了
            clip = moviepy.video.io.ImageSequenceClip.ImageSequenceClip(frames, fps=60)
            clip.write_videofile(output_path, logger=None)
            print(f"   ✅ 成功: {output_path} (R={total_reward:.1f})")
        except Exception as e:
            print(f"   ❌ 寫入影片失敗: {e}")
    else:
        print("   ❌ 失敗: 無法抓取畫面")

# --- 6. 主程式 ---
def extract_steps(filename):
    match = re.search(r'(\d+)_steps', filename)
    return int(match.group(1)) if match else 0

def main():
    base_dir = "smb_ppo/runs_smb"
    if not os.path.exists(base_dir): base_dir = "runs_smb"
    
    ckpt_dir = os.path.join(base_dir, "checkpoints")
    best_model_path = os.path.join(base_dir, "best", "best_model.zip")
    output_dir = "all_videos_60fps" # 改個名字
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 掃描 Checkpoints
    zip_files = glob.glob(os.path.join(ckpt_dir, "*.zip"))
    zip_files.sort(key=extract_steps)
    
    print(f"=== 找到 {len(zip_files)} 個 Checkpoints (60 FPS 模式) ===")
    
    # 錄製所有 Checkpoints
    for zip_path in zip_files:
        steps = extract_steps(zip_path)
        output_name = os.path.join(output_dir, f"checkpoint_{steps}.mp4")
        
        if os.path.exists(output_name):
            print(f"⏩ 跳過已存在: {output_name}")
            continue
            
        run_and_record(zip_path, output_name)
        
    print("\n=== 處理 Best Model ===")
    if os.path.exists(best_model_path):
        out_name = os.path.join(output_dir, "best_model.mp4")
        if not os.path.exists(out_name):
            run_and_record(best_model_path, out_name)
        else:
             print(f"⏩ 跳過已存在: {out_name}")
    else:
        print(f"⚠️ 找不到 {best_model_path}")

    print("\n🎉 作業完成！")

if __name__ == "__main__":
    main()