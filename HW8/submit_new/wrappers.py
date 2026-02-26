import numpy as np
import gymnasium as gym
import torchvision.transforms as T
import retro
from collections import deque

# =========================================================
# 1) Observation preprocess
# =========================================================
class PreprocessObsWrapper(gym.ObservationWrapper):
    """84x84 grayscale, normalize to [-1, 1], output (1,84,84) float32."""

    def __init__(self, env):
        super().__init__(env)
        low = np.full((1, 84, 84), -1.0, dtype=np.float32)
        high = np.full((1, 84, 84), 1.0, dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

        self.pipeline = T.Compose([
            T.ToTensor(),
            T.Grayscale(num_output_channels=1),
            T.Resize((84, 84), antialias=True),
            T.Normalize(mean=[0.5], std=[0.5]),
            T.Lambda(lambda x: x.numpy().astype(np.float32)),
        ])

    def observation(self, observation):
        return self.pipeline(observation)

# =========================================================
# 2) Discretize actions
# =========================================================
class DiscreteActionWrapper(gym.ActionWrapper):
    """MultiBinary -> Discrete by mapping combos (list[list[str]])."""

    def __init__(self, env, combos):
        super().__init__(env)
        self.buttons = list(env.unwrapped.buttons)
        self.button_to_idx = {b: i for i, b in enumerate(self.buttons)}
        self.combos = combos
        self.action_space = gym.spaces.Discrete(len(combos))

        self._mapped = []
        n = env.action_space.n
        for keys in combos:
            a = np.zeros(n, dtype=np.int8)
            for k in keys:
                if k in self.button_to_idx:
                    a[self.button_to_idx[k]] = 1
            self._mapped.append(a)

    def action(self, act):
        return self._mapped[int(act)].copy()

# =========================================================
# 3) Action repeat / frame-skip
# =========================================================
class ActionRepeatWrapper(gym.Wrapper):
    """Repeat same action repeat times and sum env rewards."""

    def __init__(self, env, repeat=4):
        super().__init__(env)
        assert repeat >= 1
        self.repeat = int(repeat)

    def step(self, action):
        total_reward = 0.0
        terminated = truncated = False
        info = {}
        obs = None

        for _ in range(self.repeat):
            obs, r, terminated, truncated, info = self.env.step(action)
            total_reward += float(r)
            if terminated or truncated:
                break

        return obs, total_reward, terminated, truncated, info

# =========================================================
# 4) Extra info from RAM (x_pos with area change)
# =========================================================
class ExtraInfoWrapper(gym.Wrapper):
    """Add robust x_pos (cumulative across area transitions).

    Exposes in info:
      - x_pos: cumulative x (monotonic-ish)
      - x_pos_local: local x inside current area
      - area_change: bool
      - area_offset: cumulative offset
      - y_pos: y position
    """

    X_POS_LOW = 0x0094
    X_POS_HIGH = 0x0095
    Y_POS_LOW = 0x0096
    Y_POS_HIGH = 0x0097

    def __init__(
        self,
        env,
        area_jump_threshold=512,
        new_area_max_x=96,
        cooldown_steps=30,
        debug_print=False,
    ):
        super().__init__(env)
        self.area_jump_threshold = int(area_jump_threshold)
        self.new_area_max_x = int(new_area_max_x)
        self.cooldown_steps = int(cooldown_steps)
        self.debug_print = bool(debug_print)

        self._episode_start_x = None
        self._cum_offset = 0
        self._last_x_world = None
        self._cooldown = 0

    @staticmethod
    def _read_u16(lo, hi) -> int:
        return ((int(hi) & 0xFF) << 8) | (int(lo) & 0xFF)

    def reset(self, **kwargs):
        self._episode_start_x = None
        self._cum_offset = 0
        self._last_x_world = None
        self._cooldown = 0
        obs, info = self.env.reset(**kwargs)
        return obs, self._inject(info, done_like=False)

    def _inject(self, info, done_like: bool):
        ram = self.env.unwrapped.get_ram()
        if ram is None:
            return info

        x_world = self._read_u16(ram[self.X_POS_LOW], ram[self.X_POS_HIGH])
        y_world = self._read_u16(ram[self.Y_POS_LOW], ram[self.Y_POS_HIGH])
        info["y_pos"] = int(y_world)

        if self._episode_start_x is None:
            self._episode_start_x = x_world
            self._last_x_world = x_world

        # 不在 episode 結束/重置時判 area_change（避免誤判）
        if done_like:
            self._cooldown = 0
        else:
            if self._cooldown > 0:
                self._cooldown -= 1
            else:
                drop = int(self._last_x_world) - int(x_world)
                if drop >= self.area_jump_threshold and x_world <= self.new_area_max_x:
                    prev_progress = max(0, int(self._last_x_world) - int(self._episode_start_x))
                    self._cum_offset += int(prev_progress)
                    self._episode_start_x = x_world
                    self._cooldown = self.cooldown_steps

                    info["area_change"] = True
                    info["area_offset"] = int(self._cum_offset)
                    if self.debug_print:
                        print(
                            f">>> 🚪 area_change! offset={self._cum_offset} "
                            f"x_world={x_world} last={self._last_x_world} drop={drop}"
                        )

        self._last_x_world = x_world

        x_local = max(0, int(x_world) - int(self._episode_start_x))
        x_cum = int(self._cum_offset + x_local)

        info["x_pos_local"] = int(x_local)
        info["x_pos"] = int(x_cum)
        return info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        # ✅ 不要靠 info["death"]（因為 death 是 LifeTerminationWrapper 後面才加的）
        done_like = bool(terminated or truncated)
        return obs, reward, terminated, truncated, self._inject(info, done_like=done_like)

# =========================================================
# 5) Life termination
# =========================================================
class LifeTerminationWrapper(gym.Wrapper):
    """If lives decrease -> terminate and mark info['death']=True."""

    def __init__(self, env):
        super().__init__(env)
        self._prev_lives = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_lives = info.get("lives")
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        lives = info.get("lives")
        if lives is not None and self._prev_lives is not None and lives < self._prev_lives:
            terminated = True
            info["death"] = True
        self._prev_lives = lives
        return obs, reward, terminated, truncated, info

# =========================================================
# 6) Win termination by X threshold (YOU WANT THIS)
# =========================================================
class XWinWrapper(gym.Wrapper):
    """Terminate immediately when x reaches threshold."""

    def __init__(self, env, x_win=5000, use_cumulative=True, debug_print=False):
        super().__init__(env)
        self.x_win = int(x_win)
        self.use_cumulative = bool(use_cumulative)
        self.debug_print = bool(debug_print)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        if not (terminated or truncated):
            key = "x_pos" if self.use_cumulative else "x_pos_local"
            x = int(info.get(key, 0))
            if x >= self.x_win:
                terminated = True
                info["win"] = True
                info["level_end"] = True
                if self.debug_print:
                    print(f">>> 🏁 X-WIN {key}={x} (threshold={self.x_win})")

        return obs, reward, terminated, truncated, info

# =========================================================
# 7) Aux observation dict
# =========================================================
class AuxObservationWrapper(gym.Wrapper):
    """Dict obs: image + 2 scalars [step_feat, time_feat]."""

    def __init__(self, env):
        super().__init__(env)
        self._step = 0
        self.observation_space = gym.spaces.Dict({
            "image": env.observation_space,
            "scalars": gym.spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32),
        })

    def reset(self, **kwargs):
        self._step = 0
        obs, info = self.env.reset(**kwargs)
        return self._wrap(obs, info), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step += 1
        return self._wrap(obs, info), reward, terminated, truncated, info

    def _wrap(self, obs, info):
        t = np.clip(float(info.get("time_left", 0)) / 300.0, 0, 1)
        s = np.clip(self._step / 18000.0, 0, 1)
        return {"image": obs, "scalars": np.array([s, t], dtype=np.float32)}

# =========================================================
# 8) Frame stack for dict obs
# =========================================================
class FrameStackWrapper(gym.Wrapper):
    """Stack last k frames for obs['image']: (C,H,W) -> (k*C,H,W)."""

    def __init__(self, env, k=4):
        super().__init__(env)
        assert isinstance(env.observation_space, gym.spaces.Dict)
        self.k = int(k)
        self.frames = deque(maxlen=self.k)

        img_space = env.observation_space["image"]
        c, h, w = img_space.shape
        self.observation_space = gym.spaces.Dict({
            "image": gym.spaces.Box(
                low=img_space.low.min(),
                high=img_space.high.max(),
                shape=(c * self.k, h, w),
                dtype=img_space.dtype,
            ),
            "scalars": env.observation_space["scalars"],
        })

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames.clear()
        for _ in range(self.k):
            self.frames.append(obs["image"])
        obs = dict(obs)
        obs["image"] = np.concatenate(list(self.frames), axis=0)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs["image"])
        obs = dict(obs)
        obs["image"] = np.concatenate(list(self.frames), axis=0)
        return obs, reward, terminated, truncated, info

# =========================================================
# 9) Reward shaping (你的需求版：不限制 new_max、不懲罰 LEFT)
# =========================================================
class RewardOverrideWrapper(gym.Wrapper):
    """
    Reward = progress(new max) + dx + gated(score, coin)
             - time - death + win

    ✔ coin / score 只在「推進新最大距離」時給
    ✔ gate 隨 new_max 線性放大（防刷分）
    ✔ 不懲罰 LEFT（由 progress 自然抑制）
    ✔ 非常適合 PPO + SMW
    """

    def __init__(
        self,
        env,
        *,
        win_reward=300.0,
        death_penalty=8.0,
        time_penalty=0.003,

        # progress
        progress_coef_max=0.06,   # 新最大距離
        progress_coef_dx=0.002,   # 當步 dx

        # gated reward
        score_coef=0.02,
        coin_coef=2.0,
        gate_dx_norm=8.0,         # new_max >= 8 → gate=1

        # shaping
        milestone_step=256,
        milestone_bonus=1.0,

        stagnation_grace=90,
        stagnation_penalty=0.05,

        reward_scale=0.1,
        print_on_end=True,
    ):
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

        # trackers
        self._prev_x = 0
        self._max_x = 0
        self._prev_score = 0
        self._prev_coins = 0

        self._stagnant_steps = 0
        self._next_milestone = 10**9
        self._episode_reward = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        x = int(info.get("x_pos", 0))
        self._prev_x = x
        self._max_x = x
        self._prev_score = int(info.get("score", 0))
        self._prev_coins = int(info.get("coins", 0))

        self._stagnant_steps = 0
        self._episode_reward = 0.0

        if self.milestone_step > 0:
            self._next_milestone = (x // self.milestone_step + 1) * self.milestone_step
        else:
            self._next_milestone = 10**9

        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)

        x = int(info.get("x_pos", self._prev_x))
        score = int(info.get("score", self._prev_score))
        coins = int(info.get("coins", self._prev_coins))

        dx = max(0, x - self._prev_x)

        # ===== progress =====
        new_max = 0
        if x > self._max_x:
            new_max = x - self._max_x
            self._max_x = x

        reward = 0.0
        reward += self.progress_coef_max * new_max
        reward += self.progress_coef_dx * dx

        # ===== gate for coin / score =====
        if new_max > 0:
            gate = min(1.0, new_max / self.gate_dx_norm)
            dscore = score - self._prev_score
            dcoins = coins - self._prev_coins

            reward += gate * self.score_coef * dscore
            reward += gate * self.coin_coef * dcoins

            self._stagnant_steps = 0
        else:
            self._stagnant_steps += 1

        # ===== milestone =====
        if self.milestone_step > 0:
            while self._max_x >= self._next_milestone:
                reward += self.milestone_bonus
                self._next_milestone += self.milestone_step

        # ===== anti-stall =====
        if self._stagnant_steps > self.stagnation_grace:
            reward -= self.stagnation_penalty

        # ===== time / death / win =====
        reward -= self.time_penalty

        if info.get("death", False):
            reward -= self.death_penalty

        if terminated and info.get("win", False):
            reward += self.win_reward

        # ===== update =====
        self._prev_x = x
        self._prev_score = score
        self._prev_coins = coins

        reward *= self.reward_scale
        self._episode_reward += reward

        if (terminated or truncated) and self.print_on_end:
            tag = "🏆 WIN" if info.get("win", False) else ("💀 DEATH" if info.get("death", False) else "⛳ END")
            print(
                f">>> {tag} x={x} max_x={self._max_x} "
                f"score={score} coins={coins} epR={self._episode_reward:.1f}"
            )

        return obs, reward, terminated, truncated, info


# =========================================================
# 10) Action combos
# =========================================================
def make_combos_for_env(env):
    """Compact action set: run right, jump, small left fixes."""
    btns = set(env.unwrapped.buttons)
    accel = "Y" if "Y" in btns else ("X" if "X" in btns else None)

    combos = [[]]

    if accel:
        combos += [["RIGHT", accel], ["RIGHT", accel, "A"], ["RIGHT", "A"], ["RIGHT"]]
    else:
        combos += [["RIGHT", "A"], ["RIGHT"]]

    # keep LEFT (no penalty)
    if accel:
        combos += [["LEFT", accel], ["LEFT"]]
    else:
        combos += [["LEFT"]]

    combos += [["A"], ["B"]]
    combos = [[b for b in c if b is not None] for c in combos]
    return combos

# =========================================================
# 11) make env
# =========================================================
def make_base_env(
    game,
    state,
    *,
    action_repeat=4,
    frame_stack=4,
    WIN_X=5000,
    win_use_cumulative=True,
    debug_win=False,
):
    env = retro.make(game=game, state=state, render_mode="rgb_array")
    combos = make_combos_for_env(env)

    env = PreprocessObsWrapper(env)
    env = DiscreteActionWrapper(env, combos)
    env = ActionRepeatWrapper(env, repeat=action_repeat)

    env = ExtraInfoWrapper(env, debug_print=False)
    env = LifeTerminationWrapper(env)

    # ✅ 超過 WIN_X 立刻勝利（你要的）
    env = XWinWrapper(env, x_win=WIN_X, use_cumulative=win_use_cumulative, debug_print=debug_win)

    env = RewardOverrideWrapper(env, print_on_end=True)

    env = AuxObservationWrapper(env)
    env = FrameStackWrapper(env, k=frame_stack)
    return env
