"""Custom reward-shaping wrappers for LunarLander-v3.

Follows the Google Doc guide ("Training an AI to land a rocket with reward
shaping" by Hari @harixganesh) and extends it with a 3-stage curriculum:

- TimePenaltyWrapper: tiny per-step time penalty to discourage dawdling.
- HoverHackWrapper: demonstrates reward hacking by rewarding hovering.
- FixedPotentialWrapper: potential-based reward shaping using frame-to-frame
  differences in Phi(s) minus a small per-step time penalty.
- CurriculumLandingWrapper:
    - Stage 1 (proximity): strong potential focus on pad (0, 0) proximity.
    - Stage 2 (upright): adds upright attitude, low omega, soft leg contact.
    - Stage 3 (mistakes): penalizes hard landings, low-altitude tilt, off-pad
      drift, and unnecessary fuel use for fine-tuning.

Observation layout for LunarLander-v3:
    [0] x          horizontal position (0 = pad center)
    [1] y          vertical height above pad (0 = ground level)
    [2] vx         horizontal velocity
    [3] vy         vertical velocity
    [4] angle      hull angle in radians (0 = upright)
    [5] omega      angular velocity
    [6] left_leg   1.0 if left leg contacts ground else 0.0
    [7] right_leg  1.0 if right leg contacts ground else 0.0

Action space for LunarLander-v3 (Discrete 4):
    0: do nothing
    1: fire left orientation engine
    2: fire main engine
    3: fire right orientation engine
"""

from __future__ import annotations

import math
from typing import Any, Optional

import gymnasium as gym
import numpy as np

SUPPORTED_WRAPPERS = (
    "none",
    "time_penalty",
    "hover_hack",
    "fixed_potential",
    "stage1_proximity",
    "stage2_upright",
    "stage3_mistakes",
)


def _base_potential(obs: np.ndarray) -> float:
    """Google Doc potential function Phi(s).

    Phi(s) = -100*sqrt(x^2 + y^2) - 100*sqrt(vx^2 + vy^2)
             - 100*|angle| + 10*(left_leg + right_leg)
    """
    x, y, vx, vy, angle, _omega, left_leg, right_leg = (float(v) for v in obs)
    dist = math.hypot(x, y)
    speed = math.hypot(vx, vy)
    return (
        -100.0 * dist
        - 100.0 * speed
        - 100.0 * abs(angle)
        + 10.0 * (left_leg + right_leg)
    )


class TimePenaltyWrapper(gym.Wrapper):
    """Subtracts a small fee every step to discourage taking too long."""

    def __init__(self, env: gym.Env, per_step_penalty: float = 0.05) -> None:
        super().__init__(env)
        self.per_step_penalty = float(per_step_penalty)

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)
        raw_reward = float(info.get("raw_reward", reward))
        info["raw_reward"] = raw_reward
        shaped_reward = float(reward) - self.per_step_penalty
        info["shaped_reward"] = shaped_reward
        return obs, shaped_reward, terminated, truncated, info


class HoverHackWrapper(gym.Wrapper):
    """Intentionally broken reward wrapper that incentivizes hovering.

    Pays ``+bonus`` every frame the lander stays upright, slow, and above
    ``min_height``, so PPO learns to hover for 1000 frames instead of landing.
    """

    def __init__(
        self,
        env: gym.Env,
        upright_thresh: float = 0.25,
        speed_thresh: float = 0.35,
        min_height: float = 0.25,
        bonus: float = 1.0,
    ) -> None:
        super().__init__(env)
        self.upright_thresh = float(upright_thresh)
        self.speed_thresh = float(speed_thresh)
        self.min_height = float(min_height)
        self.bonus = float(bonus)

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)
        raw_reward = float(info.get("raw_reward", reward))
        info["raw_reward"] = raw_reward

        _x, y, vx, vy, angle, _omega, _left_leg, _right_leg = (float(v) for v in obs)
        speed = math.hypot(vx, vy)
        is_hovering = (
            abs(angle) < self.upright_thresh
            and speed < self.speed_thresh
            and y > self.min_height
        )
        shaped_bonus = self.bonus if is_hovering else 0.0
        shaped_reward = float(reward) + shaped_bonus
        info["shaped_reward"] = shaped_reward
        info["hover_bonus"] = shaped_bonus
        return obs, shaped_reward, terminated, truncated, info


class FixedPotentialWrapper(gym.Wrapper):
    """Potential-based reward shaping fixing the hover reward hack.

    Pays ``0.5 * (Phi(s') - Phi(s))`` (change between frames, NOT sitting in
    a nice spot) minus ``time_penalty`` per step.
    """

    def __init__(
        self,
        env: gym.Env,
        time_penalty: float = 0.05,
        shaping_scale: float = 0.5,
    ) -> None:
        super().__init__(env)
        self.time_penalty = float(time_penalty)
        self.shaping_scale = float(shaping_scale)
        self._prev_phi: Optional[float] = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_phi = _base_potential(obs)
        return obs, info

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)
        raw_reward = float(info.get("raw_reward", reward))
        info["raw_reward"] = raw_reward

        curr_phi = _base_potential(obs)
        if self._prev_phi is None:
            delta_phi = 0.0
        else:
            delta_phi = curr_phi - self._prev_phi
        self._prev_phi = curr_phi

        shaping = self.shaping_scale * delta_phi - self.time_penalty
        shaped_reward = float(reward) + shaping
        info["shaped_reward"] = shaped_reward
        info["potential"] = curr_phi
        info["potential_delta"] = delta_phi
        return obs, shaped_reward, terminated, truncated, info


class CurriculumLandingWrapper(gym.Wrapper):
    """Three-stage curriculum wrapper for progressive landing mastery.

    - Stage 1 (proximity): heavy potential bonus for moving close to (0, 0).
    - Stage 2 (upright): adds upright attitude, low angular velocity, and
      soft leg-contact touchdown shaping.
    - Stage 3 (mistakes): penalizes hard landings, excessive tilt near ground,
      drifting off the pad, and fuel waste for final fine-tuning.
    """

    def __init__(
        self,
        env: gym.Env,
        stage: int = 1,
        time_penalty: float = 0.05,
        shaping_scale: float = 0.5,
    ) -> None:
        super().__init__(env)
        if stage not in (1, 2, 3):
            raise ValueError(f"Curriculum stage must be 1, 2, or 3; got {stage!r}")
        self.stage = int(stage)
        self.time_penalty = float(time_penalty)
        self.shaping_scale = float(shaping_scale)
        self._prev_phi: Optional[float] = None

    def _potential(self, obs: np.ndarray) -> float:
        x, y, vx, vy, angle, omega, left_leg, right_leg = (float(v) for v in obs)
        dist = math.hypot(x, y)
        speed = math.hypot(vx, vy)
        if self.stage == 1:
            return (
                -150.0 * dist
                - 60.0 * abs(x)
                - 50.0 * speed
                - 40.0 * abs(angle)
                + 10.0 * (left_leg + right_leg)
            )
        if self.stage == 2:
            return (
                -120.0 * dist
                - 90.0 * speed
                - 140.0 * abs(angle)
                - 35.0 * abs(omega)
                + 20.0 * (left_leg + right_leg)
            )
        # Stage 3 keeps the balanced potential baseline and adds explicit
        # mistake penalties in step().
        return _base_potential(obs) - 25.0 * abs(omega)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_phi = self._potential(obs)
        return obs, info

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)
        raw_reward = float(info.get("raw_reward", reward))
        info["raw_reward"] = raw_reward

        x, y, vx, vy, angle, omega, left_leg, right_leg = (float(v) for v in obs)
        curr_phi = self._potential(obs)
        delta_phi = 0.0 if self._prev_phi is None else curr_phi - self._prev_phi
        self._prev_phi = curr_phi

        shaping = self.shaping_scale * delta_phi - self.time_penalty
        extra = 0.0

        if self.stage == 2:
            # Reward gentle upright contact with the landing pad.
            speed = math.hypot(vx, vy)
            if (left_leg > 0.5 or right_leg > 0.5) and abs(angle) < 0.2 and speed < 0.35:
                extra += 0.4
            if y < 0.4 and abs(omega) < 0.2:
                extra += 0.05

        elif self.stage == 3:
            # Penalize hard landings on touchdown.
            speed = math.hypot(vx, vy)
            if (left_leg > 0.5 or right_leg > 0.5) and (abs(vy) > 0.35 or speed > 0.45):
                extra -= 2.0 * (max(abs(vy) - 0.35, 0.0) + max(speed - 0.45, 0.0))

            # Penalize excessive tilt near the ground.
            if y < 0.5 and abs(angle) > 0.25:
                extra -= 0.4 * (abs(angle) - 0.25)

            # Penalize drifting far off pad center.
            if abs(x) > 0.35:
                extra -= 0.2 * (abs(x) - 0.35)

            # Small fuel-waste penalty to favor crisp, efficient descents.
            if int(action) == 2:
                extra -= 0.04
            elif int(action) in (1, 3):
                extra -= 0.015

            # Extra terminal penalty for hard crashes.
            if terminated and raw_reward <= -90.0:
                extra -= 25.0

        shaped_reward = float(reward) + shaping + extra
        info["shaped_reward"] = shaped_reward
        info["curriculum_stage"] = self.stage
        info["potential"] = curr_phi
        info["potential_delta"] = delta_phi
        return obs, shaped_reward, terminated, truncated, info


def make_env(
    wrapper_name: str = "none",
    seed: int = 0,
    render_mode: Optional[str] = None,
) -> gym.Env:
    """Create a LunarLander-v3 environment with the requested reward wrapper.

    Supported ``wrapper_name`` values:
        "none", "time_penalty", "hover_hack", "fixed_potential",
        "stage1_proximity", "stage2_upright", "stage3_mistakes".
    """
    env: gym.Env = gym.make("LunarLander-v3", render_mode=render_mode)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)

    name = wrapper_name.strip().lower()
    if name in ("none", "baseline"):
        return env
    if name == "time_penalty":
        return TimePenaltyWrapper(env)
    if name == "hover_hack":
        return HoverHackWrapper(env)
    if name == "fixed_potential":
        return FixedPotentialWrapper(env)
    if name == "stage1_proximity":
        return CurriculumLandingWrapper(env, stage=1)
    if name == "stage2_upright":
        return CurriculumLandingWrapper(env, stage=2)
    if name == "stage3_mistakes":
        return CurriculumLandingWrapper(env, stage=3)

    raise ValueError(
        f"Unknown wrapper_name {wrapper_name!r}. "
        f"Supported: {', '.join(SUPPORTED_WRAPPERS)}"
    )
