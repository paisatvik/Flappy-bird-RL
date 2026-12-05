"""Gymnasium wrapper for FlappyBird-v0 with state-to-text serialization."""

from typing import Any, Optional, Tuple
import flappy_bird_gymnasium  # registers FlappyBird-v0 with gymnasium
import gymnasium as gym


class FlappyDecisionEnv(gym.Wrapper):
    """Wraps FlappyBird-v0 to emit compact text prompts and apply frame skipping."""

    def __init__(self, frame_skip: int = 3, render_mode: Optional[str] = None):
        _ = flappy_bird_gymnasium  # keep import for env registration
        base_env = gym.make("FlappyBird-v0", use_lidar=False, render_mode=render_mode)
        super().__init__(base_env)
        if frame_skip < 1:
            raise ValueError(f"frame_skip must be >= 1, got {frame_skip}")
        self.frame_skip = frame_skip

    @staticmethod
    def serialize_obs(obs: Any) -> str:
        """Convert raw 12-dim FlappyBird observation vector into a compact text prompt."""
        next_pipe_x = float(obs[3])
        next_pipe_top_y = float(obs[4])
        next_pipe_bottom_y = float(obs[5])
        player_y = float(obs[9])
        player_vel = float(obs[10])

        gap_center = (next_pipe_top_y + next_pipe_bottom_y) / 2.0
        dy_to_gap_center = player_y - gap_center

        return (
            f'State: {{"y": {player_y:.3f}, "vel": {player_vel:.3f}, '
            f'"dx": {next_pipe_x:.3f}, "dy": {dy_to_gap_center:.3f}}} | Q: Flap now?'
        )

    def reset(self, **kwargs: Any) -> Tuple[str, dict]:
        obs, info = self.env.reset(**kwargs)
        info = dict(info)
        info["raw_obs"] = obs
        return self.serialize_obs(obs), info

    def step(self, action: int) -> Tuple[str, float, bool, bool, dict]:
        total_reward = 0.0
        terminated = False
        truncated = False
        info: dict = {}
        obs = None

        for _ in range(self.frame_skip):
            obs, reward, terminated, truncated, step_info = self.env.step(int(action))
            total_reward += float(reward)
            info = dict(step_info)
            if terminated or truncated:
                break

        info["raw_obs"] = obs
        prompt = self.serialize_obs(obs)
        return prompt, total_reward, terminated, truncated, info
