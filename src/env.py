"""Gymnasium wrapper for FlappyBird-v0 with state-to-text serialization."""

from typing import Any, Optional, Tuple
import flappy_bird_gymnasium  # registers FlappyBird-v0 with gymnasium
import gymnasium as gym

# Normalized x-threshold where pipe[0]'s right edge passes behind the bird:
# player_x = int(288 * 0.2) = 57, pipe_width = 52 -> (57 - 52) / 288 ≈ 0.01736
PIPE_PASS_X_THRESHOLD = (57.0 - 52.0) / 288.0


def get_next_pipe(obs: Any) -> Tuple[float, float, float]:
    """Return (pipe_x, top_y, bottom_y) for the actual upcoming pipe in front of the bird."""
    if float(obs[0]) >= PIPE_PASS_X_THRESHOLD:
        return float(obs[0]), float(obs[1]), float(obs[2])
    return float(obs[3]), float(obs[4]), float(obs[5])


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
        next_pipe_x, next_pipe_top_y, next_pipe_bottom_y = get_next_pipe(obs)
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

        for i in range(self.frame_skip):
            # Apply flap only on the first frame, then coast for remaining skipped frames
            frame_action = int(action) if i == 0 else 0
            obs, reward, terminated, truncated, step_info = self.env.step(frame_action)
            total_reward += float(reward)
            info = dict(step_info)
            if terminated or truncated:
                break

        info["raw_obs"] = obs
        prompt = self.serialize_obs(obs)
        return prompt, total_reward, terminated, truncated, info
