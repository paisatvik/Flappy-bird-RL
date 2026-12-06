"""Gymnasium wrapper for FlappyBird-v0 with state-to-text serialization."""

from typing import Any, Optional, Tuple
import flappy_bird_gymnasium  # registers FlappyBird-v0 with gymnasium
import gymnasium as gym

# Normalized x-threshold where pipe[0]'s right edge passes behind the bird:
# player_x = int(288 * 0.2) = 57, pipe_width = 52 -> (57 - 52) / 288 ≈ 0.01736
PIPE_PASS_X_THRESHOLD = (57.0 - 52.0) / 288.0


def get_next_two_pipes(
    obs: Any,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Return ((x1, top1, bot1), (x2, top2, bot2)) for the next two upcoming pipes."""
    if float(obs[0]) >= PIPE_PASS_X_THRESHOLD:
        p1 = (float(obs[0]), float(obs[1]), float(obs[2]))
        p2 = (float(obs[3]), float(obs[4]), float(obs[5]))
    else:
        p1 = (float(obs[3]), float(obs[4]), float(obs[5]))
        p2 = (float(obs[6]), float(obs[7]), float(obs[8]))
    return p1, p2


def get_next_pipe(obs: Any) -> Tuple[float, float, float]:
    """Return (pipe_x, top_y, bottom_y) for the actual upcoming pipe in front of the bird."""
    p1, _ = get_next_two_pipes(obs)
    return p1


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
        (next_pipe_x, top1, bot1), (_, top2, bot2) = get_next_two_pipes(obs)
        player_y = float(obs[9])
        player_vel = float(obs[10])

        gap1_center = (top1 + bot1) / 2.0
        dy = player_y - gap1_center

        # If the second pipe hasn't spawned on screen yet, obs uses placeholder (1.0, 0.0, 1.0)
        if top2 == 0.0 and bot2 == 1.0:
            dy2 = dy
        else:
            gap2_center = (top2 + bot2) / 2.0
            dy2 = player_y - gap2_center

        return (
            f'State: {{"y": {player_y:.3f}, "vel": {player_vel:.3f}, '
            f'"dx": {next_pipe_x:.3f}, "dy": {dy:.3f}, "dy2": {dy2:.3f}}} | Q: Flap now?'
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
