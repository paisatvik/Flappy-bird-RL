"""Rule-based heuristic experts (Simple, PD, Look-Ahead) and BC dataset generator."""

import argparse
import json
import os
from typing import Any

import yaml

from src.env import FlappyDecisionEnv, get_next_two_pipes

# Exact physics & geometry constants from flappy_bird_gymnasium
SCREEN_HEIGHT = 512.0
GROUND_Y = 404.0
PLAYER_HEIGHT = 24.0
PLAYER_ACC_Y = 1.0
PLAYER_FLAP_ACC = -9.0
PLAYER_MAX_VEL_Y = 10.0


def _compute_target_y(raw_obs: Any, margin: float = 0.0) -> tuple[float, float, float]:
    """Compute Pipe-2-aware target_y inside Pipe 1's gap; returns (target_y, top1, bot1).

    When Pipe 2 is significantly lower than Pipe 1 (large drop), shifts target_y
    toward the lower part of Pipe 1's gap so gravity gets a head start and the bird
    avoids hitting Pipe 2's top edge.
    """
    (_, top1, bot1), (_, top2, bot2) = get_next_two_pipes(raw_obs)
    gap1_center = (top1 + bot1) / 2.0
    target_y = gap1_center

    if not (top2 == 0.0 and bot2 == 1.0):
        gap2_center = (top2 + bot2) / 2.0
        gap_drop = gap2_center - gap1_center
        if gap_drop > 0.05:
            # Pipe 2 is significantly lower: bias gently toward lower half of Pipe 1
            # while keeping generous bottom clearance (bird height ≈ 0.047 + 3-frame fall)
            max_safe_y = bot1 - 0.095
            target_y = min(gap1_center + 0.25 * gap_drop, max_safe_y)

    return target_y + margin, top1, bot1


def heuristic_policy(raw_obs: Any, margin: float = 0.0, **_: Any) -> int:
    """Simple policy: flap (1) if bird is below Pipe-2-aware target and falling, else 0."""
    target_y, _, _ = _compute_target_y(raw_obs, margin=margin)
    player_y = float(raw_obs[9])
    player_vel = float(raw_obs[10])

    if player_y > target_y and player_vel >= 0.0:
        return 1
    return 0


def pd_policy(
    raw_obs: Any,
    margin: float = 0.02,
    kd: float = 0.015,
    vel_threshold: float = 0.0,
    **_: Any,
) -> int:
    """Velocity-aware (PD) policy that uses vertical velocity to prevent double-flapping.

    Note: In Pygame coordinates, y increases downward and positive vel means falling.
    Flaps only when the bird is below the PD-adjusted target and player_vel >= vel_threshold
    (bird is falling or has slowed its upward climb), while avoiding top-pipe overshoot.
    """
    target_y, next_pipe_top_y, _ = _compute_target_y(raw_obs, margin=margin)
    player_y = float(raw_obs[9])
    player_vel = float(raw_obs[10])

    pd_signal = (player_y - target_y) + kd * player_vel

    if pd_signal > 0.0 and player_vel >= vel_threshold and player_y > next_pipe_top_y + 0.08:
        return 1
    return 0


def _simulate_noop_arc(y_px: float, vel_px: float, horizon: int) -> tuple[float, float]:
    """Simulate doing nothing for `horizon` frames; return (final_y, max_y_reached)."""
    y = y_px
    vel = vel_px
    max_y = y
    for _ in range(horizon):
        if vel < PLAYER_MAX_VEL_Y:
            vel = min(vel + PLAYER_ACC_Y, PLAYER_MAX_VEL_Y)
        y += vel
        if y > max_y:
            max_y = y
    return y, max_y


def _simulate_flap_peak(y_px: float) -> float:
    """Simulate a single flap then coasting to apex; return min_y (highest point)."""
    vel = PLAYER_FLAP_ACC
    y = y_px + vel
    min_y = min(y_px, y)

    # Coast upward under gravity until velocity turns downward
    while vel < 0.0:
        vel = min(vel + PLAYER_ACC_Y, PLAYER_MAX_VEL_Y)
        y += vel
        if y < min_y:
            min_y = y

    return min_y


def lookahead_policy(
    raw_obs: Any,
    margin: float = 0.0,
    horizon: int = 12,
    safety_pad: float = 8.0,
    frame_skip: int = 3,
    **_: Any,
) -> int:
    """Look-ahead parabolic trajectory policy.

    Simulates the bird's arc under gravity over the next `horizon` frames:
    - Avoids flapping if the flap apex would hit the top pipe or ceiling.
    - Flaps if coasting would collide with the bottom pipe or ground.
    - Otherwise flaps if the coasting trajectory drops below the gap target.
    """
    target_y, next_pipe_top_y, next_pipe_bottom_y = _compute_target_y(raw_obs, margin=margin)
    top_y_px = next_pipe_top_y * SCREEN_HEIGHT
    bottom_y_px = next_pipe_bottom_y * SCREEN_HEIGHT
    player_y_px = float(raw_obs[9]) * SCREEN_HEIGHT
    player_vel_px = float(raw_obs[10]) * PLAYER_MAX_VEL_Y
    target_y_px = target_y * SCREEN_HEIGHT

    final_noop_y, max_noop_y = _simulate_noop_arc(player_y_px, player_vel_px, horizon=horizon)
    flap_peak_y = _simulate_flap_peak(player_y_px)

    flap_hits_top = flap_peak_y <= max(0.0, top_y_px) + safety_pad
    noop_hits_bottom = (max_noop_y + PLAYER_HEIGHT) >= (bottom_y_px - safety_pad)
    noop_hits_ground = (max_noop_y + PLAYER_HEIGHT) >= (GROUND_Y - safety_pad)

    if flap_hits_top:
        return 0
    if noop_hits_bottom or noop_hits_ground:
        return 1
    if (final_noop_y + PLAYER_HEIGHT / 2.0) > target_y_px:
        return 1
    return 0


POLICIES = {
    "simple": heuristic_policy,
    "pd": pd_policy,
    "lookahead": lookahead_policy,
}


def collect_bc_dataset(
    episodes: int,
    out_path: str,
    policy: str = "simple",
    frame_skip: int = 3,
    margin: float = 0.0,
    kd: float = 0.08,
    vel_threshold: float = 0.0,
    horizon: int = 12,
    safety_pad: float = 8.0,
    seed: int = 42,
) -> None:
    """Run selected heuristic expert for N episodes and write (prompt, action) JSONL."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy '{policy}'. Choose from: {list(POLICIES)}")

    policy_fn = POLICIES[policy]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    env = FlappyDecisionEnv(frame_skip=frame_skip)

    total_samples = 0
    flap_count = 0
    total_reward = 0.0
    total_pipes = 0

    with open(out_path, "w", encoding="utf-8") as f:
        for ep in range(episodes):
            prompt, info = env.reset(seed=seed + ep)
            done = False
            ep_reward = 0.0
            ep_pipes = 0
            while not done:
                action = policy_fn(
                    info["raw_obs"],
                    margin=margin,
                    kd=kd,
                    vel_threshold=vel_threshold,
                    horizon=horizon,
                    safety_pad=safety_pad,
                    frame_skip=frame_skip,
                )
                record = {"prompt": prompt, "action": action}
                f.write(json.dumps(record) + "\n")
                total_samples += 1
                flap_count += action

                prompt, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                ep_pipes = max(ep_pipes, int(info.get("score", 0)))
                done = terminated or truncated

            total_reward += ep_reward
            total_pipes += ep_pipes

    env.close()
    noop_count = total_samples - flap_count
    avg_reward = total_reward / max(episodes, 1)
    avg_pipes = total_pipes / max(episodes, 1)
    print(
        f"[{policy}] Collected {total_samples} samples across {episodes} episodes "
        f"(avg_reward={avg_reward:.2f}, avg_pipes={avg_pipes:.2f}, "
        f"noop={noop_count}, flap={flap_count}) -> {out_path}"
    )


def main() -> None:
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    parser = argparse.ArgumentParser(description="Collect BC dataset with heuristic expert.")
    parser.add_argument("--episodes", type=int, default=cfg.get("bc_episodes", 100))
    parser.add_argument("--out", type=str, default=cfg.get("bc_dataset_path", "data/bc_dataset.jsonl"))
    parser.add_argument(
        "--policy",
        type=str,
        default=cfg.get("expert_policy", "simple"),
        choices=list(POLICIES.keys()),
        help="Heuristic policy to use: simple, pd (velocity-aware), or lookahead (trajectory).",
    )
    parser.add_argument("--frame-skip", type=int, default=cfg.get("frame_skip", 3))
    parser.add_argument("--margin", type=float, default=cfg.get("expert_margin", 0.0))
    parser.add_argument("--kd", type=float, default=cfg.get("expert_kd", 0.08), help="PD velocity gain")
    parser.add_argument(
        "--vel-threshold",
        type=float,
        default=cfg.get("expert_vel_threshold", 0.0),
        help="PD minimum downward velocity (normalized) to allow flapping",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=cfg.get("expert_horizon", 12),
        help="Look-ahead simulation horizon in frames",
    )
    parser.add_argument(
        "--safety-pad",
        type=float,
        default=cfg.get("expert_safety_pad", 8.0),
        help="Look-ahead collision safety padding in pixels",
    )
    parser.add_argument("--seed", type=int, default=cfg.get("seed", 42))
    args = parser.parse_args()

    collect_bc_dataset(
        episodes=args.episodes,
        out_path=args.out,
        policy=args.policy,
        frame_skip=args.frame_skip,
        margin=args.margin,
        kd=args.kd,
        vel_threshold=args.vel_threshold,
        horizon=args.horizon,
        safety_pad=args.safety_pad,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
