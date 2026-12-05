"""Rule-based heuristic expert and Behavioral Cloning dataset generator."""

import argparse
import json
import os
from typing import Any

import yaml

from src.env import FlappyDecisionEnv


def heuristic_policy(raw_obs: Any, margin: float = 0.0) -> int:
    """Return 1 (flap) if bird is below gap center and falling, else 0 (noop)."""
    next_pipe_top_y = float(raw_obs[4])
    next_pipe_bottom_y = float(raw_obs[5])
    player_y = float(raw_obs[9])
    player_vel = float(raw_obs[10])

    gap_center = (next_pipe_top_y + next_pipe_bottom_y) / 2.0
    if player_y > gap_center + margin and player_vel >= 0.0:
        return 1
    return 0


def collect_bc_dataset(
    episodes: int,
    out_path: str,
    frame_skip: int = 3,
    margin: float = 0.0,
    seed: int = 42,
) -> None:
    """Run heuristic expert for N episodes and write (prompt, action) JSONL."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    env = FlappyDecisionEnv(frame_skip=frame_skip)

    total_samples = 0
    flap_count = 0
    total_reward = 0.0

    with open(out_path, "w", encoding="utf-8") as f:
        for ep in range(episodes):
            prompt, info = env.reset(seed=seed + ep)
            done = False
            ep_reward = 0.0
            while not done:
                action = heuristic_policy(info["raw_obs"], margin=margin)
                record = {"prompt": prompt, "action": action}
                f.write(json.dumps(record) + "\n")
                total_samples += 1
                flap_count += action

                prompt, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                done = terminated or truncated

            total_reward += ep_reward

    env.close()
    noop_count = total_samples - flap_count
    avg_reward = total_reward / max(episodes, 1)
    print(
        f"Collected {total_samples} samples across {episodes} episodes "
        f"(avg_reward={avg_reward:.2f}, noop={noop_count}, flap={flap_count}) -> {out_path}"
    )


def main() -> None:
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    parser = argparse.ArgumentParser(description="Collect BC dataset with heuristic expert.")
    parser.add_argument("--episodes", type=int, default=cfg.get("bc_episodes", 100))
    parser.add_argument("--out", type=str, default=cfg.get("bc_dataset_path", "data/bc_dataset.jsonl"))
    parser.add_argument("--frame-skip", type=int, default=cfg.get("frame_skip", 3))
    parser.add_argument("--margin", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=cfg.get("seed", 42))
    args = parser.parse_args()

    collect_bc_dataset(
        episodes=args.episodes,
        out_path=args.out,
        frame_skip=args.frame_skip,
        margin=args.margin,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
