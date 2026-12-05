"""Evaluation script for trained DecisionActorCritic checkpoints."""

import argparse

import numpy as np
import torch
import yaml

from src.env import FlappyDecisionEnv
from src.model import DecisionActorCritic



def evaluate_checkpoint(
    checkpoint_path: str,
    episodes: int = 5,
    frame_skip: int = 3,
    render: bool = False,
    seed: int = 100,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DecisionActorCritic.load_checkpoint(checkpoint_path, device=device)
    model.eval()

    render_mode = "human" if render else None
    env = FlappyDecisionEnv(frame_skip=frame_skip, render_mode=render_mode)

    rewards = []
    scores = []
    steps_list = []

    for ep in range(episodes):
        prompt, info = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        steps = 0
        max_score = 0

        while not done:
            action, _, _ = model.act(prompt, device, deterministic=True)
            prompt, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            steps += 1
            max_score = max(max_score, int(info.get("score", 0)))
            done = terminated or truncated

        rewards.append(ep_reward)
        scores.append(max_score)
        steps_list.append(steps)
        print(
            f"Episode {ep + 1}/{episodes} | reward={ep_reward:.2f} | "
            f"pipes={max_score} | steps={steps}"
        )

    env.close()
    print(
        f"Summary ({episodes} episodes): mean_reward={np.mean(rewards):.2f}, "
        f"max_reward={np.max(rewards):.2f}, mean_pipes={np.mean(scores):.2f}, "
        f"max_pipes={np.max(scores)}, mean_steps={np.mean(steps_list):.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained FlappyDecisionEnv checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        episodes=args.episodes,
        frame_skip=cfg.get("frame_skip", 3),
        render=args.render,
        seed=cfg.get("seed", 42) + 1000,
    )


if __name__ == "__main__":
    main()
