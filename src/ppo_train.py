"""Memory-safe PPO training loop with GAE and gradient accumulation."""

import argparse
import os
import random
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.env import FlappyDecisionEnv
from src.logger import RunLogger, add_logging_args, create_logger
from src.model import DecisionActorCritic, get_amp_dtype


def compute_gae(
    rewards: List[float],
    dones: List[bool],
    values: List[float],
    next_value: float,
    gamma: float,
    gae_lambda: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (GAE) and returns on CPU."""
    n = len(rewards)
    advantages = torch.zeros(n, dtype=torch.float32)
    last_gae = 0.0

    for t in reversed(range(n)):
        next_non_terminal = 0.0 if dones[t] else 1.0
        next_val = next_value if t == n - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae

    values_t = torch.tensor(values, dtype=torch.float32)
    returns = advantages + values_t
    if advantages.numel() > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    return advantages, returns


def train_ppo(cfg: dict, total_updates: int, logger: RunLogger | None = None) -> None:
    seed = cfg.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = get_amp_dtype(device)
    use_amp = device.type == "cuda"
    use_scaler = use_amp and amp_dtype == torch.float16

    bc_ckpt = cfg.get("bc_checkpoint_dir", "checkpoints/bc_best")
    if os.path.exists(os.path.join(bc_ckpt, "meta.json")):
        print(f"Loading BC warm-start checkpoint from {bc_ckpt}")
        model = DecisionActorCritic.load_checkpoint(bc_ckpt, device=device)
    else:
        print("No BC checkpoint found; initializing fresh DecisionActorCritic")
        model = DecisionActorCritic(
            model_name=cfg["model_name"],
            lora_r=cfg["lora_r"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=cfg.get("lora_dropout", 0.05),
            max_length=cfg["max_length"],
        ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    critic_params = list(model.critic_head.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.get("ppo_lr", 2e-5))
    critic_optimizer = torch.optim.AdamW(
        critic_params, lr=cfg.get("critic_warmup_lr", 1e-3)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    env = FlappyDecisionEnv(frame_skip=cfg.get("frame_skip", 3))
    prompt, _ = env.reset(seed=seed)
    ep_reward = 0.0

    rollout_steps = cfg.get("rollout_steps", 1024)
    ppo_epochs = cfg.get("ppo_epochs", 4)
    mini_batch_size = cfg.get("mini_batch_size", 16)
    grad_accum_steps = cfg.get("grad_accum_steps", 2)
    clip_eps = cfg.get("clip_eps", 0.1)
    gamma = cfg.get("gamma", 0.99)
    gae_lambda = cfg.get("gae_lambda", 0.95)
    ent_coef = cfg.get("ent_coef", 0.001)
    vf_coef = cfg.get("vf_coef", 0.25)
    critic_warmup_updates = cfg.get("critic_warmup_updates", 8)

    latest_dir = cfg.get("ppo_checkpoint_dir", "checkpoints/ppo_latest")
    best_dir = cfg.get("ppo_best_checkpoint_dir", "checkpoints/ppo_best")
    best_mean_reward = float("-inf")

    for update in range(1, total_updates + 1):
        prompts: List[str] = []
        actions: List[int] = []
        old_log_probs: List[float] = []
        rewards: List[float] = []
        dones: List[bool] = []
        values: List[float] = []
        completed_rewards: List[float] = []

        for _ in range(rollout_steps):
            action, log_prob, value = model.act(prompt, device)
            next_prompt, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            prompts.append(prompt)
            actions.append(action)
            old_log_probs.append(log_prob)
            rewards.append(reward)
            dones.append(done)
            values.append(value)

            ep_reward += reward
            if done:
                completed_rewards.append(ep_reward)
                ep_reward = 0.0
                prompt, _ = env.reset()
            else:
                prompt = next_prompt

        if dones[-1]:
            next_value = 0.0
        else:
            _, _, next_value = model.act(prompt, device)

        mean_ep_reward = float(np.mean(completed_rewards)) if completed_rewards else ep_reward
        if completed_rewards and mean_ep_reward >= best_mean_reward:
            best_mean_reward = mean_ep_reward
            model.save_checkpoint(best_dir)

        advantages, returns = compute_gae(
            rewards, dones, values, next_value, gamma=gamma, gae_lambda=gae_lambda
        )
        actions_t = torch.tensor(actions, dtype=torch.long)
        old_log_probs_t = torch.tensor(old_log_probs, dtype=torch.float32)

        is_warmup = update <= critic_warmup_updates
        active_optimizer = critic_optimizer if is_warmup else optimizer
        active_params = critic_params if is_warmup else trainable_params

        model.train()
        policy_losses: List[float] = []
        value_losses: List[float] = []
        entropies: List[float] = []

        for _ in range(ppo_epochs):
            indices = torch.randperm(rollout_steps).tolist()
            active_optimizer.zero_grad(set_to_none=True)
            accum_count = 0

            for start in range(0, rollout_steps, mini_batch_size):
                mb_idx = indices[start : start + mini_batch_size]
                mb_prompts = [prompts[i] for i in mb_idx]
                mb_actions = actions_t[mb_idx].to(device)
                mb_old_log_probs = old_log_probs_t[mb_idx].to(device)
                mb_advantages = advantages[mb_idx].to(device)
                mb_returns = returns[mb_idx].to(device)

                inputs = model.tokenize(mb_prompts, device)
                if is_warmup:
                    # Freeze encoder & actor_head; train only critic_head to avoid Critic Shock
                    with torch.no_grad(), torch.amp.autocast(
                        device_type=device.type, dtype=amp_dtype, enabled=use_amp
                    ):
                        enc_out = model.encoder(
                            input_ids=inputs["input_ids"],
                            attention_mask=inputs["attention_mask"],
                        )
                        pooled = model._pool(
                            enc_out.last_hidden_state, inputs["attention_mask"]
                        )
                        logits_fp32 = model.actor_head(pooled).float()
                        entropy = torch.distributions.Categorical(logits=logits_fp32).entropy().mean()

                    pred_values_fp32 = model.critic_head(pooled.float()).squeeze(-1)
                    value_loss = F.mse_loss(pred_values_fp32, mb_returns)
                    policy_loss = torch.tensor(0.0, device=device)
                    loss = value_loss / grad_accum_steps
                else:
                    with torch.amp.autocast(
                        device_type=device.type, dtype=amp_dtype, enabled=use_amp
                    ):
                        logits, pred_values = model(
                            inputs["input_ids"], inputs["attention_mask"]
                        )
                        logits_fp32 = logits.float()
                        pred_values_fp32 = pred_values.float()

                        dist = torch.distributions.Categorical(logits=logits_fp32)
                        new_log_probs = dist.log_prob(mb_actions)
                        entropy = dist.entropy().mean()

                        ratio = torch.exp(new_log_probs - mb_old_log_probs)
                        surr1 = ratio * mb_advantages
                        surr2 = (
                            torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                            * mb_advantages
                        )
                        policy_loss = -torch.min(surr1, surr2).mean()
                        value_loss = F.mse_loss(pred_values_fp32, mb_returns)
                        loss = (
                            policy_loss + vf_coef * value_loss - ent_coef * entropy
                        ) / grad_accum_steps

                if use_scaler and not is_warmup:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                accum_count += 1
                if (
                    accum_count % grad_accum_steps == 0
                    or (start + mini_batch_size) >= rollout_steps
                ):
                    if use_scaler and not is_warmup:
                        scaler.unscale_(active_optimizer)
                        torch.nn.utils.clip_grad_norm_(active_params, max_norm=1.0)
                        scaler.step(active_optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(active_params, max_norm=1.0)
                        active_optimizer.step()
                    active_optimizer.zero_grad(set_to_none=True)

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))

        mean_pi_loss = float(np.mean(policy_losses))
        mean_v_loss = float(np.mean(value_losses))
        mean_ent = float(np.mean(entropies))
        vram_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
        phase_tag = " [critic-warmup]" if is_warmup else ""

        print(
            f"Update {update}/{total_updates}{phase_tag} | mean_ep_reward={mean_ep_reward:.2f} | "
            f"pi_loss={mean_pi_loss:.4f} | v_loss={mean_v_loss:.4f} | "
            f"entropy={mean_ent:.4f} | peak_vram={vram_gb:.3f} GB"
        )
        if logger is not None:
            logger.log_metrics(
                {
                    "ppo/mean_ep_reward": mean_ep_reward,
                    "ppo/policy_loss": mean_pi_loss,
                    "ppo/value_loss": mean_v_loss,
                    "ppo/entropy": mean_ent,
                    "system/peak_vram_gb": vram_gb,
                },
                step=update,
            )

        model.save_checkpoint(latest_dir)

    env.close()
    print(f"PPO training complete. Latest checkpoint saved to {latest_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Memory-safe PPO training for FlappyDecisionEnv.")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--total-updates", type=int, default=None)
    parser.add_argument("--critic-warmup-updates", type=int, default=None)
    add_logging_args(parser)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.critic_warmup_updates is not None:
        cfg["critic_warmup_updates"] = args.critic_warmup_updates

    total_updates = (
        args.total_updates if args.total_updates is not None else cfg.get("total_updates", 50)
    )
    logger = create_logger("ppo", cfg, args)
    try:
        train_ppo(cfg=cfg, total_updates=total_updates, logger=logger)
    finally:
        logger.close()


if __name__ == "__main__":
    main()
