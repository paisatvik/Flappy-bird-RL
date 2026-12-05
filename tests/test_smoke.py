"""Smoke tests for environment wrapper and 4 GB VRAM ceiling."""

import pytest
import torch
import yaml

from src.env import FlappyDecisionEnv
from src.model import DecisionActorCritic, get_amp_dtype


def test_env_step_and_prompt_length():
    """Verify FlappyDecisionEnv resets, steps, and produces prompts < 96 tokens."""
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    env = FlappyDecisionEnv(frame_skip=cfg.get("frame_skip", 3))
    prompt, info = env.reset(seed=42)
    assert isinstance(prompt, str)
    assert "raw_obs" in info
    assert "State:" in prompt and "Flap now?" in prompt

    # Rough word/char check + exact tokenizer check
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    tokens = tokenizer(prompt, truncation=False)["input_ids"]
    assert len(tokens) < cfg.get("max_length", 96), f"Prompt too long: {len(tokens)} tokens"

    for action in [0, 1, 0]:
        next_prompt, reward, terminated, truncated, step_info = env.step(action)
        assert isinstance(next_prompt, str)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert "raw_obs" in step_info
        if terminated or truncated:
            break

    env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for VRAM check")
def test_vram_ceiling():
    """Run 1 dummy forward+backward pass (batch=16, seq_len=96) and assert peak VRAM < 3.5 GB."""
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = DecisionActorCritic(
        model_name=cfg["model_name"],
        lora_r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg.get("lora_dropout", 0.05),
        max_length=cfg.get("max_length", 96),
    ).to(device)
    model.train()

    batch_size = 16
    seq_len = 96
    vocab_size = model.tokenizer.vocab_size
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long, device=device)

    amp_dtype = get_amp_dtype(device)
    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
        logits, values = model(input_ids, attention_mask)
        loss = logits.float().sum() + values.float().sum()

    loss.backward()

    peak_bytes = torch.cuda.max_memory_allocated(device)
    peak_gb = peak_bytes / (1024**3)
    print(f"Peak VRAM allocated: {peak_gb:.3f} GB")
    assert peak_bytes < 3.5 * (1024**3), f"Peak VRAM {peak_gb:.3f} GB exceeded 3.5 GB limit"
