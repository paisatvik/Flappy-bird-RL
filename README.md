# Flappy Bird RL for Decision Models (4 GB VRAM)

A lightweight Reinforcement Learning pipeline that trains a bidirectional text encoder (`answerdotai/ModernBERT-base` with LoRA adapters) to play `FlappyBird-v0` via a state-to-text Gymnasium wrapper, designed to stay strictly under **3.5 GB peak VRAM** on a 4 GB GPU.

## Pipeline Overview

1. **State-to-Text Wrapper (`src/env.py`):** Converts `FlappyBird-v0` observations into compact text prompts (`< 96` tokens) with `frame_skip=3`.
2. **Actor-Critic Model (`src/model.py`):** Freezes the base encoder, injects LoRA (`r=8, alpha=16`) into attention projections, and attaches a 2-logit Actor head (`noop`, `flap`) and 1-scalar Critic head ($V(s)$).
3. **Stage 1 — Behavioral Cloning (`src/expert.py`, `src/bc_train.py`):** Collects `(prompt, action)` data from a rule-based heuristic expert and warm-starts the policy via supervised `CrossEntropyLoss`.
4. **Stage 2 — Memory-Safe PPO (`src/ppo_train.py`):** Fine-tunes from `checkpoints/bc_best` using CPU GAE, mixed precision (`autocast`), `mini_batch_size=16`, and gradient accumulation.

---

## Setup (with `uv`)

```bash
uv venv
uv pip install -r requirements.txt --torch-backend=auto
```

---

## Usage

### 1. Run Smoke & VRAM Tests
```bash
uv run python -m pytest tests/test_smoke.py -v
```

### 2. Collect Behavioral Cloning Data
```bash
# Default ("simple") heuristic
uv run python -m src.expert --episodes 100 --out data/bc_dataset.jsonl

# Velocity-Aware (PD) heuristic
uv run python -m src.expert --policy pd --margin 0.02 --kd 0.08 --vel-threshold 0.0 --episodes 100

# Look-Ahead / Trajectory heuristic
uv run python -m src.expert --policy lookahead --horizon 12 --safety-pad 8.0 --episodes 100
```

### 3. Train Stage 1 (Behavioral Cloning)
```bash
uv run python -m src.bc_train
```
Saves the best validation checkpoint to `checkpoints/bc_best`.

### 4. Train Stage 2 (PPO)
```bash
uv run python -m src.ppo_train
```
Warm-starts from `checkpoints/bc_best` (if present) and saves checkpoints to `checkpoints/ppo_latest` and `checkpoints/ppo_best`.

### 5. Evaluate & Watch Live Gameplay
```bash
uv run python -m src.eval --checkpoint checkpoints/ppo_best --episodes 5 --render
```

---

## Visualization & Experiment Tracking (TensorBoard & W&B)

Both **TensorBoard** and **Weights & Biases (`wandb`)** are enabled by default in `src/bc_train.py` and `src/ppo_train.py` via `src/logger.py`.

### Configuration (`config.yaml`)
```yaml
log_dir: "logs"
use_tensorboard: true
use_wandb: true
wandb_project: "flappy-decision-rl"
wandb_mode: "online"  # "online", "offline", or "disabled"
```

### CLI Overrides
Both `src.bc_train` and `src.ppo_train` accept the following flags:
- `--no-tb` — Disable TensorBoard logging.
- `--no-wandb` — Disable Weights & Biases logging.
- `--wandb-mode online|offline|disabled` — Override `wandb_mode` from `config.yaml`.

Examples:
```bash
# Log to TensorBoard only
uv run python -m src.ppo_train --no-wandb

# Log to TensorBoard + W&B offline (no internet/login required)
uv run python -m src.ppo_train --wandb-mode offline
```

### Viewing TensorBoard
TensorBoard event files are written to timestamped folders under `logs/` (e.g., `logs/bc_YYYYMMDD_HHMMSS/` and `logs/ppo_YYYYMMDD_HHMMSS/`). Launch the dashboard with:
```bash
uv run tensorboard --logdir logs
```
Then open `http://localhost:6006` in your browser.

### Using Weights & Biases (`wandb`)
1. **Online mode:** Log in once before training:
   ```bash
   uv run wandb login
   ```
   Runs will stream live to your `flappy-decision-rl` project on W&B. *(If `online` initialization fails—for example, when offline or not logged in—`RunLogger` automatically falls back to `offline` mode so training won't crash.)*
2. **Syncing offline runs later:** Local W&B runs are stored in `logs/wandb/`. Upload any offline run with:
   ```bash
   uv run wandb sync logs/wandb/offline-run-<timestamp>-<id>
   ```

### Logged Metrics
- **Behavioral Cloning (`bc_train.py`):** `bc/train_loss`, `bc/val_loss`, `bc/val_acc`, `system/peak_vram_gb`
- **PPO (`ppo_train.py`):** `ppo/mean_ep_reward`, `ppo/policy_loss`, `ppo/value_loss`, `ppo/entropy`, `system/peak_vram_gb`
