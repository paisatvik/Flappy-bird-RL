"""LoRA-wrapped bidirectional encoder with Actor and Critic heads."""

import json
import os
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModel, AutoTokenizer


def detect_lora_target_modules(model: nn.Module) -> List[str]:
    """Detect attention projection layer names for LoRA injection."""
    module_names = [name for name, _ in model.named_modules()]
    joined = " ".join(module_names)

    if "Wqkv" in joined:
        return ["Wqkv"]
    if "q_proj" in joined and "v_proj" in joined:
        return ["q_proj", "v_proj"]
    if "query" in joined and "value" in joined:
        return ["query", "value"]
    return ["q_lin", "v_lin"] if "q_lin" in joined else ["all-linear"]


def get_amp_dtype(device: torch.device) -> torch.dtype:
    """Return optimal autocast dtype for the given device."""
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


class DecisionActorCritic(nn.Module):
    """Shared LoRA encoder with a 2-logit Actor head and 1-scalar Critic head."""

    def __init__(
        self,
        model_name: str = "answerdotai/ModernBERT-base",
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        max_length: int = 96,
    ):
        super().__init__()
        self.model_name = model_name
        self.max_length = max_length
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or "[PAD]"

        base_model = AutoModel.from_pretrained(model_name)
        for param in base_model.parameters():
            param.requires_grad = False

        target_modules = detect_lora_target_modules(base_model)
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias="none",
            task_type=TaskType.FEATURE_EXTRACTION,
        )
        self.encoder = get_peft_model(base_model, lora_config)

        hidden_size = base_model.config.hidden_size
        self.actor_head = nn.Linear(hidden_size, 2)
        self.critic_head = nn.Linear(hidden_size, 1)

    def _pool(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Mean-pool encoder hidden states over non-padding tokens."""
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (actor_logits [B, 2], critic_values [B])."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self._pool(outputs.last_hidden_state, attention_mask)
        logits = self.actor_head(pooled)
        values = self.critic_head(pooled).squeeze(-1)
        return logits, values

    def tokenize(self, prompts: List[str], device: torch.device) -> dict:
        """Tokenize a list of prompt strings with padding and truncation."""
        encoded = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {k: v.to(device) for k, v in encoded.items()}

    @torch.no_grad()
    def act(
        self, prompt_str: str, device: torch.device, deterministic: bool = False
    ) -> Tuple[int, float, float]:
        """Select an action for a single state prompt under no_grad + autocast."""
        was_training = self.training
        self.eval()
        inputs = self.tokenize([prompt_str], device)
        amp_dtype = get_amp_dtype(device)
        use_amp = device.type == "cuda"

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits, values = self.forward(inputs["input_ids"], inputs["attention_mask"])

        logits_fp32 = logits.float()
        dist = torch.distributions.Categorical(logits=logits_fp32)
        if deterministic:
            action_tensor = torch.argmax(logits_fp32, dim=-1)
        else:
            action_tensor = dist.sample()

        log_prob = dist.log_prob(action_tensor)
        if was_training:
            self.train()

        return int(action_tensor.item()), float(log_prob.item()), float(values.float().item())

    def save_checkpoint(self, path: str) -> None:
        """Save LoRA adapter weights, actor/critic heads, tokenizer, and metadata."""
        os.makedirs(path, exist_ok=True)
        self.encoder.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        torch.save(
            {
                "actor_head": self.actor_head.state_dict(),
                "critic_head": self.critic_head.state_dict(),
            },
            os.path.join(path, "heads.pt"),
        )
        meta = {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
        }
        with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load_checkpoint(
        cls, path: str, device: Optional[torch.device] = None
    ) -> "DecisionActorCritic":
        """Load a saved DecisionActorCritic checkpoint from disk."""
        from peft import PeftModel

        meta_path = os.path.join(path, "meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Checkpoint metadata not found at {meta_path}")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        instance = cls.__new__(cls)
        nn.Module.__init__(instance)
        instance.model_name = meta["model_name"]
        instance.max_length = meta["max_length"]
        instance.lora_r = meta["lora_r"]
        instance.lora_alpha = meta["lora_alpha"]
        instance.lora_dropout = meta.get("lora_dropout", 0.05)

        instance.tokenizer = AutoTokenizer.from_pretrained(path)
        if instance.tokenizer.pad_token is None:
            instance.tokenizer.pad_token = instance.tokenizer.eos_token or "[PAD]"

        base_model = AutoModel.from_pretrained(instance.model_name)
        for param in base_model.parameters():
            param.requires_grad = False

        instance.encoder = PeftModel.from_pretrained(base_model, path, is_trainable=True)
        hidden_size = base_model.config.hidden_size
        instance.actor_head = nn.Linear(hidden_size, 2)
        instance.critic_head = nn.Linear(hidden_size, 1)

        heads_state = torch.load(
            os.path.join(path, "heads.pt"), map_location="cpu", weights_only=True
        )
        instance.actor_head.load_state_dict(heads_state["actor_head"])
        instance.critic_head.load_state_dict(heads_state["critic_head"])

        if device is not None:
            instance.to(device)
        return instance
