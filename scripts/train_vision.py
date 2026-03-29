#!/usr/bin/env python3
"""
LoRA fine-tuning script for Gemma 3 vision models on multiple-choice tasks.

Trains a LoRA adapter on top of ``Gemma3ForConditionalGeneration`` using the
HuggingFace ``Trainer`` API.  Mirrors the NLP pipeline's ``train.py`` / axolotl
pattern but handles vision-specific data collation (pixel_values, token_type_ids)
and the Gemma3Processor chat-template interface.

Usage::

    uv run python scripts/train_vision.py configs/vision/train_vision.yaml

Config keys (OmegaConf YAML)::

    base_model            HuggingFace model ID  (default: google/gemma-3-4b-it)
    dataset_path          Path to a HF DatasetDict saved with save_to_disk()
    output_dir            Where to write checkpoints and the final adapter
    lora_r                LoRA rank                          (default: 8)
    lora_alpha            LoRA alpha                         (default: 16)
    lora_dropout          LoRA dropout                       (default: 0.05)
    lora_target_modules   List of module names to target
    lora_model_dir        Optional: LoRA adapter to use as warm-start init
                          (the adapter is merged into the base weights before
                          a fresh LoRA is applied on top)
    num_epochs            Training epochs                    (default: 1)
    batch_size            Per-device train batch size        (default: 4)
    learning_rate         Learning rate                      (default: 2e-4)
    lr_scheduler          LR scheduler type                  (default: cosine)
    warmup_ratio          Warmup fraction                    (default: 0.1)
    bf16                  Use bfloat16 mixed precision       (default: true)
    save_total_limit      Max checkpoints to keep            (default: 10)
    wandb_project         W&B project name                   (default: mashup-vision)
    wandb_run_name        W&B run name                       (optional)
"""

import argparse
import copy
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import DatasetDict, load_from_disk
from omegaconf import DictConfig, OmegaConf
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    Trainer,
    TrainingArguments,
)
from transformers.models.gemma3 import Gemma3ForConditionalGeneration


# ---------------------------------------------------------------------------
# Dotenv helper (mirrors train.py)
# ---------------------------------------------------------------------------


def _load_dotenv() -> None:
    env_file = Path(".env")
    if env_file.exists():
        try:
            from dotenv import load_dotenv

            load_dotenv(env_file)
        except ImportError:
            pass


# ---------------------------------------------------------------------------
# W&B setup
# ---------------------------------------------------------------------------


def _setup_wandb(cfg: DictConfig) -> bool:
    """Configure W&B environment variables.  Returns True if W&B is active."""
    if not os.environ.get("WANDB_API_KEY"):
        print("W&B logging disabled (no WANDB_API_KEY set)")
        return False

    project = cfg.get("wandb_project", "mashup-vision")
    run_name = cfg.get("wandb_run_name") or Path(cfg.output_dir).name

    os.environ.setdefault("WANDB_PROJECT", project)
    os.environ["WANDB_RUN_NAME"] = run_name
    # HuggingFace Trainer picks up WANDB_PROJECT / WANDB_RUN_NAME automatically
    # when report_to="wandb".
    print(f"W&B logging enabled  project={project}  run={run_name}")
    return True


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def _load_base_model(
    base_model_id: str,
    dtype: torch.dtype,
) -> Gemma3ForConditionalGeneration:
    """Load Gemma3ForConditionalGeneration in the requested dtype."""
    print(f"Loading base model: {base_model_id}")
    model = Gemma3ForConditionalGeneration.from_pretrained(
        base_model_id,
        torch_dtype=dtype,
        device_map="auto",
    )
    return model


def _apply_warm_start(
    base_model: Gemma3ForConditionalGeneration,
    lora_model_dir: str,
) -> Gemma3ForConditionalGeneration:
    """Merge a prior LoRA adapter into the base weights (warm-start init).

    Loads the adapter with PeftModel, merges weights back into the base model,
    and returns the resulting plain model so a fresh LoRA can be applied on top.
    """
    print(f"Loading warm-start LoRA adapter from: {lora_model_dir}")
    peft_model = PeftModel.from_pretrained(base_model, lora_model_dir)
    print("Merging warm-start adapter into base weights …")
    merged = peft_model.merge_and_unload()
    print("Merge complete.")
    return merged


def _apply_lora(
    model: Gemma3ForConditionalGeneration,
    cfg: DictConfig,
) -> "PeftModel":
    """Wrap the model with a fresh LoRA adapter."""
    target_modules = list(cfg.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]))
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.get("lora_r", 8),
        lora_alpha=cfg.get("lora_alpha", 16),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        target_modules=target_modules,
        bias="none",
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.print_trainable_parameters()
    return peft_model


# ---------------------------------------------------------------------------
# Data collation
# ---------------------------------------------------------------------------


def _build_single_training_sample(
    row: dict,
    processor: AutoProcessor,
) -> dict:
    """Tokenize one dataset row and produce (input_ids, labels, pixel_values, …).

    Strategy:
      1. Tokenize the *full* conversation (prompt + answer) to get input_ids
         and pixel_values.
      2. Tokenize the *prompt only* (with add_generation_prompt=True) to find
         where the assistant answer begins.
      3. Mask all prompt positions in labels with -100 so the loss is computed
         only on answer tokens.
    """
    messages = row["messages"]

    # The stored messages use {"type": "image"} as a placeholder (no PIL object)
    # so the column can be serialised to Arrow/disk.  We re-inject the PIL image
    # from the top-level "image" column before passing to the processor.
    pil_image = row.get("image")
    if pil_image is not None:
        # Deep-copy the messages structure so we don't mutate the dataset row,
        # then splice the PIL image into the first image placeholder.
        messages = copy.deepcopy(messages)
        for turn in messages:
            content = turn.get("content", [])
            if isinstance(content, list):
                for part in content:
                    if part.get("type") == "image" and "image" not in part:
                        part["image"] = pil_image
                        break  # one image per sample

    # --- full sequence (prompt + answer) ---
    full_enc = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=False,
    )
    input_ids = full_enc["input_ids"][0]          # (seq_len,)
    pixel_values = full_enc.get("pixel_values")   # (num_images, C, H, W) or None
    token_type_ids = full_enc.get("token_type_ids")  # (1, seq_len) or None

    # --- prompt only (to find boundary) ---
    # Only the user turn (no assistant); image placeholder is still present so
    # the token count matches the full-sequence prompt prefix exactly.
    prompt_enc = processor.apply_chat_template(
        messages[:-1],
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
    )
    prompt_len = prompt_enc["input_ids"].shape[1]

    # --- labels: mask prompt positions with -100 ---
    labels = input_ids.clone()
    labels[:prompt_len] = -100

    result: dict[str, Any] = {
        "input_ids": input_ids,           # LongTensor (seq_len,)
        "labels": labels,                  # LongTensor (seq_len,)
    }
    if pixel_values is not None:
        # processor returns (1, num_tiles, C, H, W) or (1, C, H, W); drop batch dim
        result["pixel_values"] = pixel_values[0]
    if token_type_ids is not None:
        result["token_type_ids"] = token_type_ids[0]

    return result


@dataclass
class VisionDataCollator:
    """Batch collator for Gemma3 vision training.

    Left-pads sequences so the right end (answer) is at the same position
    across samples within a batch — important for causal LMs whose attention
    naturally flows left-to-right.

    The ``processor`` must have ``padding_side = "left"`` set before
    this collator is instantiated (done in ``main()``).
    """

    processor: AutoProcessor
    pad_token_id: int

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        """Collate a list of per-sample dicts into a padded batch."""
        max_len = max(f["input_ids"].shape[0] for f in features)
        batch_size = len(features)

        # Pre-allocate padded tensors (left-pad strategy)
        input_ids = torch.full(
            (batch_size, max_len), self.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros(batch_size, max_len, dtype=torch.long)
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long)

        has_pixel_values = "pixel_values" in features[0]
        has_token_type_ids = "token_type_ids" in features[0]

        pixel_values_list: list[torch.Tensor] = []
        token_type_ids_list: list[torch.Tensor] = []

        for i, f in enumerate(features):
            ids: torch.Tensor = f["input_ids"]
            lab: torch.Tensor = f["labels"]
            seq_len = ids.shape[0]
            pad_len = max_len - seq_len

            # Left-pad: fill from the right
            input_ids[i, pad_len:] = ids
            attention_mask[i, pad_len:] = 1
            labels[i, pad_len:] = lab

            if has_pixel_values:
                pixel_values_list.append(f["pixel_values"])
            if has_token_type_ids:
                tti: torch.Tensor = f["token_type_ids"]
                # Left-pad token_type_ids with zeros
                padded_tti = torch.zeros(max_len, dtype=tti.dtype)
                padded_tti[pad_len:] = tti
                token_type_ids_list.append(padded_tti)

        batch: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

        if has_pixel_values:
            # Stack along batch dimension: each element may be (num_tiles, C, H, W)
            # or (C, H, W).  All images are 896×896 (no pan-and-scan tiling by
            # default), so shapes match and stacking is safe.
            try:
                batch["pixel_values"] = torch.stack(pixel_values_list, dim=0)
            except RuntimeError:
                # Shapes differ (pan-and-scan produced different tile counts).
                # Fall back to passing as a list — Gemma3 forward() accepts both.
                batch["pixel_values"] = pixel_values_list  # type: ignore[assignment]

        if has_token_type_ids:
            batch["token_type_ids"] = torch.stack(token_type_ids_list, dim=0)

        return batch


# ---------------------------------------------------------------------------
# Custom Trainer (to forward pixel_values + token_type_ids to the model)
# ---------------------------------------------------------------------------


class VisionTrainer(Trainer):
    """Subclass of HF Trainer that forwards vision-specific inputs to the model.

    The default Trainer only passes ``input_ids``, ``attention_mask``, and
    ``labels`` to the model.  Gemma3ForConditionalGeneration also needs
    ``pixel_values`` (and optionally ``token_type_ids``) to embed image patches.
    We override ``compute_loss`` to handle this gracefully.
    """

    def compute_loss(
        self,
        model,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        **kwargs,
    ):
        """Forward pass with vision inputs, then compute cross-entropy loss.

        We build a shallow copy of ``inputs`` before extracting ``labels`` so
        that the original batch dict is never mutated.  HuggingFace Trainer
        can reuse the same dict object across gradient-accumulation micro-steps,
        so an in-place ``pop`` would silently drop ``labels`` on subsequent
        micro-steps and cause a silent KeyError or wrong-loss bug.
        """
        inputs = dict(inputs)  # shallow copy — avoids mutating the Trainer's batch dict
        labels = inputs.pop("labels")

        outputs = model(**inputs)
        # logits: (batch, seq_len, vocab_size)
        logits: torch.Tensor = outputs.logits

        # Causal shift: predict token t from hidden state at t-1
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

        return (loss, outputs) if return_outputs else loss


# ---------------------------------------------------------------------------
# Sanity-check helper
# ---------------------------------------------------------------------------


def _print_sample(row: dict, processor: AutoProcessor, sample_idx: int = 0) -> None:
    """Decode and print the first sample for a quick visual sanity check."""
    print(f"\n{'─' * 60}")
    print(f"Dataset sample [{sample_idx}]")
    print(f"{'─' * 60}")
    messages = row["messages"]
    for turn in messages:
        role = turn["role"]
        content = turn["content"]
        if isinstance(content, list):
            for part in content:
                if part.get("type") == "text":
                    print(f"  [{role}] {part['text'][:200]}")
                elif part.get("type") == "image":
                    print(f"  [{role}] <image>")
        else:
            print(f"  [{role}] {str(content)[:200]}")
    print(f"{'─' * 60}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    _load_dotenv()

    parser = argparse.ArgumentParser(
        description="LoRA fine-tuning for Gemma 3 vision models."
    )
    parser.add_argument("config", type=Path, help="Path to the YAML config file")
    args = parser.parse_args()

    if not args.config.exists():
        parser.error(f"Config file not found: {args.config}")

    cfg: DictConfig = OmegaConf.load(args.config)
    print(f"Loaded config: {args.config}")
    print(OmegaConf.to_yaml(cfg))

    # ── W&B ───────────────────────────────────────────────────────────
    use_wandb = _setup_wandb(cfg)
    report_to = "wandb" if use_wandb else "none"

    # ── Paths & dtype ─────────────────────────────────────────────────
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.bfloat16 if cfg.get("bf16", True) else torch.float32
    base_model_id: str = cfg.get("base_model", "google/gemma-3-4b-it")

    # ── Processor ─────────────────────────────────────────────────────
    print(f"Loading processor: {base_model_id}")
    processor: AutoProcessor = AutoProcessor.from_pretrained(base_model_id)
    # Left-padding ensures the answer tokens (at the right) are never split
    # across batch items during causal-LM training.
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
        print("Set pad_token = eos_token")

    pad_token_id: int = processor.tokenizer.pad_token_id

    # ── Base model ────────────────────────────────────────────────────
    model = _load_base_model(base_model_id, dtype)

    # ── Optional warm-start init ──────────────────────────────────────
    lora_model_dir = cfg.get("lora_model_dir")
    if lora_model_dir:
        lora_adapter_cfg = Path(lora_model_dir) / "adapter_config.json"
        if lora_adapter_cfg.exists():
            model = _apply_warm_start(model, str(lora_model_dir))
        else:
            print(
                f"Warning: lora_model_dir={lora_model_dir!r} has no adapter_config.json; "
                "skipping warm-start merge."
            )

    # ── Apply LoRA ────────────────────────────────────────────────────
    model = _apply_lora(model, cfg)

    # ── Dataset ───────────────────────────────────────────────────────
    # Support both the pipeline convention (datasets[0].path, injected by task
    # configs) and a direct top-level dataset_path key.
    if cfg.get("datasets"):
        dataset_path: str = cfg.datasets[0].path
    else:
        dataset_path = cfg.dataset_path
    print(f"Loading dataset from: {dataset_path}")
    raw = load_from_disk(dataset_path)

    if isinstance(raw, DatasetDict):
        if "train" in raw:
            train_ds = raw["train"]
        else:
            first_split = next(iter(raw.keys()))
            print(
                f"Warning: no 'train' split found; using first available split: {first_split!r}"
            )
            train_ds = raw[first_split]
        print(f"Train split: {len(train_ds)} examples")
    else:
        # Flat dataset (no splits)
        train_ds = raw
        print(f"Flat dataset (no splits): {len(train_ds)} examples")

    # Quick sanity check on the first sample
    if len(train_ds) > 0:
        _print_sample(train_ds[0], processor, sample_idx=0)

    # ── Pre-tokenize ──────────────────────────────────────────────────
    # We tokenize up-front so collation is fast during training.
    print("Pre-tokenizing training data …")
    tokenized_samples: list[dict] = []
    for row in tqdm(train_ds, desc="Tokenizing"):
        try:
            sample = _build_single_training_sample(row, processor)
            tokenized_samples.append(sample)
        except Exception as exc:
            print(f"Warning: skipping sample due to error: {exc}")
            continue

    print(f"Tokenized {len(tokenized_samples)} / {len(train_ds)} samples")

    # ── Data collator ─────────────────────────────────────────────────
    collator = VisionDataCollator(processor=processor, pad_token_id=pad_token_id)

    # ── TrainingArguments ─────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=cfg.get("num_epochs", 1),
        per_device_train_batch_size=cfg.get("batch_size", 4),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 1),
        learning_rate=cfg.get("learning_rate", 2e-4),
        lr_scheduler_type=cfg.get("lr_scheduler", "cosine"),
        warmup_ratio=cfg.get("warmup_ratio", 0.1),
        bf16=cfg.get("bf16", True),
        fp16=False,
        logging_steps=cfg.get("logging_steps", 1),
        save_strategy="epoch",
        save_total_limit=cfg.get("save_total_limit", 10),
        report_to=report_to,
        run_name=cfg.get("wandb_run_name", Path(cfg.output_dir).name),
        remove_unused_columns=False,  # CRITICAL: keep pixel_values / token_type_ids
        dataloader_pin_memory=False,  # avoid issues with non-tensor fields
        label_names=["labels"],
    )

    # ── Trainer ───────────────────────────────────────────────────────
    trainer = VisionTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_samples,  # type: ignore[arg-type]
        data_collator=collator,
    )

    # ── Train ─────────────────────────────────────────────────────────
    print("Starting training …")
    trainer.train()
    print("Training complete.")

    # ── Save adapter + processor ──────────────────────────────────────
    print(f"Saving LoRA adapter to: {output_dir}")
    model.save_pretrained(str(output_dir))

    print(f"Saving processor to: {output_dir}")
    processor.save_pretrained(str(output_dir))

    # Persist the resolved config alongside the adapter for reproducibility
    config_out = output_dir / "train_config.yaml"
    OmegaConf.save(cfg, str(config_out))
    print(f"Config saved to: {config_out}")

    # ── .done marker ──────────────────────────────────────────────────
    done_marker = output_dir / ".done"
    done_marker.write_text(
        json.dumps(
            {
                "base_model": base_model_id,
                "dataset_path": str(dataset_path),
                "num_epochs": cfg.get("num_epochs", 1),
                "output_dir": str(output_dir),
            },
            indent=2,
        )
    )
    print(f"Done marker written: {done_marker}")
    print("train_vision.py finished successfully.")


if __name__ == "__main__":
    main()