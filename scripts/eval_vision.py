#!/usr/bin/env python3
"""
Evaluation script for Gemma 3 vision LoRA adapters on image classification tasks.

Evaluates a ``Gemma3ForConditionalGeneration`` model (optionally with a LoRA
adapter) on a preprocessed vision dataset stored as a HuggingFace DatasetDict.

Mirrors the NLP pipeline's ``eval.py`` / ``src/mashup/evaluation.py`` pattern
but handles vision-specific inputs (pixel_values, token_type_ids) and uses
the Gemma3Processor's ``apply_chat_template`` interface.

Usage::

    uv run python scripts/eval_vision.py configs/vision/eval_vision.yaml

Config keys (OmegaConf YAML)::

    base_model              HuggingFace model ID  (default: google/gemma-3-4b-it)
    model_path              Path to LoRA adapter dir or merged model  (optional)
    datasets:
      - path: /path/to/dataset   # HF DatasetDict saved with save_to_disk()
    eval:
      batch_size            Samples per forward pass  (default: 4)
      dtype                 "bfloat16" | "float16" | "float32"  (default: bfloat16)
      split                 Dataset split to evaluate  (default: test)
      checkpoints           Evaluate all checkpoint-N/ subdirs  (default: false)
      max_samples           Cap on dataset size, useful for fast relevance probes
                            (default: None — use full split)
    output_dir              Where to write eval_results.json and .done marker
    wandb_project           W&B project name  (default: mashup-vision-eval)
    wandb_run_name          W&B run name  (optional)
    wandb_group             W&B group  (optional)

Metrics produced::

    accuracy      **Token-level** accuracy: fraction of *individual answer tokens*
                  predicted correctly (teacher-forcing, same as the NLP pipeline).
                  For single-token class names this equals exact_match.  For
                  multi-token names (e.g. "annual crop land", "red and white circle
                  30 kph speed limit") this is a softer metric that gives partial
                  credit per token.  ``summary.py`` and ``analysis/`` rank runs by
                  ``accuracy``, matching the NLP pipeline's convention.

    exact_match   **Sample-level** accuracy: fraction of samples where *every*
                  answer token is predicted correctly.  This is the standard
                  image-classification accuracy and is the most interpretable
                  metric for downstream comparison.

    num_samples   Number of evaluated samples
"""

import argparse
import copy
import json
import os
import re
from pathlib import Path
from typing import Any

import torch

from datasets import DatasetDict, load_from_disk
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from transformers import AutoProcessor
from transformers.models.gemma3 import Gemma3ForConditionalGeneration


# ---------------------------------------------------------------------------
# Dotenv helper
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
# W&B helpers
# ---------------------------------------------------------------------------


def _log_wandb(cfg: DictConfig, results: list[dict], tags: list[str]) -> None:
    """Log evaluation results to Weights & Biases."""
    try:
        import wandb
    except ImportError:
        print("wandb not installed — skipping W&B logging")
        return

    wandb.init(
        project=cfg.get("wandb_project", "mashup-vision-eval"),
        name=cfg.get("wandb_run_name"),
        group=cfg.get("wandb_group"),
        config=OmegaConf.to_container(cfg, resolve=True),
        tags=tags,
    )
    for r in results:
        wandb.log(r)
    wandb.finish()


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def _resolve_base_model(base_model: str) -> str:
    """If base_model points to a LoRA adapter dir, resolve to its base weights.

    This prevents ``AutoModel.from_pretrained`` from attempting (and failing)
    to auto-load adapter weights when the path happens to contain an
    ``adapter_config.json``.
    """
    adapter_cfg_path = Path(base_model) / "adapter_config.json"
    if adapter_cfg_path.exists():
        data = json.loads(adapter_cfg_path.read_text())
        resolved = data.get("base_model_name_or_path", base_model)
        if resolved != base_model:
            print(f"Resolved base_model: {base_model} → {resolved}")
        return resolved
    return base_model


def _load_model(
    base_model: str,
    model_path: str | None,
    dtype: torch.dtype,
) -> Gemma3ForConditionalGeneration:
    """Load the vision model, auto-detecting LoRA adapters vs full models.

    Logic:
      - If ``model_path`` exists and contains ``adapter_config.json``:
        load base model + wrap with PeftModel.
      - Else if ``model_path`` is set: load it as a full/merged model.
      - Else: load ``base_model`` directly.
    """
    is_lora = model_path and (Path(model_path) / "adapter_config.json").exists()

    if is_lora:
        from peft import PeftModel

        resolved_base = _resolve_base_model(base_model)
        print(f"Loading base model: {resolved_base}")
        base = Gemma3ForConditionalGeneration.from_pretrained(
            resolved_base,
            torch_dtype=dtype,
            device_map="auto",
        )
        print(f"Loading LoRA adapter: {model_path}")
        model = PeftModel.from_pretrained(base, model_path)
        print(f"Loaded LoRA model ({model_path}) on top of {resolved_base}")
    elif model_path:
        print(f"Loading full model: {model_path}")
        model = Gemma3ForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map="auto",
        )
    else:
        print(f"Loading base model: {base_model}")
        model = Gemma3ForConditionalGeneration.from_pretrained(
            base_model,
            torch_dtype=dtype,
            device_map="auto",
        )

    model.eval()
    return model


def _load_base_only(
    base_model: str,
    dtype: torch.dtype,
) -> Gemma3ForConditionalGeneration:
    """Load just the base weights (used once in checkpoint-sweep mode)."""
    resolved = _resolve_base_model(base_model)
    print(f"Loading base model (once, for checkpoint sweep): {resolved}")
    base = Gemma3ForConditionalGeneration.from_pretrained(
        resolved,
        torch_dtype=dtype,
        device_map="auto",
    )
    return base


# ---------------------------------------------------------------------------
# Checkpoint discovery
# ---------------------------------------------------------------------------


def _discover_checkpoints(model_path: str) -> list[tuple[int, Path]]:
    """Find ``checkpoint-N`` subdirectories, sorted by step number."""
    model_dir = Path(model_path)
    checkpoints: list[tuple[int, Path]] = []
    if not model_dir.is_dir():
        return checkpoints
    for d in model_dir.iterdir():
        if d.is_dir():
            m = re.match(r"checkpoint-(\d+)$", d.name)
            if m:
                checkpoints.append((int(m.group(1)), d))
    checkpoints.sort(key=lambda x: x[0])
    return checkpoints


# ---------------------------------------------------------------------------
# Per-sample processing
# ---------------------------------------------------------------------------


def _tokenize_sample(
    row: dict,
    processor: AutoProcessor,
) -> dict[str, Any]:
    """Build full-sequence inputs and find the answer boundary.

    Returns a dict with:
      - ``input_ids``       LongTensor (seq_len,)
      - ``pixel_values``    Tensor (num_tiles, C, H, W) or None
      - ``token_type_ids``  LongTensor (seq_len,) or None
      - ``prompt_len``      int — number of tokens before the answer starts
      - ``answer_ids``      list[int] — raw token IDs of the expected answer
    """
    messages: list[dict] = row["messages"]

    # The stored messages use {"type": "image"} as a placeholder (no PIL object)
    # so the column can be serialised to Arrow/disk.  Re-inject the PIL image
    # from the top-level "image" column before passing to the processor.
    pil_image = row.get("image")
    if pil_image is not None:
        messages = copy.deepcopy(messages)
        for turn in messages:
            content = turn.get("content", [])
            if isinstance(content, list):
                for part in content:
                    if part.get("type") == "image" and "image" not in part:
                        part["image"] = pil_image
                        break  # one image per sample

    # Full sequence: prompt + answer
    full_enc = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=False,
    )
    input_ids: torch.Tensor = full_enc["input_ids"][0]          # (seq_len,)
    pixel_values: torch.Tensor | None = full_enc.get("pixel_values")
    token_type_ids: torch.Tensor | None = full_enc.get("token_type_ids")

    if pixel_values is not None:
        pixel_values = pixel_values[0]   # drop batch dim → (num_tiles, C, H, W)
    if token_type_ids is not None:
        token_type_ids = token_type_ids[0]   # drop batch dim → (seq_len,)

    # Prompt only (with generation prompt) — to find where the answer begins
    prompt_enc = processor.apply_chat_template(
        messages[:-1],
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
    )
    prompt_len: int = prompt_enc["input_ids"].shape[1]

    # The answer token IDs are everything after the prompt in the full sequence.
    # We exclude trailing special tokens (EOS / EOT) from the answer boundary
    # using a decode-based whitespace/special check mirroring the NLP eval.
    answer_ids_raw: list[int] = input_ids[prompt_len:].tolist()

    # Strip trailing whitespace-only or special tokens from the answer labels
    tokenizer = processor.tokenizer
    special_ids: set[int] = set(tokenizer.all_special_ids)
    if hasattr(tokenizer, "added_tokens_decoder"):
        for tid, tok in tokenizer.added_tokens_decoder.items():
            if tok.special:
                special_ids.add(tid)

    trimmed = list(answer_ids_raw)
    while trimmed:
        last = trimmed[-1]
        if last in special_ids or tokenizer.decode([last]).strip() == "":
            trimmed.pop()
        else:
            break

    return {
        "input_ids": input_ids,
        "pixel_values": pixel_values,
        "token_type_ids": token_type_ids,
        "prompt_len": prompt_len,
        "answer_ids": trimmed,   # pure answer token IDs (no trailing specials)
    }


# ---------------------------------------------------------------------------
# Batch collation (eval — no left-pad needed, but we right-pad for batching)
# ---------------------------------------------------------------------------


def _collate_eval_batch(
    samples: list[dict[str, Any]],
    pad_token_id: int,
) -> dict[str, Any]:
    """Collate pre-tokenized eval samples into a padded batch.

    Uses right-padding (the default for eval since we extract logits at
    specific positions tracked per-sample, not at the global last position).
    Returns plain dicts — no device placement; callers move tensors to device.
    """
    max_len = max(s["input_ids"].shape[0] for s in samples)
    batch_size = len(samples)

    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros(batch_size, max_len, dtype=torch.long)

    has_pv = any(s["pixel_values"] is not None for s in samples)
    has_tti = any(s["token_type_ids"] is not None for s in samples)

    pixel_values_list: list[torch.Tensor] = []
    token_type_ids_padded = torch.zeros(batch_size, max_len, dtype=torch.long)

    for i, s in enumerate(samples):
        ids: torch.Tensor = s["input_ids"]
        seq_len = ids.shape[0]
        input_ids[i, :seq_len] = ids
        attention_mask[i, :seq_len] = 1

        if has_pv and s["pixel_values"] is not None:
            pixel_values_list.append(s["pixel_values"])

        if has_tti and s["token_type_ids"] is not None:
            tti: torch.Tensor = s["token_type_ids"]
            token_type_ids_padded[i, : tti.shape[0]] = tti

    batch: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "prompt_lens": [s["prompt_len"] for s in samples],
        "answer_ids_list": [s["answer_ids"] for s in samples],
    }

    if has_pv and pixel_values_list:
        try:
            batch["pixel_values"] = torch.stack(pixel_values_list, dim=0)
        except RuntimeError:
            # Tile counts differ per image (pan-and-scan); pass as list.
            batch["pixel_values"] = pixel_values_list  # type: ignore[assignment]

    if has_tti:
        batch["token_type_ids"] = token_type_ids_padded

    return batch


# ---------------------------------------------------------------------------
# Sanity-check printer (mirrors NLP eval)
# ---------------------------------------------------------------------------


def _print_sanity_check(
    samples: list[dict[str, Any]],
    per_sample_preds: list[list[int]],
    processor: AutoProcessor,
    max_show: int = 5,
) -> None:
    """Decode predicted vs expected answer tokens for the first few samples."""
    tokenizer = processor.tokenizer
    n = min(len(samples), max_show)
    print(f"\n{'─' * 60}")
    print("Sanity check (first batch, answer tokens only)")
    print(f"{'─' * 60}")
    for i in range(n):
        expected_ids = samples[i]["answer_ids"]
        predicted_ids = per_sample_preds[i]
        expected_text = tokenizer.decode(expected_ids)
        predicted_text = tokenizer.decode(predicted_ids)
        match = "ok" if predicted_ids == expected_ids else "MISMATCH"
        print(f"  [{i}] expected : {expected_text!r}")
        print(f"       got      : {predicted_text!r}  ({match})")
    print(f"{'─' * 60}\n")


# ---------------------------------------------------------------------------
# Core forward + scoring loop
# ---------------------------------------------------------------------------


@torch.inference_mode()
def _evaluate_single(
    model: Gemma3ForConditionalGeneration,
    processor: AutoProcessor,
    tokenized: list[dict[str, Any]],
    batch_size: int,
    desc: str = "Evaluating",
) -> dict[str, float | int]:
    """Run the evaluation loop and return raw metrics.

    For each sample we:
      1. Run a forward pass on the full (prompt + answer) sequence.
      2. Extract the logit predictions at the answer token positions
         (teacher-forcing: each answer token is predicted from the previous
         ground-truth token, same as the NLP eval).
      3. Compare argmax predictions to the expected answer token IDs.

    This exactly mirrors the NLP pipeline's ``_evaluate_single``.

    Returns::

        accuracy        token-level accuracy over answer tokens
        exact_match     fraction of samples with all answer tokens correct
        num_samples     total samples evaluated
        num_answer_tokens  total answer tokens evaluated
    """
    device = next(model.parameters()).device
    pad_token_id: int = processor.tokenizer.pad_token_id or 0

    total_correct = 0
    total_tokens = 0
    exact_matches = 0
    is_first_batch = True

    for start in tqdm(range(0, len(tokenized), batch_size), desc=desc):
        batch_samples = tokenized[start : start + batch_size]
        batch = _collate_eval_batch(batch_samples, pad_token_id)

        # Move tensors to model device
        model_inputs: dict[str, Any] = {
            "input_ids": batch["input_ids"].to(device),
            "attention_mask": batch["attention_mask"].to(device),
        }
        if "pixel_values" in batch:
            pv = batch["pixel_values"]
            if isinstance(pv, torch.Tensor):
                model_inputs["pixel_values"] = pv.to(device)
            else:
                # List of tensors (variable tile counts)
                model_inputs["pixel_values"] = [t.to(device) for t in pv]
        if "token_type_ids" in batch:
            model_inputs["token_type_ids"] = batch["token_type_ids"].to(device)

        outputs = model(**model_inputs)
        # logits: (batch, seq_len, vocab_size)
        logits: torch.Tensor = outputs.logits  # still on `device`

        # Causal shift: logit at position t predicts token at t+1.
        # We want predictions for answer tokens which start at prompt_len,
        # so we look at logits[:, prompt_len-1 : prompt_len-1+answer_len, :].
        prompt_lens: list[int] = batch["prompt_lens"]
        answer_ids_list: list[list[int]] = batch["answer_ids_list"]

        per_sample_preds: list[list[int]] = []

        for i, (p_len, ans_ids) in enumerate(zip(prompt_lens, answer_ids_list, strict=True)):
            if not ans_ids:
                per_sample_preds.append([])
                continue

            ans_len = len(ans_ids)
            # logits at positions [p_len-1 .. p_len-1+ans_len) predict
            # tokens at positions [p_len .. p_len+ans_len)
            start_logit = p_len - 1
            end_logit = start_logit + ans_len

            if end_logit > logits.shape[1]:
                # Sequence was truncated — skip gracefully
                per_sample_preds.append([])
                continue

            ans_logits = logits[i, start_logit:end_logit, :]  # (ans_len, V)
            pred_ids = ans_logits.argmax(dim=-1).cpu().tolist()  # (ans_len,)
            per_sample_preds.append(pred_ids)

            # Accumulate token-level stats
            n_correct = sum(p == g for p, g in zip(pred_ids, ans_ids, strict=True))
            total_correct += n_correct
            total_tokens += ans_len
            if n_correct == ans_len:
                exact_matches += 1

        if is_first_batch:
            _print_sanity_check(batch_samples, per_sample_preds, processor)
            is_first_batch = False

    num_samples = len(tokenized)
    accuracy = total_correct / total_tokens if total_tokens else 0.0
    exact_match = exact_matches / num_samples if num_samples else 0.0

    return {
        "accuracy": round(accuracy, 6),
        "exact_match": round(exact_match, 6),
        "num_samples": num_samples,
        "num_answer_tokens": total_tokens,
    }


# ---------------------------------------------------------------------------
# Results helpers
# ---------------------------------------------------------------------------


def _print_results(results: dict) -> None:
    ckpt_line = (
        f"  Checkpoint     : {results['checkpoint']}\n"
        if "checkpoint" in results
        else ""
    )
    print(
        f"\n{'=' * 50}\n"
        f"  Token accuracy : {results['accuracy']:.4f}\n"
        f"  Exact match    : {results['exact_match']:.4f}\n"
        f"  Samples        : {results['num_samples']}\n"
        f"  Answer tokens  : {results['num_answer_tokens']}\n"
        f"{ckpt_line}"
        f"{'=' * 50}"
    )


def _write_results(results: dict, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    out_path = dest / "eval_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Results saved to {out_path}")


# ---------------------------------------------------------------------------
# Main evaluate function
# ---------------------------------------------------------------------------


def evaluate(cfg: DictConfig) -> dict | list[dict]:
    """Evaluate a Gemma 3 vision model on a preprocessed DatasetDict.

    Supports:
    - Single model evaluation (default).
    - Checkpoint sweep (``eval.checkpoints: true``): loads the base model once,
      then swaps LoRA adapters for each ``checkpoint-N/`` subdir, mirroring
      the NLP pipeline's efficient checkpoint evaluation.

    Returns a single results dict or a list of dicts (checkpoint mode).
    """
    eval_cfg = cfg.get("eval", {})
    dtype_str: str = eval_cfg.get("dtype", "bfloat16")
    dtype: torch.dtype = getattr(torch, dtype_str)
    batch_size: int = eval_cfg.get("batch_size", 4)
    split: str = eval_cfg.get("split", "test")
    eval_checkpoints: bool = eval_cfg.get("checkpoints", False)
    max_samples: int | None = eval_cfg.get("max_samples")

    base_model: str = cfg.get("base_model", "google/gemma-3-4b-it")
    model_path: str | None = cfg.get("model_path")
    output_dir = Path(cfg.output_dir)

    # ── Dataset ───────────────────────────────────────────────────────
    dataset_path: str = cfg.datasets[0].path
    print(f"Loading dataset from: {dataset_path}")
    raw = load_from_disk(dataset_path)

    if isinstance(raw, DatasetDict):
        available = list(raw.keys())
        if split and split in raw:
            ds = raw[split]
            print(f"Using split '{split}' ({len(ds)} examples)")
        elif split:
            print(
                f"Warning: split '{split}' not found in {dataset_path}. "
                f"Available: {available}. Falling back to first split: {available[0]!r}"
            )
            split = available[0]
            ds = raw[split]
        else:
            split = available[0]
            ds = raw[split]
            print(f"No split specified; using first available: {split!r} ({len(ds)} examples)")
    else:
        # Flat dataset — no splits
        ds = raw
        split = "flat"
        print(f"Loaded flat dataset (no splits): {len(ds)} examples")

    if max_samples and max_samples < len(ds):
        print(f"Capping dataset at {max_samples} samples (eval.max_samples={max_samples})")
        ds = ds.select(range(max_samples))

    print(f"Evaluating on {len(ds)} samples")

    # ── Processor ─────────────────────────────────────────────────────
    # Try loading from the adapter/model dir first (it may have been saved
    # there by train_vision.py), then fall back to the base model ID.
    processor_source = model_path if model_path and Path(model_path).is_dir() else base_model
    print(f"Loading processor from: {processor_source}")
    try:
        processor: AutoProcessor = AutoProcessor.from_pretrained(processor_source)
    except Exception:
        print(f"Could not load processor from {processor_source}; trying base model")
        processor = AutoProcessor.from_pretrained(base_model)

    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    # ── Pre-tokenize ──────────────────────────────────────────────────
    print("Pre-tokenizing evaluation data …")
    tokenized: list[dict[str, Any]] = []
    for row in tqdm(ds, desc="Tokenizing"):
        try:
            sample = _tokenize_sample(row, processor)
            tokenized.append(sample)
        except Exception as exc:
            print(f"Warning: skipping sample due to tokenization error: {exc}")
            continue

    if not tokenized:
        raise RuntimeError("No samples could be tokenized — check your dataset format.")

    print(f"Tokenized {len(tokenized)} / {len(ds)} samples")

    # ── Checkpoint sweep ──────────────────────────────────────────────
    checkpoints: list[tuple[int, Path]] = []
    if eval_checkpoints and model_path:
        checkpoints = _discover_checkpoints(model_path)
        if not checkpoints:
            print(
                f"eval.checkpoints=true but no checkpoint-N/ dirs found in "
                f"{model_path!r} — evaluating final model only."
            )

    if checkpoints:
        # Are the checkpoints LoRA adapters?
        first_ckpt_path = checkpoints[0][1]
        is_lora_ckpt = (first_ckpt_path / "adapter_config.json").exists()

        # Build the list of (step, path_str, display_name) to evaluate.
        # We always include the "final" model (model_path itself) at the end.
        targets: list[tuple[int | None, str, str]] = [
            (step, str(p), p.name) for step, p in checkpoints
        ]
        targets.append((None, str(model_path), "final"))

        all_results: list[dict] = []
        output_dir.mkdir(parents=True, exist_ok=True)

        if is_lora_ckpt:
            from peft import PeftModel

            # Load base once, swap adapters per checkpoint — efficient.
            base = _load_base_only(base_model, dtype)

            for step, adapter_path, ckpt_name in targets:
                print(f"\n{'━' * 60}")
                label = "Final model" if step is None else f"Checkpoint: {ckpt_name} (step {step})"
                print(f"  {label}")
                print(f"{'━' * 60}")

                model = PeftModel.from_pretrained(base, adapter_path)
                model.eval()

                metrics = _evaluate_single(
                    model,
                    processor,
                    tokenized,
                    batch_size,
                    desc=ckpt_name,
                )
                results = {
                    **metrics,
                    "checkpoint": ckpt_name,
                    "step": step,
                    "dataset": str(dataset_path),
                    "split": split,
                    "model": str(model_path),
                    "base_model": _resolve_base_model(base_model),
                }
                _print_results(results)

                dest = output_dir if step is None else output_dir / ckpt_name
                _write_results(results, dest)
                all_results.append(results)

                # Unload adapter weights, keep base for next checkpoint
                base = model.unload()

        else:
            # Full model checkpoints — load each independently
            print("Full-model checkpoints detected; loading each independently.")
            for step, ckpt_path, ckpt_name in targets:
                print(f"\n{'━' * 60}")
                label = "Final model" if step is None else f"Checkpoint: {ckpt_name} (step {step})"
                print(f"  {label}")
                print(f"{'━' * 60}")

                model = Gemma3ForConditionalGeneration.from_pretrained(
                    ckpt_path,
                    torch_dtype=dtype,
                    device_map="auto",
                )
                model.eval()

                metrics = _evaluate_single(
                    model,
                    processor,
                    tokenized,
                    batch_size,
                    desc=ckpt_name,
                )
                results = {
                    **metrics,
                    "checkpoint": ckpt_name,
                    "step": step,
                    "dataset": str(dataset_path),
                    "split": split,
                    "model": str(model_path),
                    "base_model": base_model,
                }
                _print_results(results)

                dest = output_dir if step is None else output_dir / ckpt_name
                _write_results(results, dest)
                all_results.append(results)

                del model
                torch.cuda.empty_cache()

        # Write aggregated checkpoint results
        all_ckpt_path = output_dir / "all_checkpoints.json"
        all_ckpt_path.write_text(json.dumps(all_results, indent=2))
        print(f"\nAll checkpoint results saved to {all_ckpt_path}")

        if os.environ.get("WANDB_API_KEY"):
            _log_wandb(cfg, all_results, tags=["eval", "vision", "checkpoints"])

        # .done marker
        done_marker = output_dir / ".done"
        done_marker.write_text(
            json.dumps(
                {
                    "mode": "checkpoints",
                    "num_checkpoints": len(all_results),
                    "dataset": str(dataset_path),
                    "split": split,
                },
                indent=2,
            )
        )
        print(f"Done marker written: {done_marker}")
        return all_results

    # ── Single model evaluation (default) ────────────────────────────
    model = _load_model(base_model, model_path, dtype)
    metrics = _evaluate_single(model, processor, tokenized, batch_size)

    resolved_base = _resolve_base_model(base_model)
    results = {
        **metrics,
        "dataset": str(dataset_path),
        "split": split,
        "model": str(model_path or base_model),
        "base_model": resolved_base,
    }
    _print_results(results)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_results(results, output_dir)

    if os.environ.get("WANDB_API_KEY"):
        _log_wandb(cfg, [results], tags=["eval", "vision"])

    # .done marker
    done_marker = output_dir / ".done"
    done_marker.write_text(
        json.dumps(
            {
                "mode": "single",
                "dataset": str(dataset_path),
                "split": split,
                "model": str(model_path or base_model),
                "accuracy": results["accuracy"],
                "exact_match": results["exact_match"],
            },
            indent=2,
        )
    )
    print(f"Done marker written: {done_marker}")
    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    _load_dotenv()

    parser = argparse.ArgumentParser(
        description="Evaluate a Gemma 3 vision LoRA adapter on multiple-choice tasks."
    )
    parser.add_argument("config", type=Path, help="Path to the YAML config file")
    args = parser.parse_args()

    if not args.config.exists():
        parser.error(f"Config file not found: {args.config}")

    cfg: DictConfig = OmegaConf.load(args.config)
    print(f"Loaded config: {args.config}")
    print(OmegaConf.to_yaml(cfg))

    evaluate(cfg)
    print("eval_vision.py finished successfully.")


if __name__ == "__main__":
    main()