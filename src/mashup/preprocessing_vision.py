"""Vision dataset preprocessing: registry, loading, and transformation.

Loads raw vision datasets from HuggingFace, applies Gemma-3 VLM chat-format
transforms from :mod:`mashup.dataset_transforms_vision`, and saves processed
datasets locally.

The stored dataset columns are:
  - ``image``:      PIL.Image.Image  (HF Image feature — serialises fine)
  - ``label``:      int
  - ``label_text``: str
  - ``messages``:   list of dicts with image *placeholder* (no PIL objects),
                    suitable for Arrow serialisation.  Downstream scripts
                    reconstruct the full messages at runtime by inserting
                    ``sample["image"]`` into the placeholder slot.
"""

import shutil
import warnings
from pathlib import Path

from datasets import DatasetDict, load_dataset

from mashup.dataset_transforms_vision import (
    CLASS_NAMES,
    dtd_to_messages,
    eurosat_to_messages,
    gtsrb_to_messages,
    sun397_to_messages,
    svhn_to_messages,
)

# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------

#: Only these two splits are meaningful for every dataset in this registry.
#: Robustness-benchmark splits (gaussian_noise, motion_blur, etc.) that some
#: HF repos include are deliberately excluded.
_VALID_SPLITS = {"train", "test"}

DATASETS: dict[str, dict] = {
    "eurosat": {
        "hf_path": "tanganke/eurosat",
        "kwargs": {},
    },
    "dtd": {
        "hf_path": "tanganke/dtd",
        "kwargs": {},
    },
    "gtsrb": {
        "hf_path": "tanganke/gtsrb",
        "kwargs": {},
    },
    "sun397": {
        "hf_path": "tanganke/sun397",
        "kwargs": {},
    },
    "svhn": {
        "hf_path": "ufldl-stanford/svhn",
        "kwargs": {"name": "cropped_digits"},
    },
}

# Map dataset name -> base transform function (sun397 handled specially below)
_TRANSFORM_FN = {
    "eurosat": eurosat_to_messages,
    "dtd":     dtd_to_messages,
    "gtsrb":   gtsrb_to_messages,
    "svhn":    svhn_to_messages,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_transform(dataset_name: str, ds_dict: DatasetDict):
    """Return the transform callable to use for *dataset_name*.

    For sun397 the class names are resolved from the dataset's ClassLabel
    feature and baked into a lambda closure so the caller can pass a plain
    single-argument function to ``Dataset.map``.

    Args:
        dataset_name: Key into :data:`DATASETS`.
        ds_dict: Already-loaded ``DatasetDict`` (needed to read feature names).

    Returns:
        A callable ``(sample) -> dict`` suitable for ``Dataset.map``.
    """
    if dataset_name == "sun397":
        # Prefer train split for feature introspection; fall back to first
        # available split.
        ref_split = "train" if "train" in ds_dict else next(iter(ds_dict))
        class_names: list[str] = ds_dict[ref_split].features["label"].names
        # Store resolved names back into CLASS_NAMES so callers can inspect them.
        CLASS_NAMES["sun397"] = class_names
        return lambda sample: sun397_to_messages(sample, class_names)

    return _TRANSFORM_FN[dataset_name]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def preprocess_dataset(
    dataset_name: str,
    output_dir: Path,
    splits: list[str] | None = None,
) -> None:
    """Load, preprocess, and save a single vision dataset.

    Filters the available splits to ``train`` and ``test`` only (ignoring
    robustness-benchmark splits).  If *splits* is provided, the intersection
    with ``{train, test}`` is used.

    Args:
        dataset_name: Key into :data:`DATASETS`.
        output_dir:   Root directory for processed datasets.
        splits:       Explicit split names to process.  ``None`` means all
                      valid (train/test) splits that are available.
    """
    if dataset_name not in DATASETS:
        raise ValueError(
            f"Unknown dataset: {dataset_name!r}. "
            f"Available: {list(DATASETS.keys())}"
        )

    config = DATASETS[dataset_name]
    output_path = output_dir / dataset_name

    print(f"\n{'=' * 60}")
    print(f"Processing: {dataset_name}")
    print(f"HuggingFace path: {config['hf_path']}")
    print(f"Output path: {output_path}")
    print(f"{'=' * 60}\n")

    print("Loading dataset from HuggingFace...")
    ds_dict = load_dataset(config["hf_path"], **config["kwargs"])
    available_splits = list(ds_dict.keys())
    print(f"Available splits: {available_splits}")

    # Restrict to train/test; optionally further filter by caller's *splits*.
    candidate_splits = [s for s in available_splits if s in _VALID_SPLITS]
    if splits:
        requested = set(splits)
        missing = requested - set(candidate_splits)
        if missing:
            warnings.warn(
                f"Splits {missing} not found or not in {{train, test}}, "
                "skipping them",
                stacklevel=2,
            )
        candidate_splits = [s for s in candidate_splits if s in requested]

    if not candidate_splits:
        raise ValueError(
            f"No valid train/test splits to process for {dataset_name!r}"
        )

    print(f"Splits to process: {candidate_splits}")

    # Resolve the transform (handles sun397 class-name lookup).
    transform_fn = _resolve_transform(dataset_name, ds_dict)

    processed: dict = {}
    for split_name in candidate_splits:
        ds = ds_dict[split_name]
        print(f"\nProcessing split '{split_name}' ({len(ds)} examples)...")

        # Map the transform.  We remove no columns here — the transform
        # function returns all required keys (messages, label, label_text,
        # image) and HF dataset.map merges them with existing columns.
        # Passing remove_columns=[] explicitly keeps the original image column.
        ds_processed = ds.map(
            transform_fn,
            remove_columns=[],
            desc=f"Processing {dataset_name}/{split_name}",
        )

        # Sanity-check that the expected columns are present.
        for col in ("messages", "label", "label_text", "image"):
            if col not in ds_processed.column_names:
                raise ValueError(
                    f"Transform did not produce expected column {col!r} "
                    f"for {dataset_name}/{split_name}"
                )

        processed[split_name] = ds_processed

    # Print an example from the first processed split.
    first_split = next(iter(processed))
    example = processed[first_split][0]
    print(f"\nExample processed row (from '{first_split}'):")
    print(f"  label:      {example['label']}")
    print(f"  label_text: {example['label_text']!r}")
    print(f"  messages:   {example['messages']}")
    print(f"  image type: {type(example['image'])}")

    # Persist as DatasetDict (wipe stale output directory first).
    print(f"\nSaving processed dataset to {output_path}")
    if output_path.exists():
        shutil.rmtree(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    DatasetDict(processed).save_to_disk(str(output_path))

    print(f"✓ Successfully processed {dataset_name}")
    for split_name, ds in processed.items():
        print(f"  - {split_name}: {len(ds)} examples, columns: {ds.column_names}")
    print(f"  - Saved to: {output_path}\n")


def preprocess_all(output_dir: Path, splits: list[str] | None = None) -> None:
    """Preprocess all configured vision datasets.

    Args:
        output_dir: Root directory for processed datasets.
        splits:     Splits to process (default: all available train/test splits).
    """
    print(f"Preprocessing all {len(DATASETS)} vision datasets...")

    for dataset_name in DATASETS:
        try:
            preprocess_dataset(dataset_name, output_dir, splits=splits)
        except Exception as e:
            print(f"✗ Failed to process {dataset_name}: {e}")
            continue

    print("\n" + "=" * 60)
    print("Vision preprocessing complete!")
    print(f"Processed datasets saved to: {output_dir}")
    print("=" * 60)