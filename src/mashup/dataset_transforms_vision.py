"""Dataset transformation functions for vision dataset preprocessing (Gemma-3 VLM).

Each transform function takes a raw HuggingFace dataset row with:
  - image: PIL.Image.Image
  - label: int

And returns a dict with:
  - messages: list of dicts in Gemma-3 processor chat format, but with the
    image placeholder stored as {"type": "image"} (no PIL object) so the
    messages column serialises cleanly to Arrow/disk.  The PIL image is kept
    in the top-level ``image`` column; downstream train/eval scripts insert it
    at runtime.
  - label: int  (passed through for reference)
  - label_text: str  (human-readable class name)
  - image: PIL.Image.Image  (passed through; original column preserved)

The stored ``messages`` structure is:
  [
    {"role": "user", "content": [
        {"type": "image"},                         # placeholder — no PIL object
        {"type": "text", "text": "<prompt>"},
    ]},
    {"role": "assistant", "content": "<class name>"},
  ]
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Class-name registry
# ---------------------------------------------------------------------------

#: Maps dataset name to an ordered list of class-name strings.
#: ``None`` means the names must be resolved at runtime from the dataset's
#: ClassLabel feature (sun397).
CLASS_NAMES: dict[str, list[str] | None] = {
    "eurosat": [
        "annual crop land",
        "forest",
        "brushland or shrubland",
        "highway or road",
        "industrial buildings or commercial buildings",
        "pasture land",
        "permanent crop land",
        "residential buildings or homes or apartments",
        "river",
        "lake or sea",
    ],
    "dtd": [
        "banded",
        "blotchy",
        "braided",
        "bubbly",
        "bumpy",
        "chequered",
        "cobwebbed",
        "cracked",
        "crosshatched",
        "crystalline",
        "dotted",
        "fibrous",
        "flecked",
        "freckled",
        "frilly",
        "gauzy",
        "grid",
        "grooved",
        "homogeneous",
        "interlaced",
        "knitted",
        "lacelike",
        "lined",
        "marbled",
        "matted",
        "meshed",
        "paisley",
        "perforated",
        "pitted",
        "pleated",
        "polka-dotted",
        "porous",
        "potholed",
        "scaly",
        "smeared",
        "spiralled",
        "sprinkled",
        "stained",
        "stratified",
        "striped",
        "studded",
        "swirly",
        "veined",
        "waffled",
        "woven",
        "wrinkled",
        "zigzagged",
    ],
    "gtsrb": [
        "red and white circle 20 kph speed limit",
        "red and white circle 30 kph speed limit",
        "red and white circle 50 kph speed limit",
        "red and white circle 60 kph speed limit",
        "red and white circle 70 kph speed limit",
        "red and white circle 80 kph speed limit",
        "end of speed limit",
        "red and white circle 100 kph speed limit",
        "red and white circle 120 kph speed limit",
        "no overtaking",
        "no overtaking for vehicles over 3.5 metric tons",
        "right of way at intersection",
        "priority road",
        "yield",
        "stop",
        "no vehicles",
        "vehicles over 3.5 metric tons prohibited",
        "no entry",
        "general caution",
        "dangerous curve left",
        "dangerous curve right",
        "double curve",
        "bumpy road",
        "slippery road",
        "road narrows on the right",
        "road work",
        "traffic signals",
        "pedestrians",
        "children crossing",
        "bicycles crossing",
        "beware of ice and snow",
        "wild animals crossing",
        "end speed and passing limits",
        "turn right ahead",
        "turn left ahead",
        "ahead only",
        "go straight or right",
        "go straight or left",
        "keep right",
        "keep left",
        "roundabout mandatory",
        "end of no overtaking",
        "end of no overtaking for vehicles over 3.5 metric tons",
    ],
    # Resolved at runtime via dataset.features["label"].names
    "sun397": None,
    "svhn": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
}

# ---------------------------------------------------------------------------
# Shared prompt text
# ---------------------------------------------------------------------------

_PROMPT = "What is shown in this image? Answer with the category name only."


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------


def _make_messages(label: int, label_text: str) -> dict:
    """Build the serialisable output dict for a single sample.

    The user content list holds an image *placeholder* dict (``{"type":
    "image"}``) rather than a PIL object so that the column can be stored in
    Arrow format.  Downstream scripts re-insert the actual PIL image at load
    time.

    Args:
        label: Integer class index.
        label_text: Human-readable class name used as the assistant reply.

    Returns:
        Dict with ``messages``, ``label``, and ``label_text`` keys.
        (The caller is responsible for forwarding the ``image`` key.)
    """
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},  # PIL image injected at runtime
                {"type": "text", "text": _PROMPT},
            ],
        },
        {
            "role": "assistant",
            "content": label_text,
        },
    ]
    return {
        "messages": messages,
        "label": label,
        "label_text": label_text,
    }


# ---------------------------------------------------------------------------
# Per-dataset transform functions
# ---------------------------------------------------------------------------


def eurosat_to_messages(sample: dict) -> dict:
    """Transform a tanganke/eurosat sample into VLM messages format.

    Args:
        sample: HF dataset row with ``image`` (PIL) and ``label`` (int 0-9).

    Returns:
        Dict with ``messages``, ``label``, ``label_text``, and ``image``.
    """
    label: int = sample["label"]
    _eurosat_names = CLASS_NAMES["eurosat"]
    assert _eurosat_names is not None
    label_text: str = _eurosat_names[label]
    result = _make_messages(label, label_text)
    result["image"] = sample["image"]
    return result


def dtd_to_messages(sample: dict) -> dict:
    """Transform a tanganke/dtd sample into VLM messages format.

    Args:
        sample: HF dataset row with ``image`` (PIL) and ``label`` (int 0-46).

    Returns:
        Dict with ``messages``, ``label``, ``label_text``, and ``image``.
    """
    label: int = sample["label"]
    _dtd_names = CLASS_NAMES["dtd"]
    assert _dtd_names is not None
    label_text: str = _dtd_names[label]
    result = _make_messages(label, label_text)
    result["image"] = sample["image"]
    return result


def gtsrb_to_messages(sample: dict) -> dict:
    """Transform a tanganke/gtsrb sample into VLM messages format.

    Args:
        sample: HF dataset row with ``image`` (PIL) and ``label`` (int 0-42).

    Returns:
        Dict with ``messages``, ``label``, ``label_text``, and ``image``.
    """
    label: int = sample["label"]
    _gtsrb_names = CLASS_NAMES["gtsrb"]
    assert _gtsrb_names is not None
    label_text: str = _gtsrb_names[label]
    result = _make_messages(label, label_text)
    result["image"] = sample["image"]
    return result


def sun397_to_messages(sample: dict, class_names: list[str]) -> dict:
    """Transform a tanganke/sun397 sample into VLM messages format.

    Unlike the other datasets, sun397 has 397 classes whose names are only
    available from the dataset's ``ClassLabel`` feature at runtime.  Pass
    ``class_names`` (obtained via ``dataset.features["label"].names``) so
    this function can resolve the integer label to a string.

    Args:
        sample: HF dataset row with ``image`` (PIL) and ``label`` (int).
        class_names: Ordered list of class-name strings from the dataset
            feature, e.g. ``ds.features["label"].names``.

    Returns:
        Dict with ``messages``, ``label``, ``label_text``, and ``image``.
    """
    label: int = sample["label"]
    label_text: str = class_names[label]
    result = _make_messages(label, label_text)
    result["image"] = sample["image"]
    return result


def svhn_to_messages(sample: dict) -> dict:
    """Transform a ufldl-stanford/svhn (cropped_digits) sample into VLM messages format.

    Args:
        sample: HF dataset row with ``image`` (PIL) and ``label`` (int 0-9).

    Returns:
        Dict with ``messages``, ``label``, ``label_text``, and ``image``.
    """
    label: int = sample["label"]
    _svhn_names = CLASS_NAMES["svhn"]
    assert _svhn_names is not None
    label_text: str = _svhn_names[label]
    result = _make_messages(label, label_text)
    result["image"] = sample["image"]
    return result