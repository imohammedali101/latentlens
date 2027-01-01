"""Reproducible square occlusion applied identically to every method."""
import json

from src import config


def load_mask_spec():
    return json.loads((config.ROOT / "configs" / "masks.json").read_text())


def apply_mask(images, spec):
    top, left, size = spec["top"], spec["left"], spec["size"]
    out = images.clone()
    out[..., top : top + size, left : left + size] = spec["fill"]
    return out


def covered_fraction(images, spec):
    """Per image (N,1,H,W): the share of its non-zero pixels that the mask hides. Blank images give 0."""
    total = (images > 0).flatten(1).sum(1)
    hidden = total - (apply_mask(images, spec | {"fill": 0.0}) > 0).flatten(1).sum(1)
    return hidden.double() / total.clamp(min=1)
