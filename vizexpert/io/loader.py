"""Read CAD/real images, decode the part-label mask and parse the parts JSON."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


class MaskFormatError(ValueError):
    """The mask file does not follow the red-channel label convention."""


class PartsJsonError(ValueError):
    """The parts JSON cannot be matched to the mask or is malformed."""


@dataclass(frozen=True)
class PartEntry:
    stencil: int
    name: str
    node_id: int = 0


@dataclass
class CaseData:
    name: str
    cad_bgr: np.ndarray
    cad_alpha: np.ndarray | None
    labels: np.ndarray                     # HxW uint8, 0 = background
    parts: list[PartEntry]
    json_key: str
    paths: dict = field(default_factory=dict)


def read_image(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (BGR uint8 image, alpha channel or None)."""
    path = Path(path)
    # np.fromfile + imdecode handles non-ASCII Windows paths, unlike cv2.imread.
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), None
    if img.shape[2] == 4:
        return np.ascontiguousarray(img[:, :, :3]), img[:, :, 3]
    return img, None


def load_mask(path: str | Path, strict_channels: bool = True) -> np.ndarray:
    """Decode a label mask: StencilValue is stored in the RED channel, 0 = background."""
    path = Path(path)
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read mask: {path}")
    if img.ndim == 2:
        return img.astype(np.uint8)                       # already single-channel labels
    if img.dtype != np.uint8:
        raise MaskFormatError(f"Expected 8-bit mask, got {img.dtype}: {path}")
    blue, green, red = img[:, :, 0], img[:, :, 1], img[:, :, 2]   # OpenCV order is BGR(A)
    if strict_channels:
        bad = int(np.count_nonzero(blue) + np.count_nonzero(green))
        if bad:
            raise MaskFormatError(
                f"{path.name}: {bad} non-zero green/blue values; expected labels in the red channel only")
    return np.ascontiguousarray(red)


def resolve_json_key(data: dict, mask_filename: str) -> str:
    """Pick the JSON entry for a mask.

    Rule: the key equal to the mask file name; otherwise the only key; otherwise error.
    (Case 2 stores its parts under "0000_00.bmp" although the mask is "Mask_00_00.bmp".)
    """
    if not isinstance(data, dict) or not data:
        raise PartsJsonError("Parts JSON must be a non-empty object")
    if mask_filename in data:
        return mask_filename
    lower = {k.lower(): k for k in data}
    if mask_filename.lower() in lower:
        return lower[mask_filename.lower()]
    if len(data) == 1:
        return next(iter(data))
    raise PartsJsonError(
        f"No key matches mask '{mask_filename}' and the JSON has {len(data)} keys: {sorted(data)}")


def load_parts_json(path: str | Path, mask_filename: str) -> tuple[list[PartEntry], str]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    key = resolve_json_key(data, mask_filename)
    entries = data[key]
    if not isinstance(entries, list):
        raise PartsJsonError(f"Entry '{key}' must be a list of parts")
    parts: list[PartEntry] = []
    seen: set[int] = set()
    for i, e in enumerate(entries):
        try:
            stencil, name = int(e["StencilValue"]), str(e["Name"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PartsJsonError(f"Part #{i} in '{key}' lacks a valid StencilValue/Name") from exc
        if not 1 <= stencil <= 255:
            raise PartsJsonError(f"Part '{name}': StencilValue {stencil} outside 1..255")
        if stencil in seen:
            raise PartsJsonError(f"Duplicate StencilValue {stencil} in '{key}'")
        seen.add(stencil)
        parts.append(PartEntry(stencil=stencil, name=name, node_id=int(e.get("NodeId", 0))))
    return parts, key


def load_case(cfg: dict) -> CaseData:
    """Load CAD render, mask and parts list for a case config (see vizexpert.config)."""
    d = cfg["data"]
    cad_bgr, cad_alpha = read_image(d["cad"])
    labels = load_mask(d["mask"], strict_channels=cfg.get("mask", {}).get("strict_channels", True))
    if labels.shape != cad_bgr.shape[:2]:
        raise MaskFormatError(f"Mask {labels.shape} and CAD {cad_bgr.shape[:2]} sizes differ")
    parts, key = load_parts_json(d["parts_json"], Path(d["mask"]).name)
    return CaseData(
        name=cfg.get("case_name", Path(d["root"]).name),
        cad_bgr=cad_bgr, cad_alpha=cad_alpha, labels=labels, parts=parts, json_key=key,
        paths={k: d[k] for k in ("cad", "mask", "parts_json")},
    )
