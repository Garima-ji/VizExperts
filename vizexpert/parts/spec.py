"""Per-part mask regions and the visibility rule.

A part is verifiable from this view if its largest connected mask component has
    area >= max(min_visible_px, min_visible_frac * assembly_area)
where assembly_area is the number of non-zero mask pixels. Only that largest
component is kept as the part's region; scattered boundary fragments are dropped.

Run as a script to print the visibility table:
    python -m vizexpert.parts.spec --config configs/case1.yaml
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from vizexpert.io.loader import PartEntry


@dataclass
class PartSpec:
    stencil: int
    name: str
    total_px: int                      # all mask pixels with this label
    n_components: int                  # connected pieces (fragments included)
    largest_cc_px: int
    visible: bool
    threshold_px: float
    bbox: tuple[int, int, int, int] | None = None     # x, y, w, h of the largest component
    centroid: tuple[float, float] | None = None       # x, y (CAD image coordinates)
    mask: np.ndarray | None = None                    # bool, bbox-sized crop of the largest component

    @property
    def eq_diameter(self) -> float:
        """Diameter of a circle with the same area as the largest component."""
        return float(np.sqrt(4.0 * self.largest_cc_px / np.pi))

    @property
    def status(self) -> str:
        return "VERIFY" if self.visible else "NOT_VISIBLE"

    def full_mask(self, shape: tuple[int, int]) -> np.ndarray:
        """The largest component as a full-size bool mask."""
        out = np.zeros(shape, dtype=bool)
        if self.mask is not None and self.bbox is not None:
            x, y, w, h = self.bbox
            out[y:y + h, x:x + w] = self.mask
        return out


@dataclass
class VisibilityResult:
    parts: list[PartSpec]
    assembly_area: int
    threshold_px: float
    unknown_labels: dict[int, int]     # labels in the mask that the JSON does not list -> pixel count

    @property
    def visible(self) -> list[PartSpec]:
        return [p for p in self.parts if p.visible]

    def table(self) -> pd.DataFrame:
        rows = [{
            "stencil": p.stencil, "name": p.name, "total_px": p.total_px,
            "fragments": p.n_components, "largest_cc_px": p.largest_cc_px,
            "pct_of_assembly": round(100.0 * p.largest_cc_px / max(self.assembly_area, 1), 3),
            "eq_diam_px": round(p.eq_diameter, 1) if p.largest_cc_px else 0.0,
            "decision": p.status,
        } for p in self.parts]
        return pd.DataFrame(rows).sort_values(["decision", "largest_cc_px"], ascending=[False, False],
                                              ignore_index=True)


def visibility_threshold(assembly_area: int, vis_cfg: dict) -> float:
    return max(float(vis_cfg.get("min_visible_px", 2000)),
               float(vis_cfg.get("min_visible_frac", 0.0)) * assembly_area)


def compute_part_specs(labels: np.ndarray, parts: list[PartEntry], vis_cfg: dict) -> VisibilityResult:
    connectivity = int(vis_cfg.get("connectivity", 8))
    counts = np.bincount(labels.ravel(), minlength=256)
    assembly_area = int(counts[1:].sum())
    threshold = visibility_threshold(assembly_area, vis_cfg)

    specs: list[PartSpec] = []
    for part in parts:
        v = part.stencil
        total = int(counts[v])
        if total == 0:
            specs.append(PartSpec(v, part.name, 0, 0, 0, False, threshold))
            continue
        ys, xs = np.nonzero(labels == v)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        region = (labels[y0:y1, x0:x1] == v).astype(np.uint8)
        n, cc, stats, cents = cv2.connectedComponentsWithStats(region, connectivity=connectivity)
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        bx, by, bw, bh, area = (int(s) for s in stats[best])
        spec = PartSpec(
            stencil=v, name=part.name, total_px=total, n_components=n - 1,
            largest_cc_px=area, visible=area >= threshold, threshold_px=threshold,
            bbox=(int(x0) + bx, int(y0) + by, bw, bh),
            centroid=(float(x0 + cents[best][0]), float(y0 + cents[best][1])),
            mask=(cc[by:by + bh, bx:bx + bw] == best),
        )
        specs.append(spec)

    listed = {p.stencil for p in parts}
    unknown = {int(v): int(counts[v]) for v in np.nonzero(counts)[0] if v != 0 and v not in listed}
    return VisibilityResult(specs, assembly_area, threshold, unknown)


def render_preview(labels: np.ndarray, result: VisibilityResult, max_width: int = 1400) -> np.ndarray:
    """Colour-coded label image: verifiable parts in colour with stencil numbers,
    NOT_VISIBLE fragments in grey."""
    rng = np.random.default_rng(7)
    lut = np.zeros((256, 3), dtype=np.uint8)
    lut[1:] = rng.integers(60, 255, size=(255, 3), dtype=np.uint8)
    for p in result.parts:
        if not p.visible:
            lut[p.stencil] = (90, 90, 90)
    img = lut[labels]
    for p in result.visible:                       # draw on full-res so outlines are exact
        x, y, w, h = p.bbox
        sub = np.ascontiguousarray(img[y:y + h, x:x + w])
        cnts, _ = cv2.findContours(p.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(sub, cnts, -1, (255, 255, 255), max(2, labels.shape[1] // 800))
        img[y:y + h, x:x + w] = sub
    scale = min(1.0, max_width / labels.shape[1])
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for p in result.visible:
        cx, cy = int(p.centroid[0] * scale), int(p.centroid[1] * scale)
        for color, thick in (((0, 0, 0), 4), ((255, 255, 255), 1)):
            cv2.putText(img, str(p.stencil), (cx - 10, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thick,
                        cv2.LINE_AA)
    return img


def main(argv: list[str] | None = None) -> int:
    from vizexpert.config import load_config
    from vizexpert.io.loader import load_case

    ap = argparse.ArgumentParser(description="Print the per-part visibility table for a case.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--preview", help="write a colour-coded visibility preview PNG to this path")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    case = load_case(cfg)
    res = compute_part_specs(case.labels, case.parts, cfg["visibility"])

    print(f"Case: {case.name}   mask: {case.labels.shape[1]}x{case.labels.shape[0]}   JSON key: '{case.json_key}'")
    print(f"Assembly area: {res.assembly_area:,} px   visibility threshold: {res.threshold_px:,.0f} px "
          f"({100 * res.threshold_px / res.assembly_area:.3f}% of assembly)")
    print(f"Verifiable: {len(res.visible)}   NOT_VISIBLE: {len(res.parts) - len(res.visible)}   "
          f"(JSON parts: {len(res.parts)})")
    if res.unknown_labels:
        print(f"WARNING: mask labels not in JSON: {res.unknown_labels}")
    with pd.option_context("display.width", 200, "display.max_colwidth", 45):
        print(res.table().to_string(index=False))

    if args.preview:
        out = Path(args.preview)
        out.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", render_preview(case.labels, res))
        buf.tofile(str(out))
        print(f"Preview written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
