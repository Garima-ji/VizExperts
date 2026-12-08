"""JSON schema of report.json and a small validator.

The validator supports the subset of JSON Schema used here (type, required, properties,
additionalProperties: false, items, enum, minimum, maximum), so the core install needs no
extra package. If `jsonschema` is installed, `validate` also runs it.
"""

from __future__ import annotations

SCHEMA_VERSION = "1.0"

STATUSES = ["OK", "PRESENT", "MISSING", "ANOMALY", "UNCERTAIN", "SHIFTED", "WRONG_SIZE", "NOT_VISIBLE",
            "NOT_CHECKED"]
PRESENCE = ["PRESENT", "MISSING", "ANOMALY", "UNCERTAIN", "NOT_VISIBLE", "NOT_CHECKED"]
LOCATION = ["OK", "SHIFTED", "WRONG_SIZE", "UNCERTAIN", "NOT_ASSESSED", None]

NUM = ["number", "null"]
STR = ["string", "null"]


def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": list(props) if required is None else required,
            "additionalProperties": False}


PART = _obj({
    "stencil": {"type": "integer", "minimum": 1, "maximum": 255},
    "name": {"type": "string"},
    "visible": {"type": "boolean"},
    "largest_cc_px": {"type": "integer", "minimum": 0},
    "symmetry": {"type": "string"},
    "front_face": {"type": "boolean"},
    "status": {"type": "string", "enum": STATUSES},
    "presence_status": {"type": "string", "enum": PRESENCE},
    "location_status": {"type": STR, "enum": LOCATION},
    "status_cad_only": {"type": STR, "enum": STATUSES + [None]},
    "label": {"type": "string"},
    "reason": {"type": "string"},
    "location_reason": {"type": "string"},
    "rests_on": {"type": ["integer", "null"]},
    "expected_bbox": {"type": ["array", "null"], "items": {"type": "integer"}},
    "signals": _obj({
        "emptiness": {"type": NUM}, "hole": {"type": ["boolean", "null"]}, "cad_match": {"type": NUM},
        "score_dino": {"type": NUM}, "score_dino_vs_cad": {"type": NUM}, "score_ref": {"type": NUM},
        "fused": {"type": NUM},
    }),
    "location": _obj({
        "dx": {"type": NUM}, "dy": {"type": NUM}, "raw_dx": {"type": NUM}, "raw_dy": {"type": NUM},
        "shift_px": {"type": NUM}, "shift_mm": {"type": NUM}, "shift_threshold_px": {"type": NUM},
        "shift_reliable": {"type": "boolean"}, "scale": {"type": NUM}, "size_tolerance": {"type": NUM},
        "angle_err_deg": {"type": NUM}, "match_conf": {"type": NUM}, "d_eq_px": {"type": NUM},
    }),
})

REPORT = _obj({
    "schema_version": {"type": "string", "enum": [SCHEMA_VERSION]},
    "metadata": _obj({
        "tool": {"type": "string"}, "created": {"type": "string"}, "case_name": {"type": "string"},
        "image": {"type": "string"}, "image_size": {"type": "array", "items": {"type": "integer"}},
        "cad": {"type": "string"}, "mask": {"type": "string"}, "parts_json": {"type": "string"},
        "json_key": {"type": "string"}, "reference": {"type": STR}, "mode": {"type": "string",
                                                                             "enum": ["cad_only", "with_reference"]},
        "s2_dinov2": {"type": "boolean"},
        "runtime_s": {"type": "object"},
    }),
    "config": {"type": "object"},
    "registration": _obj({
        "gate": {"type": "string", "enum": ["PASS", "WARN", "REGISTRATION_FAILED"]},
        "method": {"type": "string"}, "edge_rmse_px": {"type": NUM}, "edge_coverage": {"type": NUM},
        "n_matches": {"type": "integer"}, "n_inliers": {"type": "integer"}, "inlier_rmse_px": {"type": NUM},
        "messages": {"type": "array", "items": {"type": "string"}},
        "H": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
        "seconds": {"type": "number"}, "from_cache": {"type": "boolean"},
    }),
    "scale": _obj({
        "mm_per_px": {"type": NUM}, "approximate": {"type": "boolean", "enum": [True]}, "note": {"type": "string"},
        "across_flats_mm": {"type": NUM}, "reference_stencils": {"type": "array", "items": {"type": "integer"}},
        "measured_across_flats_px": {"type": "object"},
    }),
    "parallax": _obj({
        "model": {"type": "string"}, "params": {"type": "array", "items": {"type": "number"}},
        "fitted_on": {"type": "array", "items": {"type": "integer"}},
    }),
    "summary": _obj({
        "verdict": {"type": "string", "enum": ["ALL_OK", "DEFECTS_FOUND", "REVIEW", "REGISTRATION_FAILED"]},
        "counts": {"type": "object"}, "n_parts": {"type": "integer"}, "n_checked": {"type": "integer"},
        "defects": {"type": "array", "items": {"type": "string"}},
        "review": {"type": "array", "items": {"type": "string"}},
    }),
    "parts": {"type": "array", "items": PART},
})

_PY = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def _is(v, t: str) -> bool:
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    return isinstance(v, _PY[t])


def errors(doc, schema: dict = REPORT, path: str = "$") -> list[str]:
    out = []
    t = schema.get("type")
    if t is not None:
        ts = t if isinstance(t, list) else [t]
        if not any(_is(doc, x) for x in ts):
            return [f"{path}: expected {t}, got {type(doc).__name__}"]
    if "enum" in schema and doc not in schema["enum"]:
        out.append(f"{path}: {doc!r} not in {schema['enum']}")
    if isinstance(doc, (int, float)) and not isinstance(doc, bool):
        if "minimum" in schema and doc < schema["minimum"]:
            out.append(f"{path}: {doc} < {schema['minimum']}")
        if "maximum" in schema and doc > schema["maximum"]:
            out.append(f"{path}: {doc} > {schema['maximum']}")
    if isinstance(doc, dict) and "properties" in schema:
        for k in schema.get("required", []):
            if k not in doc:
                out.append(f"{path}: missing '{k}'")
        for k, v in doc.items():
            if k in schema["properties"]:
                out += errors(v, schema["properties"][k], f"{path}.{k}")
            elif schema.get("additionalProperties") is False:
                out.append(f"{path}: unexpected '{k}'")
    if isinstance(doc, list) and "items" in schema:
        for i, v in enumerate(doc):
            out += errors(v, schema["items"], f"{path}[{i}]")
    return out


def validate(doc: dict) -> None:
    """Raise ValueError listing every schema violation."""
    errs = errors(doc)
    if errs:
        raise ValueError("report.json does not match its schema:\n  " + "\n  ".join(errs[:30]))
    try:
        import jsonschema
    except ImportError:
        return
    jsonschema.validate(doc, REPORT)
