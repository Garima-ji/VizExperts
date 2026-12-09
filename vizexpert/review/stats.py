"""Override-rate statistics over the latest review of every item (UNSURE excluded).

override rate = overrides / (confirms + overrides): how often operators disagree with a status the
pipeline committed to. UNCERTAIN parts have no committed status: they are "resolved", and the panel
shows what they were resolved to. Audit items (sampled passed parts) give the escape rate: passed
parts an operator labelled as a defect.

Only HUMAN reviews count unless include_simulated=True. Simulated reviews (ground truth written by a
script) demonstrate the review loop; their "override rate" measures the detector against ground truth on
a handful of samples, not operators against the detector, and must not be reported as an override rate.
"""

from __future__ import annotations

import pandas as pd

from vizexpert.review.export import part_class
from vizexpert.review.store import ReviewStore


def sources_for(include_simulated: bool) -> tuple[str, ...]:
    return ("human", "simulated") if include_simulated else ("human",)


def reviewed_frame(store: ReviewStore, include_simulated: bool = False) -> pd.DataFrame:
    df = pd.DataFrame(store.latest_reviews(sources_for(include_simulated)))
    if df.empty:
        return df
    df = df[df["label"] != "UNSURE"].copy()
    df["part_class"] = df["part_name"].map(part_class)
    return df


def _rate_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    g = df.groupby(by)["decision"]
    t = pd.DataFrame({"reviewed": g.size(), "confirmed": g.apply(lambda s: (s == "confirm").sum()),
                      "overridden": g.apply(lambda s: (s == "override").sum()),
                      "resolved (was UNCERTAIN)": g.apply(lambda s: (s == "resolve").sum())})
    judged = t["confirmed"] + t["overridden"]
    t["override rate"] = (t["overridden"] / judged.where(judged > 0)).round(3)
    return t.reset_index()


def override_stats(store: ReviewStore, include_simulated: bool = False) -> dict:
    df = reviewed_frame(store, include_simulated)
    if df.empty:
        return {"n": 0, "n_human": 0, "n_simulated": 0}
    judged = df[df["decision"].isin(["confirm", "override"])]
    audit = df[df["queue_reason"] == "audit"]
    escapes = audit[audit["label"] != "OK"]
    return {
        "n": len(df), "n_human": int((df["source"] == "human").sum()),
        "n_simulated": int((df["source"] == "simulated").sum()),
        "override_rate": round(float((judged["decision"] == "override").mean()), 3) if len(judged) else None,
        "n_judged": len(judged),
        "by_status": _rate_table(df, "pipeline_status"),
        "by_reason": _rate_table(df, "queue_reason"),
        "by_part_class": _rate_table(df, "part_class"),
        "confusion": pd.crosstab(df["pipeline_status"], df["label"]).rename_axis(index="pipeline \\ operator",
                                                                                 columns=None),
        "audit_n": len(audit), "audit_escapes": len(escapes),
        "escape_rate": round(len(escapes) / len(audit), 3) if len(audit) else None,
        "overrides": df[df["decision"] == "override"][["case_name", "image", "stencil", "part_name",
                                                       "pipeline_status", "label", "reviewer", "source", "note"]],
    }
