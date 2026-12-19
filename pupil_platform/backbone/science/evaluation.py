"""Held-out landmark error.

DeepLabCut's reported "RMSE" is the mean Euclidean distance between predicted and labelled
points (not a root-mean-square). Both are returned under explicit names so tables never
mix them up.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def landmark_errors(truth: pd.DataFrame, pred: pd.DataFrame, pcutoff: float | None = None) -> pd.DataFrame:
    """Per (image, landmark) Euclidean error in px.

    truth: image_id, landmark, x, y. pred: image_id, landmark, x, y, likelihood.
    """

    m = truth.merge(pred, on=["image_id", "landmark"], suffixes=("_true", "_pred"))
    m["error_px"] = np.hypot(m["x_true"] - m["x_pred"], m["y_true"] - m["y_pred"])
    m["above_pcutoff"] = True if pcutoff is None or "likelihood" not in m else m["likelihood"] >= pcutoff
    return m[["image_id", "landmark", "error_px", "above_pcutoff"]].dropna(subset=["error_px"])


def summarise_errors(errors: pd.DataFrame) -> dict:
    def block(e):
        v = e["error_px"].to_numpy()
        if v.size == 0:
            return {"n_points": 0, "mean_euclidean_px": None, "rms_px": None, "median_px": None, "p95_px": None}
        return {
            "n_points": int(v.size),
            "mean_euclidean_px": float(v.mean()),  # what DeepLabCut calls RMSE
            "rms_px": float(np.sqrt(np.mean(v**2))),
            "median_px": float(np.median(v)),
            "p95_px": float(np.percentile(v, 95)),
        }

    return {
        "overall": block(errors),
        "overall_pcutoff": block(errors[errors["above_pcutoff"]]),
        "by_landmark": {lm: block(g) for lm, g in errors.groupby("landmark")},
        "n_images": int(errors["image_id"].nunique()),
        "note": "mean_euclidean_px matches DeepLabCut's 'RMSE'; rms_px is the true root-mean-square.",
    }
