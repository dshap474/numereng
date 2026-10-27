"""Upgrade Unity summaries from saved per-date scores without rescoring predictions.

USAGE: upgrade_unity_summaries(run_dir, manifest_path) via store materialize-viz-artifacts.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from numereng.features.scoring.unity import summarize_unity_scores
from numereng.features.training.errors import TrainingDataError

# --------------------------------------------------------------------------- #
# Idempotent summary upgrade
# --------------------------------------------------------------------------- #


def upgrade_unity_summaries(run_dir: Path, manifest_path: Path) -> bool:
    """Preserve scoring provenance, full-history values and the original artifacts."""
    scoring = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("scoring_contract") != "classic-unity-v1":
        return False
    if manifest.get("summary_windows_version") == 1 and manifest.get("contribution_folds_version") == 1:
        return False
    series = pd.read_parquet(scoring / "run_metric_series.parquet")
    series = series.loc[series["series_type"] == "per_era"]
    frames = {str(key): rows.set_index("era")[["value"]] for key, rows in series.groupby("metric_key", sort=False)}
    if not {"ncorr", "neutral_benchmark_contribution"}.issubset(frames):
        raise TrainingDataError("unity_summary_upgrade_missing_series")
    summaries = summarize_unity_scores(frames)
    metrics_path = run_dir / "metrics.json"
    summary_path = scoring / "post_training_core_summary.parquet"
    metrics = json.loads(metrics_path.read_text())
    summary = pd.read_parquet(summary_path)
    if len(summary) != 1:
        raise TrainingDataError("unity_summary_upgrade_requires_one_prediction")
    for key, frame in summaries.items():
        stats = frame.iloc[0].to_dict()
        # Full-history scores are immutable; add only their date count.
        additions = stats if key.endswith("_last_200_dates") else {"n_dates": stats["n_dates"]}
        metrics.setdefault(key, {}).update(additions)
        for stat, value in additions.items():
            summary[f"{key}_{stat}"] = value
    fold_frames: dict[Path, pd.DataFrame] = {}
    fold_path = scoring / "post_fold_per_era.parquet"
    snapshots_path = scoring / "post_fold_snapshots.parquet"
    if fold_path.is_file() and snapshots_path.is_file():
        per_fold = pd.read_parquet(fold_path)
        snapshots = pd.read_parquet(snapshots_path)
        for key in ("neutral_benchmark_contribution", "nmmc"):
            if key not in frames:
                continue
            per_fold[key] = per_fold["era"].map(frames[key]["value"])
            means = per_fold.groupby("cv_fold")[key].mean()
            snapshots[f"{key}_fold_mean"] = snapshots["cv_fold"].map(means)
        fold_frames = {fold_path: per_fold, snapshots_path: snapshots}
    manifest["summary_windows_version"] = 1
    manifest["contribution_folds_version"] = 1
    manifest["summary_windows"] = {
        "full": "all eligible scored dates in this evaluation partition",
        "last_200_dates": "latest 200 eligible dates; unavailable with fewer than 200",
    }
    # Same-filesystem staging, retained originals, and a manifest marker written last
    # make an interrupted upgrade safely repeatable.
    backup = scoring / "before_summary_windows_v1"
    backup.mkdir(exist_ok=True)
    for path in (metrics_path, summary_path, *fold_frames, manifest_path):
        if not (backup / path.name).exists():
            shutil.copy2(path, backup / path.name)
    with tempfile.TemporaryDirectory(prefix=".summary-upgrade-", dir=scoring) as temp:
        staging = Path(temp)
        (staging / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        summary.to_parquet(staging / summary_path.name, index=False)
        for path, frame in fold_frames.items():
            frame.to_parquet(staging / path.name, index=False)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        for path in (metrics_path, summary_path, *fold_frames, manifest_path):
            (staging / path.name).replace(path)
    return True
