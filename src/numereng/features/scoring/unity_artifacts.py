"""Adapt Unity metrics to canonical scoring artifacts without legacy aliases.

Each call owns one pinned snapshot of its sources (unity_sources): the population check, scoring (an explicit
one-shot loan of this request), fold extraction and the optional neutralization receipt read the same bytes, through
the absolute spellings frozen at entry. A saved run's receipt is the record its own manifest names
(`request.predictions_record`), consumed as named (never a guessed sibling), pinned under its logical name and the file
that name reached at the decision, and required to be the very bytes read at that decision; its recorded predictions
digest is the one that selected the receipt, and the scored predictions image must carry it before anything is
scored. Without a named record (a direct call) the sibling `<predictions>.neutralization.json` is the receipt when it
exists at entry (one created later is not consumed). Either is pinned, read and hashed from its descriptor, then
re-hashed with the scored sources. Everything is verified after the result is built, as the last step before it is
returned. Classic FNC is never a Unity stage.

USAGE: run_unity_scoring(request=request)
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as _pc_mod
import pyarrow.parquet as pq

from numereng.config.datasets import UNITY_PRIMARY_METRIC, scoring_contract
from numereng.features.scoring import unity
from numereng.features.scoring.artifacts import executed_canonical_stages
from numereng.features.scoring.models import (
    ResolvedScoringPolicy,
    RunScoringRequest,
    RunScoringResult,
    ScoringArtifactBundle,
)
from numereng.features.scoring.unity import UNITY_TARGET, score_unity_predictions
from numereng.features.scoring.unity_sources import (
    IDENTITY_ERRNOS,
    PinnedReader,
    SourceScope,
    anchored,
    lend,
    parquet_source,
    pin_alias,
    request_scope,
)
from numereng.features.training.errors import TrainingDataError, TrainingError

# --------------------------------------------------------------------------- #
# Canonical artifact adapter
# --------------------------------------------------------------------------- #


_pc: Any = cast(Any, _pc_mod)


def scored_date_folds(predictions_path: Path, frames: dict[str, pd.DataFrame]) -> pd.DataFrame | None:
    """One non-null cv_fold per scored date, checked on every row before reducing to one row per date; rows on
    unscored (holdout, gap or immature) dates never influence it."""
    parquet = pq.ParquetFile(parquet_source(predictions_path))
    schema = parquet.schema_arrow
    if "cv_fold" not in schema.names:
        return None
    scored = {era for key, frame in frames.items() if key != "neutral_churn" for era in frame["era"]}
    table = parquet.read(columns=["date", "cv_fold"], use_threads=False)
    date_field_type = table.schema.field("date").type
    cv_field_type = table.schema.field("cv_fold").type
    if (
        (pa.types.is_string(date_field_type) or pa.types.is_large_string(date_field_type))
        and (
            (pa.types.is_integer(cv_field_type) and table.column("cv_fold").null_count == 0)
            or pa.types.is_floating(cv_field_type)
        )
        and scored
    ):
        date_col = table.column("date")
        mask = _pc.is_in(date_col, value_set=pa.array(sorted(scored), type=date_field_type))
        filtered = table.filter(mask)
        n = filtered.num_rows
        if n == 0:
            return filtered.to_pandas().rename(columns={"date": "era"})
        f_dates = filtered.column("date").combine_chunks()
        f_folds = filtered.column("cv_fold").combine_chunks()
        if pa.types.is_floating(cv_field_type):
            is_missing = _pc.or_kleene(_pc.is_null(f_folds), _pc.is_nan(f_folds))
        else:
            is_missing = _pc.is_null(f_folds)
        if bool(_pc.any(is_missing).as_py()):
            missing_dates = f_dates.filter(is_missing)
            raise TrainingDataError(f"unity_date_fold_missing:{_pc.min(missing_dates).as_py()}")
        if n == 1:
            starts = [0]
            run_dates = [f_dates[0].as_py()]
            unique_runs = True
        else:
            neq = _pc.not_equal(f_dates.slice(1), f_dates.slice(0, n - 1)).to_numpy(zero_copy_only=False)
            boundaries = np.flatnonzero(neq) + 1
            starts = [0, *boundaries.tolist()]
            run_dates = [f_dates[idx].as_py() for idx in starts]
            unique_runs = len(run_dates) == len(set(run_dates))
        if unique_runs:
            cv_vals = f_folds.to_numpy(zero_copy_only=False)
            stops = [*starts[1:], n]
            for start, stop in zip(starts, stops, strict=True):
                if stop - start > 1 and not bool(np.all(cv_vals[start:stop] == cv_vals[start])):
                    raise TrainingDataError("unity_date_spans_multiple_folds")
            if b"pandas" not in (table.schema.metadata or {}):
                return pd.DataFrame({"era": run_dates, "cv_fold": cv_vals[starts]})
            return filtered.take(pa.array(starts, type=pa.int64())).to_pandas().rename(columns={"date": "era"})
    folds = table.to_pandas()
    folds = folds.loc[folds["date"].isin(scored)]
    missing = folds.loc[folds["cv_fold"].isna(), "date"]
    if len(missing):
        raise TrainingDataError(f"unity_date_fold_missing:{missing.min()}")
    if folds.groupby("date")["cv_fold"].nunique().gt(1).any():
        raise TrainingDataError("unity_date_spans_multiple_folds")
    return folds.drop_duplicates("date").rename(columns={"date": "era"})


def build_unity_artifacts(
    request: RunScoringRequest,
    summaries: dict[str, pd.DataFrame],
    frames: dict[str, pd.DataFrame],
) -> ScoringArtifactBundle:
    from numereng.features.scoring.metrics import _build_run_metric_series_frame

    base = {
        "run_id": request.run_id,
        "config_hash": request.config_hash,
        "seed": request.seed,
        "target_col": request.target_col,
        "payout_target_col": UNITY_TARGET,
        "prediction_col": request.pred_cols[0],
        "scoring_contract": scoring_contract(request.data_version),
    }
    row = dict(base)
    for metric, summary in summaries.items():
        row.update({f"{metric}_{stat}": value for stat, value in summary.iloc[0].items()})
    series = _build_run_metric_series_frame(
        metric_frames=frames,
        run_id=request.run_id,
        config_hash=request.config_hash,
        seed=request.seed,
        target_col=request.target_col,
        payout_target_col=UNITY_TARGET,
        prediction_col=request.pred_cols[0],
    )
    series["scoring_contract"] = base["scoring_contract"]
    stages = {"run_metric_series": series, "post_training_core_summary": pd.DataFrame([row])}
    folds = scored_date_folds(request.predictions_path, frames)
    if folds is not None:
        fold_metrics = [key for key in ("ncorr", "neutral_benchmark_contribution", "nmmc") if key in frames]
        cv_dtype = folds["cv_fold"].dtype
        fold_era_dtype = folds["era"].dtype
        fold_era_is_string_like = (
            fold_era_dtype == np.dtype("object")
            or isinstance(fold_era_dtype, pd.StringDtype)
            or (
                isinstance(fold_era_dtype, pd.CategoricalDtype)
                and (
                    fold_era_dtype.categories.dtype == np.dtype("object")
                    or isinstance(fold_era_dtype.categories.dtype, pd.StringDtype)
                )
            )
        )
        can_direct_fold_build = (
            bool(fold_metrics)
            and not folds.empty
            and folds["era"].is_unique
            and fold_era_is_string_like
            and not isinstance(cv_dtype, pd.CategoricalDtype)
            and bool(folds["cv_fold"].notna().all())
            and all(
                frames[metric]["era"].is_unique and frames[metric]["era"].dtype == np.dtype("object")
                for metric in fold_metrics
            )
        )
        if can_direct_fold_build:
            metric_maps = {
                metric: dict(
                    zip(
                        frames[metric]["era"].tolist(),
                        frames[metric]["value"].to_numpy(dtype=np.float64, copy=False).tolist(),
                        strict=True,
                    )
                )
                for metric in fold_metrics
            }
            fold_eras_all = folds["era"].tolist()
            if "ncorr" in metric_maps:
                ncorr_map = metric_maps["ncorr"]
                keep_idx = [idx for idx, era in enumerate(fold_eras_all) if era in ncorr_map]
            else:
                keep_idx = list(range(len(fold_eras_all)))
            kept_eras = [fold_eras_all[idx] for idx in keep_idx]
            keep_arr = np.asarray(keep_idx, dtype=np.intp)
            per_date_data: dict[str, Any] = {
                "era": pd.Series(kept_eras, dtype=object),
                "cv_fold": folds["cv_fold"].array[keep_arr],
            }
            metric_arrays: dict[str, np.ndarray] = {}
            for metric in fold_metrics:
                mmap = metric_maps[metric]
                arr = np.asarray([mmap.get(era, float("nan")) for era in kept_eras], dtype=np.float64)
                metric_arrays[metric] = arr
                per_date_data[metric] = arr
            per_date_data.update(base)
            per_date = pd.DataFrame(per_date_data)
            stages["post_fold_per_era"] = per_date

            kept_folds = per_date["cv_fold"].tolist()
            fold_groups: dict[object, list[int]] = {}
            for pos_idx, fv in enumerate(kept_folds):
                fold_groups.setdefault(fv, []).append(pos_idx)
            try:
                sorted_folds = sorted(fold_groups.keys(), key=cast(Any, None))
            except TypeError:
                sorted_folds = []
            if sorted_folds or not kept_folds:
                snap_data: dict[str, Any] = {"cv_fold": pd.Series(sorted_folds, dtype=cv_dtype)}
                for metric in fold_metrics:
                    arr = metric_arrays[metric]
                    means = np.empty(len(sorted_folds), dtype=np.float64)
                    for out_idx, fv in enumerate(sorted_folds):
                        sub = arr[fold_groups[fv]]
                        valid = sub[~np.isnan(sub)]
                        means[out_idx] = float(np.mean(valid)) if valid.size > 0 else float("nan")
                    snap_data[f"{metric}_fold_mean"] = means
                snap_data.update(base)
                stages["post_fold_snapshots"] = pd.DataFrame(snap_data)
            else:
                snapshots = (
                    per_date.groupby("cv_fold", as_index=False)[fold_metrics]
                    .mean()
                    .rename(columns={metric: f"{metric}_fold_mean" for metric in fold_metrics})
                )
                for key, value in base.items():
                    snapshots[key] = value
                stages["post_fold_snapshots"] = snapshots
        else:
            per_date = folds
            for metric in fold_metrics:
                per_date = per_date.merge(
                    frames[metric].rename(columns={"value": metric}),
                    on="era",
                    how="inner" if metric == "ncorr" else "left",
                    validate="one_to_one",
                )
            for key, value in base.items():
                per_date[key] = value
            stages["post_fold_per_era"] = per_date
            snapshots = (
                per_date.groupby("cv_fold", as_index=False)[fold_metrics]
                .mean()
                .rename(columns={metric: f"{metric}_fold_mean" for metric in fold_metrics})
            )
            for key, value in base.items():
                snapshots[key] = value
            stages["post_fold_snapshots"] = snapshots
    omissions = {"post_training_full": "legacy_feature_neutral_diagnostics_not_applicable_to_unity"}
    if "nmmc" not in frames:
        omissions["nmmc"] = "matched_meta_model_unavailable"
    manifest = {
        "schema_version": "3",
        "summary_windows_version": 1,
        "contribution_folds_version": 1,
        "scoring_contract": base["scoring_contract"],
        "data_version": request.data_version,
        "metric_keys": sorted(frames),
        "research_objective": UNITY_PRIMARY_METRIC,
        "cumulative_derivation": "cumsum_over_sorted_era",
        "target_families": {"native_target": request.target_col, "payout_target": UNITY_TARGET},
        "post_fold_available": "post_fold_per_era" in stages,
        "post_training_full_available": False,
        "stages": {"emitted": sorted(stages), "omissions": omissions},
    }
    return ScoringArtifactBundle(series_frames={}, manifest=manifest, stage_frames=stages)


def _frozen_request(request: RunScoringRequest) -> RunScoringRequest:
    """The request with every source spelling, including the data root its targets and neutralizers come from,
    anchored now to ONE working directory captured here, before any caller code (a progress callback, or another
    scorer's on a concurrent thread) can change directory. Symlinks are kept, never resolved; the data root keeps its
    workspace-profile resolution, now against that captured directory."""
    cwd = Path.cwd()
    meta = request.meta_model_data_path
    sources = request.feature_source_paths
    metadata = request.benchmark_source.metadata_path
    record = request.predictions_record
    return replace(
        request,
        predictions_path=anchored(request.predictions_path, cwd),
        predictions_alias=anchored(request.predictions_alias, cwd) if request.predictions_alias is not None else None,
        predictions_record=(
            replace(record, spelling=anchored(record.spelling, cwd), path=anchored(record.path, cwd))
            if record is not None
            else None
        ),
        feature_source_paths=tuple(anchored(path, cwd) for path in sources) if sources is not None else None,
        benchmark_source=replace(
            request.benchmark_source,
            predictions_path=anchored(request.benchmark_source.predictions_path, cwd),
            metadata_path=anchored(metadata, cwd) if metadata is not None else None,
        ),
        meta_model_data_path=anchored(meta, cwd) if meta else None,
        data_root=anchored(request.data_root, cwd),
    )


def _pin_receipt(scope: SourceScope, request: RunScoringRequest) -> tuple[Path, bytes] | None:
    """The neutralization receipt this call consumes, pinned, read once from its descriptor, hashed and registered for
    the final re-hash.

    A named record (`request.predictions_record`, a saved run's manifest-named record) is the receipt: the file its
    name reached at the decision and the name itself are both pinned (the name must still reach that file, and the
    final sweep holds both), and the pinned bytes must be the record bytes read at the decision. Gone, retargeted or
    rewritten since: `unity_source_changed:<record>`. Without one, the sibling of the predictions as it exists at
    entry; absent at entry means none is consumed."""
    named = request.predictions_record
    if named is None:
        path = request.predictions_path.with_suffix(".neutralization.json")
        if not path.is_file():
            return None
        pinned = scope.pin(path)
    else:
        path = named.spelling
        try:
            pinned = pin_alias(scope, named.path, named.spelling)
        except OSError as exc:
            if exc.errno not in IDENTITY_ERRNOS:
                raise
            raise TrainingDataError(f"unity_source_changed:{path}") from exc
    receipt = pinned.fingerprint()
    data = PinnedReader(pinned).readall()
    if hashlib.sha256(data).hexdigest() != receipt["sha256"] or not pinned.unchanged():
        raise TrainingDataError(f"unity_source_changed:{path}")
    if named is not None and receipt["sha256"] != named.sha256:
        raise TrainingDataError(f"unity_source_changed:{path}")
    scope.deferred.append(([path], {unity.source_key(path): receipt}))
    return path, data


def _require_decided_predictions(scope: SourceScope, request: RunScoringRequest) -> None:
    """The predictions bytes this call scores are the bytes whose digest decided the saved receipt: the image is
    acquired now and must carry the named record's predictions digest before any score is computed
    (`prediction_neutralization_output_fingerprint_mismatch`: content changed after the selection, or never the
    record's)."""
    named = request.predictions_record
    if named is None:
        return
    if scope.pin(request.predictions_path).fingerprint()["sha256"] != named.predictions_sha256:
        raise TrainingDataError("prediction_neutralization_output_fingerprint_mismatch")


def _acquire_predictions(scope: SourceScope, request: RunScoringRequest) -> tuple[Path, bytes] | None:
    """A Unity request's predictions acquisition, shared by scoring and acquired_unity_predictions: the neutralization
    receipt (_pin_receipt), the receipt alias pinned with its selection (pin_alias) and the decided predictions
    (_require_decided_predictions). Returns the receipt (path, bytes) or None."""
    receipt = _pin_receipt(scope, request)
    if request.predictions_alias is not None:
        pin_alias(scope, request.predictions_path, request.predictions_alias)
    _require_decided_predictions(scope, request)
    return receipt


@contextmanager
def acquired_unity_predictions(request: RunScoringRequest) -> Iterator[tuple[str, int]]:
    """run_unity_scoring's acquisition without scoring (service.acquired_predictions): the request anchored
    (_frozen_request), its predictions acquired (_acquire_predictions) into one request, a consumed receipt bound to
    that image (`prediction_neutralization_output_fingerprint_mismatch`), yielding the image's (sha256, size); on exit
    the request's deferred fingerprints and every pin are verified (verify_deferred_sources), as scoring's last step."""
    if (request.era_col, request.id_col) != ("date", "numerai_ticker"):
        raise TrainingDataError("unity_requires_date_and_numerai_ticker")
    request = _frozen_request(request)
    with request_scope() as scope:
        receipt = _acquire_predictions(scope, request)
        pinned = scope.pin(request.predictions_path)
        identity = pinned.image_identity()
        if receipt is not None and json.loads(receipt[1])["predictions"]["sha256"] != identity[0]:
            raise TrainingDataError("prediction_neutralization_output_fingerprint_mismatch")
        yield identity
        unity.verify_deferred_sources(scope)


def run_unity_scoring(
    *, request: RunScoringRequest, progress: Callable[[dict[str, object]], None] | None = None
) -> RunScoringResult:
    """Use the same scoring/artifact path for benchmark validation and future runs."""
    from numereng.features.scoring.service import _validate_requested_population

    if request.stage == "fnc":
        raise TrainingError("unity_uses_ncorr_not_classic_fnc")
    if (request.era_col, request.id_col) != ("date", "numerai_ticker"):
        raise TrainingDataError("unity_requires_date_and_numerai_ticker")
    request = _frozen_request(request)
    with request_scope() as scope:
        receipt = _acquire_predictions(scope, request)
        if request.era_filter is not None and request.era_filter.row_keys is not None:
            unity.pin_sources(scope, [request.predictions_path])  # the population check reads it before scoring
        _validate_requested_population(request)
        with lend(scope):
            summaries, provenance, frames = score_unity_predictions(
                predictions_path=request.predictions_path,
                pred_cols=request.pred_cols,
                data_root=request.data_root,
                data_version=request.data_version,
                scoring_targets=request.scoring_target_cols,
                target_paths=request.feature_source_paths,
                benchmark_path=request.benchmark_source.predictions_path,
                benchmark_col=request.benchmark_source.pred_col,
                meta_model_path=Path(request.meta_model_data_path) if request.meta_model_data_path else None,
                meta_model_col=request.meta_model_col,
                era_filter=request.era_filter,
                progress=progress,
                frozen_sources=request.frozen_sources,
                frozen_inventory=request.frozen_inventory,
            )
        unity.pin_sources(scope, [request.predictions_path])  # fold labels: the scorer's pinned bytes (no-op)
        artifacts = build_unity_artifacts(request, summaries, frames)
        if receipt is not None:
            neutralization = json.loads(receipt[1])
            if neutralization["predictions"]["sha256"] != provenance["sources"]["predictions"]["sha256"]:
                raise TrainingDataError("prediction_neutralization_output_fingerprint_mismatch")
            provenance["prediction_neutralization"] = neutralization
        refreshed = tuple(executed_canonical_stages(request.stage, artifacts.stage_frames))
        provenance["execution"] = {"requested_stage": request.stage, "refreshed_canonical_stages": list(refreshed)}
        provenance["stages"] = artifacts.manifest["stages"]
        if request.era_filter is not None:
            provenance["era_filter"] = {
                "mode": request.era_filter.mode,
                "eras": sorted(request.era_filter.eras),
                "population_fingerprint": request.era_filter.population_fingerprint,
            }
        result = RunScoringResult(
            summaries=summaries,
            score_provenance=provenance,
            policy=ResolvedScoringPolicy(
                "not_applicable", "not_applicable", 1.0, scoring_contract(request.data_version)
            ),
            artifacts=artifacts,
            requested_stage=request.stage,
            refreshed_stages=refreshed,
        )
        unity.verify_deferred_sources(scope)  # re-hash scorer sources and the receipt, then sweep every descriptor
        return result
