"""Holdout and population filters at the Unity scoring choke point.

Loop-visible scoring excludes frozen holdout and purge-gap dates; closeout scoring
restricts to them. Neither may be influenced by, or leak, data outside its dates.

USAGE: uv run pytest tests/invariants/unity_scoring/test_filters_holdout.py -q
"""

from __future__ import annotations

import numpy as np
import pytest

from numereng.features.holdout import EraFilter, population_fingerprint, prediction_row_keys
from numereng.features.scoring.service import _validate_requested_population
from numereng.features.scoring.unity_artifacts import build_unity_artifacts
from numereng.features.training.errors import TrainingDataError, TrainingError

from ._oracle import expected_unity
from ._synth import JUPITER60, UnitySpec, generate_blocks, read_frame, write_unity_dataset
from .conftest import LOOSE, assert_matches_oracle, score, series_dict, unity_request

# --------------------------------------------------------------------------- #
# Workload: 7 scored dates, last two are the frozen holdout, one gap date before them
# --------------------------------------------------------------------------- #

MULTI = (JUPITER60, "target_jupiter_20")
SPEC = UnitySpec(
    seed=61,
    n_dates=7,
    rows=330,
    targets=MULTI,
    meta=True,
    cv_folds=3,
    immature_tail=(("target_jupiter_20", 1),),
    benchmark_missing=(1,),
)


def _split(data) -> tuple[list[str], list[str], list[str]]:
    dates = data.scored_dates
    return dates[:4], dates[4:5], dates[5:]


def _exclude(data) -> EraFilter:
    _, gap, holdout = _split(data)
    return EraFilter("exclude", frozenset(gap + holdout), id_col="numerai_ticker")


# --------------------------------------------------------------------------- #
# Exclude (loop-visible) scoring
# --------------------------------------------------------------------------- #


def test_exclusion_matches_oracle_and_hides_every_excluded_date(tmp_path) -> None:
    data = write_unity_dataset(tmp_path, SPEC)
    visible, gap, holdout = _split(data)
    summaries, provenance, series = score(data, era_filter=_exclude(data))
    expected = expected_unity(data, targets=MULTI, meta=True, excluded_dates=gap + holdout)
    assert_matches_oracle(series, expected, LOOSE)
    assert [row["date"] for row in provenance["joins"]["dates"]] == visible
    assert provenance["joins"]["dates"] == expected.coverage
    assert provenance["population_sha256"] == expected.population_sha256
    assert (provenance["joins"]["scored_rows"], provenance["joins"]["excluded_immature_rows"]) == (
        expected.scored_rows,
        expected.excluded_rows,
    )
    # Observed contract: predictions_rows counts every file row, including excluded dates.
    assert provenance["joins"]["predictions_rows"] == 330 * 7
    for frame in series.values():
        assert set(frame["era"]) <= set(visible)
    assert all(int(frame.loc["prediction", "n_dates"]) <= len(visible) for frame in summaries.values())


def test_excluded_dates_cannot_influence_loop_visible_outputs(tmp_path) -> None:
    blocks = generate_blocks(SPEC)
    base = write_unity_dataset(tmp_path / "base", SPEC, blocks=blocks)
    _, gap, holdout = _split(base)
    hidden = set(gap + holdout)
    rng = np.random.default_rng(7)
    for block in blocks:
        if block.date in hidden:
            # Non-finite predictions and arbitrary labels/references on hidden dates.
            block.prediction = np.full_like(block.prediction, np.nan)
            block.labels = {key: rng.random(len(block.tickers)).astype(np.float32) for key in block.labels}
            block.neutralizers = rng.normal(size=block.neutralizers.shape).astype(np.float32)
            block.benchmark = rng.normal(size=len(block.tickers)).astype(np.float32)
            block.meta = rng.normal(size=len(block.tickers)).astype(np.float32)
    changed = write_unity_dataset(tmp_path / "changed", SPEC, blocks=blocks)
    left = score(base, era_filter=_exclude(base))
    right = score(changed, era_filter=_exclude(changed))
    assert series_dict(left[2]) == series_dict(right[2])
    assert left[1]["joins"] == right[1]["joins"]
    assert left[1]["population_sha256"] == right[1]["population_sha256"]
    for key in left[0]:
        assert left[0][key].equals(right[0][key]), key
    # Fold artifacts read cv_fold for all dates but must only carry visible dates.
    for result, data in ((left, base), (right, changed)):
        request = unity_request(data, era_filter=_exclude(data))
        stages = build_unity_artifacts(request, result[0], result[2]).stage_frames
        assert set(stages["post_fold_per_era"]["era"]).isdisjoint(hidden)
        assert set(stages["run_metric_series"]["era"]).isdisjoint(hidden)
    assert stages["post_fold_per_era"]["cv_fold"].tolist() == [0, 0, 0, 1]


def test_excluding_everything_is_not_a_silent_empty_score(tmp_path) -> None:
    data = write_unity_dataset(tmp_path, SPEC)
    with pytest.raises(TrainingDataError) as caught:
        score(data, era_filter=EraFilter("exclude", frozenset(data.scored_dates)))
    assert type(caught.value) is TrainingDataError and str(caught.value) == "unity_no_mature_scoring_rows"


# --------------------------------------------------------------------------- #
# Restrict (closeout) scoring
# --------------------------------------------------------------------------- #


def test_restriction_scores_exactly_the_requested_dates(tmp_path) -> None:
    data = write_unity_dataset(tmp_path, SPEC)
    _, _, holdout = _split(data)
    _, provenance, series = score(data, era_filter=EraFilter("restrict", frozenset(holdout)))
    expected = expected_unity(data, targets=MULTI, meta=True, restrict_dates=holdout)
    assert_matches_oracle(series, expected, LOOSE)
    assert provenance["joins"]["dates"] == expected.coverage
    assert [row["date"] for row in provenance["joins"]["dates"]] == holdout
    # The final date's jupiter20 label is immature: covered with zero rows, no metric.
    assert provenance["joins"]["dates"][-1]["targets"]["target_jupiter_20"] == 0
    assert holdout[-1] not in series_dict(series)["ncorr_jupiter20"]


def test_complete_row_key_population_is_equivalent_to_date_restriction(tmp_path) -> None:
    data = write_unity_dataset(tmp_path, SPEC)
    _, _, holdout = _split(data)
    frame = read_frame(data.predictions_path)
    frame = frame.loc[frame["date"].isin(holdout)]
    keys = frozenset(prediction_row_keys(frame, era_col="date", id_col="numerai_ticker"))
    keyed = EraFilter(
        "restrict",
        frozenset(holdout),
        row_keys=keys,
        id_col="numerai_ticker",
        population_fingerprint=population_fingerprint(keys),
    )
    plain = score(data, era_filter=EraFilter("restrict", frozenset(holdout)))
    with_keys = score(data, era_filter=keyed)
    assert series_dict(plain[2]) == series_dict(with_keys[2])
    assert plain[1]["population_sha256"] == with_keys[1]["population_sha256"]
    request = unity_request(data, era_filter=keyed)
    population = _validate_requested_population(request)
    assert population == {"rows": len(keys), "fingerprint": population_fingerprint(keys), "eras": holdout}


def test_requested_population_mismatch_is_rejected_before_scoring(tmp_path) -> None:
    data = write_unity_dataset(tmp_path, SPEC)
    _, _, holdout = _split(data)
    frame = read_frame(data.predictions_path)
    frame = frame.loc[frame["date"].isin(holdout)]
    keys = sorted(prediction_row_keys(frame, era_col="date", id_col="numerai_ticker"))
    stale = frozenset([*keys[1:], f"{holdout[0]}\0NOT-A-TICKER"])
    request = unity_request(data, era_filter=EraFilter("restrict", frozenset(holdout), stale, "numerai_ticker"))
    with pytest.raises(TrainingError) as caught:
        _validate_requested_population(request)
    assert str(caught.value) == f"scoring_common_population_mismatch:expected={len(keys)}:actual={len(keys) - 1}"
