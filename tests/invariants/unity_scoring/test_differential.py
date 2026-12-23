"""Deterministic differential and metamorphic checks against independent and official oracles.

Set UNITY_DISCOVERY=<count> to add that many unseeded specs (seeds are printed); pin any
failure as a fixed seed below instead of relying on a local cache.

USAGE: uv run pytest tests/invariants/unity_scoring/test_differential.py -q
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

import numerai_tools.scoring as official
import numpy as np
import pandas as pd
import pytest
from numerai_tools.scoring import neutral_contribution, neutral_correlation

from ._oracle import design_rank, expected_unity, neutral_contrib, neutral_corr, saturated, summarize_windows
from ._synth import JUPITER60, NEUTRALIZER_COLS, UnitySpec, generate_blocks, straddle_rcond, write_unity_dataset
from .conftest import (
    LOOSE,
    NUMERAI_TOOLS_SCORING_SHA256,
    NUMERAI_TOOLS_VERSION,
    TIGHT,
    assert_matches_oracle,
    assert_summaries_match,
    library_identity,
    score,
    series_dict,
)

# --------------------------------------------------------------------------- #
# Fixed specs (plus optional discovery)
# --------------------------------------------------------------------------- #

MULTI = (JUPITER60, "target_jupiter_20", "target_raw_return_20")
SPECS = {
    "single_target": UnitySpec(seed=1, n_dates=5, rows=(330, 410, 380, 505, 470)),
    "multi_target_sparse": UnitySpec(
        seed=2,
        n_dates=6,
        rows=410,
        targets=MULTI,
        immature_tail=((JUPITER60, 1), ("target_jupiter_20", 2)),
        partial_nan=(("target_raw_return_20", 0.15), ("target_jupiter_20", 0.05)),
        benchmark_missing=(0, 3),
        meta=True,
        meta_missing=(1, 2),
        extra_target_columns=(),
    ),
    "ties_float32": UnitySpec(seed=3, n_dates=4, rows=360, tie_decimals=1, pred_dtype="float32", lead_dates=2),
    "rank_deficient": UnitySpec(seed=4, n_dates=3, rows=330, neutralizer_rank=40, meta=True),
    "no_shuffle_single_file": UnitySpec(seed=5, n_dates=3, rows=320, shuffle_within_date=False, split_files=False),
}


def _discovery() -> dict[str, UnitySpec]:
    count = int(os.environ.get("UNITY_DISCOVERY", "0"))
    seeds = [secrets.randbelow(2**31) for _ in range(count)]
    for seed in seeds:
        print(f"UNITY_DISCOVERY seed={seed}")
    return {f"discovery_{seed}": UnitySpec(seed=seed, n_dates=4, rows=400, targets=MULTI, meta=True) for seed in seeds}


ALL_SPECS = {**SPECS, **_discovery()}


def test_official_library_identity_is_pinned() -> None:
    identity = library_identity()
    assert identity == {"version": NUMERAI_TOOLS_VERSION, "scoring_sha256": NUMERAI_TOOLS_SCORING_SHA256}, (
        "numerai-tools changed: Unity metric semantics and the scoring judge must be re-locked explicitly"
    )


# --------------------------------------------------------------------------- #
# Unity output vs independent oracle
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", sorted(ALL_SPECS))
def test_unity_matches_independent_oracle(tmp_path: Path, name: str) -> None:
    spec = ALL_SPECS[name]
    data = write_unity_dataset(tmp_path, spec)
    summaries, provenance, series = score(data)
    expected = expected_unity(data, targets=spec.targets, meta=spec.meta)
    assert_matches_oracle(series, expected, LOOSE)
    joins = provenance["joins"]
    assert joins["dates"] == expected.coverage
    assert provenance["population_sha256"] == expected.population_sha256
    assert (joins["predictions_rows"], joins["scored_rows"], joins["excluded_immature_rows"]) == (
        expected.prediction_rows,
        expected.scored_rows,
        expected.excluded_rows,
    )
    # Summary logic checked tightly on Unity's own per-date values.
    own = {}
    for key, values in series_dict(series).items():
        own.update({key + suffix: stats for suffix, stats in summarize_windows(values).items()})
    assert_summaries_match(summaries, own, spec.pred_name)


def test_bucket_targets_match_oracle_tightly_and_qr_agrees_at_full_rank(tmp_path: Path) -> None:
    data = write_unity_dataset(tmp_path, SPECS["single_target"])
    _, _, series = score(data)
    assert_matches_oracle(series, expected_unity(data), TIGHT)
    assert_matches_oracle(series, expected_unity(data, method="qr"), TIGHT)


def test_rank_deficient_neutralizers_use_rcond_truncated_projection(tmp_path: Path) -> None:
    data = write_unity_dataset(tmp_path, SPECS["rank_deficient"])
    block = data.block(data.scored_dates[0])
    assert design_rank(block.neutralizers) == 41
    _, _, series = score(data)
    assert_matches_oracle(series, expected_unity(data, meta=True), LOOSE)


@pytest.mark.parametrize(("mature_rows", "rank"), [(302, None), (42, 40), (120, 40)])
def test_small_unsaturated_populations_are_scored_exactly(tmp_path: Path, mature_rows: int, rank: int | None) -> None:
    """D2 boundary: one or more residual dimensions is a defined, oracle-exact score at any n."""
    spec = UnitySpec(seed=82, n_dates=3, rows=330, neutralizer_rank=rank)
    blocks = generate_blocks(spec)
    labels = blocks[2].labels[JUPITER60].copy()
    labels[mature_rows:] = np.nan
    blocks[2].labels[JUPITER60] = labels
    eligible = np.isfinite(labels)
    assert not saturated(blocks[2].neutralizers[eligible])
    data = write_unity_dataset(tmp_path, spec, blocks=blocks)
    expected = expected_unity(data)
    assert expected.undefined == {} and blocks[2].date in expected.values["ncorr"]
    assert_matches_oracle(score(data)[2], expected, LOOSE)


STRADDLE_SPEC = UnitySpec(seed=1007, n_dates=4, rows=(600, 600, 600, 48), neutralizer_rank=30, meta=True)


def _straddle_data(tmp_path: Path):
    blocks = generate_blocks(STRADDLE_SPEC)
    lead = STRADDLE_SPEC.lead_dates
    below = straddle_rcond(blocks[lead], ratio=0.8e-6, seed=1)
    above = straddle_rcond(blocks[lead + 1], ratio=1.25e-6, seed=2)
    assert abs(below / 0.8e-6 - 1) < 0.01 and abs(above / 1.25e-6 - 1) < 0.01
    return write_unity_dataset(tmp_path, STRADDLE_SPEC, blocks=blocks)


def test_production_shaped_cutoff_straddle_matches_the_truncated_oracle(tmp_path: Path) -> None:
    data = _straddle_data(tmp_path)
    assert_matches_oracle(score(data)[2], expected_unity(data, meta=True), LOOSE)


@pytest.mark.parametrize("mutant_rcond", [1e-7, 1e-5])
def test_neighbouring_cutoff_decades_change_straddle_scores(tmp_path: Path, monkeypatch, mutant_rcond: float) -> None:
    """Verifier self-check: one decade either side of 1e-6 moves straddle-date metrics by >1e-4."""
    data = _straddle_data(tmp_path)
    reference = series_dict(score(data)[2])
    real = np.linalg.lstsq
    monkeypatch.setattr(official.np.linalg, "lstsq", lambda a, b, rcond=None: real(a, b, rcond=mutant_rcond))
    mutant = series_dict(score(data)[2])
    largest = max(abs(mutant[key][date] - reference[key][date]) for key in reference for date in reference[key])
    assert largest > 1e-4, largest


# --------------------------------------------------------------------------- #
# Official numerai_tools vs independent oracle (oracle provenance)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", [10, 11, 12])
def test_official_functions_match_independent_math(seed: int) -> None:
    block = generate_blocks(UnitySpec(seed=seed, n_dates=1, rows=450, lead_dates=0, targets=MULTI))[0]
    index = pd.MultiIndex.from_arrays([[block.date] * len(block.tickers), block.tickers])
    neutral = pd.DataFrame(block.neutralizers, index=index, columns=list(NEUTRALIZER_COLS))
    pred = pd.DataFrame({"prediction": block.prediction}, index=index)
    bench = pd.Series(block.benchmark, index=index, name="b")
    for target in (JUPITER60, "target_raw_return_20"):
        y = pd.Series(block.labels[target], index=index, name=target)
        official_corr = float(neutral_correlation(pred, neutral, y, max_filtered_index_ratio=0.0).iloc[0])
        official_contrib = float(neutral_contribution(pred, bench, neutral, y).iloc[0])
        values = (block.prediction, block.neutralizers, block.labels[target])
        tol = TIGHT if target == JUPITER60 else LOOSE
        np.testing.assert_allclose(official_corr, neutral_corr(*values), **tol)
        np.testing.assert_allclose(
            official_contrib,
            neutral_contrib(block.prediction, block.benchmark, block.neutralizers, block.labels[target]),
            **tol,
        )


# --------------------------------------------------------------------------- #
# Metamorphic invariants (exact equality)
# --------------------------------------------------------------------------- #


def _values(data) -> dict[str, dict[str, float]]:
    return series_dict(score(data)[2])


def test_monotone_prediction_transform_is_exactly_invariant(tmp_path: Path) -> None:
    spec = SPECS["single_target"]
    blocks = generate_blocks(spec)
    base = write_unity_dataset(tmp_path / "base", spec, blocks=blocks)
    for block in blocks:
        if block.prediction is not None:
            block.prediction = np.exp(block.prediction / 3.0) * 1e4 - 17.0
    transformed = write_unity_dataset(tmp_path / "transformed", spec, blocks=blocks)
    assert _values(base) == _values(transformed)


def test_row_order_and_file_split_are_irrelevant(tmp_path: Path) -> None:
    spec = UnitySpec(seed=21, n_dates=4, rows=340, meta=True, cv_folds=2)
    blocks = generate_blocks(spec)
    shuffled = write_unity_dataset(tmp_path / "a", spec, blocks=blocks)
    plain = write_unity_dataset(
        tmp_path / "b", UnitySpec(**{**spec.__dict__, "shuffle_within_date": False, "split_files": False}), blocks
    )
    left, right = score(shuffled), score(plain)
    assert series_dict(left[2]) == series_dict(right[2])
    assert left[1]["joins"] == right[1]["joins"]
    assert left[1]["population_sha256"] == right[1]["population_sha256"]


def test_dates_spanning_arrow_batches_match_oracle(tmp_path: Path) -> None:
    # 32768-row batches: 11 dates x 3100 rows forces several dates across batch boundaries.
    spec = UnitySpec(seed=31, n_dates=11, rows=3100, lead_dates=1, split_files=False)
    data = write_unity_dataset(tmp_path, spec)
    _, provenance, series = score(data)
    expected = expected_unity(data)
    assert_matches_oracle(series, expected, TIGHT)
    assert [row["prediction_rows"] for row in provenance["joins"]["dates"]] == [3100] * 11


def test_perturbing_one_date_changes_only_that_date(tmp_path: Path) -> None:
    spec = UnitySpec(seed=41, n_dates=4, rows=330, meta=True)
    blocks = generate_blocks(spec)
    before = _values(write_unity_dataset(tmp_path / "a", spec, blocks=blocks))
    target = blocks[spec.lead_dates + 2]
    target.prediction = target.prediction[::-1].copy()
    after = _values(write_unity_dataset(tmp_path / "b", spec, blocks=blocks))
    for key in before:
        changed = {date for date in before[key] if before[key][date] != after[key][date]}
        assert changed == {target.date}, key
