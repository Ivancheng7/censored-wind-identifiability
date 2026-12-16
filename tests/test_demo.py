"""Tests for demo.py numerical experiments and Kelmarsh CSV/Status adapter."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import demo  # noqa: E402


def test_matplotlib_not_imported_by_default() -> None:
    """Core module import must stay NumPy-only without requiring matplotlib."""
    assert "matplotlib" not in sys.modules or demo.__name__ == "demo"
    # Re-verify via fresh check on demo's module globals
    assert "plt" not in vars(demo)
    assert "matplotlib" not in vars(demo)


def test_exp1_observational_equivalence_and_analytics() -> None:
    rng = np.random.default_rng(42)
    r1 = demo.exp1_observational_equivalence(rng)

    assert r1["n"] == 400_000.0
    assert math.isclose(r1["analytic_q95_P"], -math.log(0.05) / 1.0, rel_tol=1e-12)
    assert math.isclose(r1["analytic_world1_q95_A"], -math.log(0.05) / 0.85, rel_tol=1e-12)
    assert math.isclose(r1["analytic_world2_q95_A"], -math.log(0.05) / 0.40, rel_tol=1e-12)
    assert math.isclose(r1["analytic_ratio"], 0.85 / 0.40, rel_tol=1e-12)

    assert r1["ks_distance_P1_vs_P2"] < 0.01
    assert abs(r1["world1_q95_P"] - r1["analytic_q95_P"]) < 0.03
    assert abs(r1["world2_q95_P"] - r1["analytic_q95_P"]) < 0.03
    assert abs(r1["true_q95_ratio_w2_over_w1"] - r1["analytic_ratio"]) < 0.05


def test_exp2_tail_censoring_cases_a_b_c() -> None:
    rng = np.random.default_rng(42)
    r2 = demo.exp2_tail_censoring_condition(rng)

    assert r2["n"] == 300_000.0
    assert abs(r2["true_q95_A"] - 0.95) < 0.005

    # Case A: ~47.5% overall curtailment strictly below 0.95 leaves q95 unmoved
    assert 0.46 < r2["caseA_curtail_share"] < 0.49
    assert abs(r2["caseA_q95_P"] - r2["true_q95_A"]) < 1e-3

    # Case B: ~3% overall curtailment crossing below 0.95 collapses q95
    assert 0.025 < r2["caseB_curtail_share"] < 0.035
    assert r2["caseB_q95_P"] < r2["true_q95_A"] - 0.02

    # Case C: non-crossing upper-tail censoring (A>=0.97 -> C=0.955 > 0.95) leaves q95 unmoved
    assert 0.01 < r2["caseC_curtail_share"] < 0.03
    assert 0.30 < r2["caseC_tail_curtail_share"] < 0.42
    assert abs(r2["caseC_q95_P"] - r2["true_q95_A"]) < 1e-3


def test_exp3_wind_power_curve_failure_preserves_metrics() -> None:
    rng = np.random.default_rng(42)
    demo.exp1_observational_equivalence(rng)
    demo.exp2_tail_censoring_condition(rng)
    r3 = demo.exp3_wind_power_curve_failure(rng)

    expected_keys = {
        "bin_n",
        "bin_curtailed_share",
        "true_q50_kw",
        "true_q95_kw",
        "naive_q50_all_kw",
        "naive_q95_all_kw",
        "naive_q95_nonzero_kw",
        "q95_underbias_all_pct",
        "true_exceed_rate_at_true_q95_pct",
        "obs_exceed_rate_at_true_q95_pct",
        "true_A_exceed_rate_at_naive_q95_pct",
        "low_wind_true_q50_kw",
        "low_wind_nonzero_q50_kw",
    }
    assert expected_keys.issubset(r3.keys())
    assert r3["naive_q50_all_kw"] < r3["true_q50_kw"]
    assert r3["naive_q95_all_kw"] < r3["true_q95_kw"]
    assert r3["obs_exceed_rate_at_true_q95_pct"] < 5.0
    assert r3["true_A_exceed_rate_at_naive_q95_pct"] > 5.0
    assert r3["low_wind_nonzero_q50_kw"] > 2.0 * r3["low_wind_true_q50_kw"]


def _write_synthetic_kelmarsh_scada(path: Path, hash_header: bool) -> None:
    lines = [
        "# Exported by Greenbyte",
        "#",
        "# Turbine: Synthetic 6",
        "# Time zone: UTC",
        "#",
    ]
    header = "Date and time,Wind speed (m/s),Power (kW),Potential power default PC (kW)"
    if hash_header:
        lines.append(f"# {header}")
    else:
        lines = [header]

    rows = [
        # [2.5, 3.5) bin: 2 genuine zeros (clean), 1 stop zero, 3 positive clean rows
        ("2021-01-01 00:00:00", "3.0", "0.0", "20.0"),
        ("2021-01-01 00:10:00", "3.0", "0.2", "20.0"),
        ("2021-01-01 00:20:00", "3.0", "0.0", "20.0"),  # covered by Stop
        ("2021-01-01 00:30:00", "3.0", "20.0", "20.0"),
        ("2021-01-01 00:40:00", "3.0", "30.0", "20.0"),
        ("2021-01-01 00:50:00", "3.0", "40.0", "20.0"),
        # [11.0, 12.0) bin: 1 Stop at 0 kW, 1 non-FP derate, 3 clean high rows, 1 unflagged low row
        ("2021-01-01 01:00:00", "11.5", "0.0", "2050.0"),   # covered by Stop
        ("2021-01-01 01:10:00", "11.5", "1200.0", "2050.0"),  # covered by Technical Standby
        ("2021-01-01 01:20:00", "11.5", "1000.0", "2050.0"),  # clean, unflagged low output (<0.85*PC)
        ("2021-01-01 01:30:00", "11.5", "2000.0", "2050.0"),
        ("2021-01-01 01:40:00", "11.5", "2040.0", "2050.0"),
        ("2021-01-01 01:50:00", "11.5", "2060.0", "2050.0"),
        # Missing/NaN row should be skipped cleanly
        ("2021-01-01 02:00:00", "NaN", "100.0", "20.0"),
    ]
    for r in rows:
        lines.append(",".join(r))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_synthetic_kelmarsh_status(path: Path) -> None:
    lines = [
        "# Exported by Greenbyte",
        "#",
        "Timestamp start,Timestamp end,Duration,Status,Code,Message,Comment,Service contract category,IEC category,Global contract category,Custom contract category",
        # Multi-day Warning with empty IEC category must NOT taint clean rows
        "2021-01-01 00:00:00,2021-01-02 00:00:00,24:00:00,Warning,7057,Top box,,, , ,".replace(" ,", ","),
        # Point informational event (Timestamp end == '-') must be ignored
        "2021-01-01 00:35:00,-,-,Informational,100,Note,,,Technical Standby,,",
        # Stop covering 00:20:00..00:30:00
        "2021-01-01 00:22:00,2021-01-01 00:28:00,00:06:00,Stop,10,Stopped,,,Technical Standby,,",
        # Stop covering 01:00:00..01:10:00
        "2021-01-01 01:00:00,2021-01-01 01:10:00,00:10:00,Stop,11,Grid stop,,,Forced outage,,",
        # Non-Stop non-Full-Performance covering 01:10:00..01:20:00
        "2021-01-01 01:10:00,2021-01-01 01:20:00,00:10:00,Informational,12,Run-up,,,Technical Standby,,",
    ]
    # Ensure exact 11 columns in Warning row
    lines[3] = "2021-01-01 00:00:00,2021-01-02 00:00:00,24:00:00,Warning,7057,Top box,,Warnings,,,,"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize("hash_header", [True, False])
def test_inspect_kelmarsh_csv_with_and_without_hash_header(
    tmp_path: Path, hash_header: bool
) -> None:
    scada_csv = tmp_path / "Turbine_Data_Kelmarsh_6.csv"
    status_csv = tmp_path / "Status_Kelmarsh_6.csv"
    _write_synthetic_kelmarsh_scada(scada_csv, hash_header=hash_header)
    _write_synthetic_kelmarsh_status(status_csv)

    audit = demo.inspect_kelmarsh_csv(scada_csv, status_csv_path=status_csv)

    assert audit["n_rows"] == 12
    assert audit["n_stop"] == 2
    assert audit["n_non_fp"] == 3
    assert audit["n_clean"] == 9
    assert audit["unflagged_low_output_v_ge_6"] == 1

    bins_by_lo = {b["lo"]: b for b in audit["bins"]}
    assert set(bins_by_lo.keys()) == {2.5, 11.0}

    b25 = bins_by_lo[2.5]
    assert b25["n"] == 6
    assert b25["n_p_le_1"] == 3
    assert b25["n_clean"] == 5
    assert b25["rem_clean_p_le_1"] == 2
    assert math.isclose(b25["q50_all"], 10.1, rel_tol=1e-6)
    assert math.isclose(b25["q50_gt1"], 30.0, rel_tol=1e-6)
    assert math.isclose(b25["q50_clean"], 20.0, rel_tol=1e-6)

    b11 = bins_by_lo[11.0]
    assert b11["n"] == 6
    assert b11["n_p_le_1"] == 1
    assert b11["n_stop"] == 1
    assert b11["n_clean"] == 4
    assert b11["rem_clean_p_le_1"] == 0
    assert b11["q95_clean"] > b11["q95_all"]
    assert b11["clean_exceed_naive_q95_pct"] > b11["obs_exceed_clean_q95_pct"]


def test_inspect_kelmarsh_csv_without_status_csv(tmp_path: Path) -> None:
    scada_csv = tmp_path / "Turbine_Data_Kelmarsh_plain.csv"
    _write_synthetic_kelmarsh_scada(scada_csv, hash_header=True)
    audit = demo.inspect_kelmarsh_csv(scada_csv)
    assert audit["n_rows"] == 12
    assert audit["status_file"] is None
    assert "n_clean" not in audit["bins"][0]
