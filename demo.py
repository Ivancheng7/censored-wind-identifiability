"""Unlabeled One-Sided Censoring in Wind Power Curves: Identifiability Demo.

Self-contained, reproducible numerical experiments demonstrating why latent
unconstrained (available) wind power A_t cannot be point-identified from
observed active power P_t = min(A_t, C_t) when the curtailment limit C_t and
censoring indicator delta_t = 1{A_t <= C_t} are unobserved.

All experiments use synthetic data generated from first principles (NumPy only),
plus an optional CLI mode to inspect public open-access wind turbine SCADA CSV
files (e.g., Kelmarsh Wind Farm SCADA, Zenodo DOI: 10.5281/zenodo.5841834,
CC-BY-4.0) and optional figure export via matplotlib (--save-figures).

Usage:
    python demo.py
    python demo.py --save-figures figures
    python demo.py --kelmarsh-csv path/to/Turbine_Data_Kelmarsh_6.csv \
        --kelmarsh-status-csv path/to/Status_Kelmarsh_6.csv --save-figures figures
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import itertools
import math
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np


# ---------------------------------------------------------------------------
# Synthetic Experiments 1–3 (NumPy-only core)
# ---------------------------------------------------------------------------


def _simulate_exp1(
    rng: np.random.Generator, n: int = 400_000
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Simulate Experiment 1 and return both summary metrics and sample arrays."""
    lambda_p = 1.0  # Fixed observable hazard rate

    # World 1: Rarely curtailed (low true A, high C)
    lam_a1, lam_c1 = 0.85, 0.15
    # World 2: Heavily curtailed (much higher true A, tighter C)
    lam_a2, lam_c2 = 0.40, 0.60
    assert math.isclose(lam_a1 + lam_c1, lambda_p)
    assert math.isclose(lam_a2 + lam_c2, lambda_p)

    a1 = rng.exponential(scale=1.0 / lam_a1, size=n)
    c1 = rng.exponential(scale=1.0 / lam_c1, size=n)
    p1 = np.minimum(a1, c1)

    a2 = rng.exponential(scale=1.0 / lam_a2, size=n)
    c2 = rng.exponential(scale=1.0 / lam_c2, size=n)
    p2 = np.minimum(a2, c2)

    # Empirical Kolmogorov-Smirnov distance between observable P1 and P2
    grid = np.linspace(0.0, 6.0, 601)
    cdf1 = np.searchsorted(np.sort(p1), grid, side="right") / n
    cdf2 = np.searchsorted(np.sort(p2), grid, side="right") / n
    ks_dist = float(np.max(np.abs(cdf1 - cdf2)))

    w1_q95_a = float(np.quantile(a1, 0.95))
    w2_q95_a = float(np.quantile(a2, 0.95))

    metrics = {
        "n": float(n),
        "world1_q95_A": w1_q95_a,
        "world2_q95_A": w2_q95_a,
        "world1_q95_P": float(np.quantile(p1, 0.95)),
        "world2_q95_P": float(np.quantile(p2, 0.95)),
        "ks_distance_P1_vs_P2": ks_dist,
        "true_q95_ratio_w2_over_w1": float(w2_q95_a / w1_q95_a),
        "analytic_q95_P": -math.log(0.05) / lambda_p,
        "analytic_world1_q95_A": -math.log(0.05) / lam_a1,
        "analytic_world2_q95_A": -math.log(0.05) / lam_a2,
        "analytic_ratio": lam_a1 / lam_a2,
    }
    arrays = {"a1": a1, "p1": p1, "a2": a2, "p2": p2}
    return metrics, arrays


def exp1_observational_equivalence(rng: np.random.Generator, n: int = 400_000) -> dict[str, float]:
    """Construct two distinct (F_A, F_C) worlds yielding identical observable F_P.

    Under conditional independence A _|_ C | X, the survival function satisfies:
        S_P(p) = S_A(p) * S_C(p).

    If A ~ Exp(lambda_A) and C ~ Exp(lambda_C), then P = min(A, C) ~ Exp(lambda_A + lambda_C).
    Any split with the same sum lambda_P = lambda_A + lambda_C produces the exact
    same observable distribution F_P while having arbitrarily different true upper
    quantiles q_0.95(A).
    """
    metrics, _ = _simulate_exp1(rng, n=n)
    return metrics


def _simulate_exp2(
    rng: np.random.Generator, n: int = 300_000
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Simulate Experiment 2 (Cases A, B, and C) and return metrics and arrays."""
    a = rng.uniform(0.0, 1.0, size=n)
    true_q95 = float(np.quantile(a, 0.95))

    # Case A: Heavy censoring strictly below q_0.95(A)
    p_below = a.copy()
    mask_below = (a < 0.95) & (rng.random(n) < 0.50)
    p_below[mask_below] = 0.0

    # Case B: Tiny overall censoring that crosses below q_0.95(A)
    p_above = a.copy()
    mask_above = (a >= 0.95) & (rng.random(n) < 0.60)
    p_above[mask_above] = rng.uniform(0.50, 0.90, size=int(mask_above.sum()))

    # Case C: Non-crossing upper-tail censoring (spawn child RNG to leave caller stream intact)
    rng_c = rng.spawn(1)[0] if hasattr(rng, "spawn") else np.random.default_rng(10_007)
    c_noncross = np.full(n, 2.0, dtype=float)
    mask_noncross = (a >= 0.97) & (rng_c.random(n) < 0.60)
    c_noncross[mask_noncross] = 0.955
    p_noncross = np.minimum(a, c_noncross)

    tail_mask = a >= 0.95
    case_c_tail_share = float(np.mean(c_noncross[tail_mask] < a[tail_mask]))

    metrics = {
        "n": float(n),
        "true_q95_A": true_q95,
        "caseA_curtail_share": float(mask_below.mean()),
        "caseA_q95_P": float(np.quantile(p_below, 0.95)),
        "caseB_curtail_share": float(mask_above.mean()),
        "caseB_q95_P": float(np.quantile(p_above, 0.95)),
        "caseC_curtail_share": float(mask_noncross.mean()),
        "caseC_tail_curtail_share": case_c_tail_share,
        "caseC_q95_P": float(np.quantile(p_noncross, 0.95)),
    }
    arrays = {
        "a": a,
        "p_caseA": p_below,
        "p_caseB": p_above,
        "p_caseC": p_noncross,
    }
    return metrics, arrays


def exp2_tail_censoring_condition(rng: np.random.Generator, n: int = 300_000) -> dict[str, float]:
    """Prove empirically that overall curtailment rate > 5% is NOT the condition.

    Let A ~ Uniform(0, 1), so true q_0.95(A) = 0.95.
    Case A (below-quantile censoring): 50% of all observations with A < 0.95 are
        curtailed down to 0, while no sample with A >= 0.95 is touched.
        Result: q_0.95(P) == q_0.95(A) despite massive ~47.5% overall curtailment.
    Case B (threshold-crossing tail censoring): 60% of samples with A >= 0.95 are
        curtailed to Uniform(0.50, 0.90), crossing strictly below 0.95.
        Result: Only ~3.0% of total samples are curtailed, yet q_0.95(P) collapses
        strictly below q_0.95(A).
    Case C (non-crossing upper-tail censoring): 60% of samples with A >= 0.97 are
        curtailed to C = 0.955 (strictly < A, yet strictly > 0.95).
        Result: Even censoring inside the upper tail leaves q_0.95(P) unchanged
        unless censoring pushes observations below the q_0.95 threshold.
    """
    metrics, _ = _simulate_exp2(rng, n=n)
    return metrics


def _iec_power_curve(wind_speed: np.ndarray, rated_kw: float = 2050.0) -> np.ndarray:
    """Smooth parametric approximation of a 2.05 MW turbine power curve."""
    # Cut-in ~ 3.0 m/s, inflection ~ 8.5 m/s, rated ~ 13.0 m/s, cut-out ~ 25.0 m/s
    raw = rated_kw / (1.0 + np.exp(-0.85 * (wind_speed - 8.5)))
    raw = np.where(wind_speed < 3.0, 0.0, raw)
    raw = np.where(wind_speed > 25.0, 0.0, raw)
    return np.clip(raw, 0.0, rated_kw)


def _simulate_exp3(
    rng: np.random.Generator, n: int = 120_000
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Simulate Experiment 3 and return both metrics and full arrays."""
    rated_kw = 2050.0
    v = rng.weibull(a=2.1, size=n) * 9.0
    v = np.clip(v, 0.2, 24.5)

    # Latent available power A_t with natural turbulence/air-density noise
    mean_curve = _iec_power_curve(v, rated_kw=rated_kw)
    noise_sd = np.where(
        v >= 3.0, 0.045 * rated_kw * np.minimum(mean_curve / rated_kw + 0.1, 1.0), 0.0
    )
    a = np.clip(mean_curve + rng.normal(0.0, noise_sd), 0.0, rated_kw)

    # Unobserved curtailment C_t:
    # 1) 8% unflagged zero-output stops
    # 2) In high-wind congestion (v >= 9.0 m/s), 45% of intervals face a cap at 45%–72% rated
    c = np.full(n, rated_kw * 1.2)
    stop_mask = rng.random(n) < 0.08
    c[stop_mask] = 0.0

    congestion_mask = (~stop_mask) & (v >= 9.0) & (rng.random(n) < 0.45)
    c[congestion_mask] = rng.uniform(
        0.45 * rated_kw, 0.72 * rated_kw, size=int(congestion_mask.sum())
    )

    p = np.minimum(a, c)

    # Evaluate in a high-wind, non-saturated ramp bin: v in [9.5, 10.5) m/s
    bin_mask = (v >= 9.5) & (v < 10.5)
    a_bin = a[bin_mask]
    p_bin = p[bin_mask]
    p_nonzero_bin = p_bin[p_bin > 1.0]

    true_q95 = float(np.quantile(a_bin, 0.95))
    true_q50 = float(np.quantile(a_bin, 0.50))
    naive_q50_all = float(np.quantile(p_bin, 0.50))
    naive_q95_all = float(np.quantile(p_bin, 0.95))
    naive_q95_nonzero = float(np.quantile(p_nonzero_bin, 0.95))

    true_exceed_true_q95 = float(np.mean(a_bin > true_q95))
    obs_exceed_true_q95 = float(np.mean(p_bin > true_q95))

    # Cut-in transition bin [2.5, 3.5) m/s: dropping zeros throws away genuine sub-cut-in zeros
    low_mask = (v >= 2.5) & (v < 3.5)
    a_low = a[low_mask]
    p_low = p[low_mask]
    p_low_nz = p_low[p_low > 1.0]
    true_low_q50 = float(np.quantile(a_low, 0.50))
    nz_low_q50 = float(np.quantile(p_low_nz, 0.50))

    false_exceed_on_true_a = float(np.mean(a_bin > naive_q95_all))

    metrics = {
        "bin_n": float(bin_mask.sum()),
        "bin_curtailed_share": float(np.mean(p_bin < a_bin - 1e-6)),
        "true_q50_kw": true_q50,
        "true_q95_kw": true_q95,
        "naive_q50_all_kw": naive_q50_all,
        "naive_q95_all_kw": naive_q95_all,
        "naive_q95_nonzero_kw": naive_q95_nonzero,
        "q95_underbias_all_pct": 100.0 * (naive_q95_all - true_q95) / true_q95,
        "true_exceed_rate_at_true_q95_pct": 100.0 * true_exceed_true_q95,
        "obs_exceed_rate_at_true_q95_pct": 100.0 * obs_exceed_true_q95,
        "true_A_exceed_rate_at_naive_q95_pct": 100.0 * false_exceed_on_true_a,
        "low_wind_true_q50_kw": true_low_q50,
        "low_wind_nonzero_q50_kw": nz_low_q50,
    }
    arrays = {
        "v": v,
        "a": a,
        "p": p,
        "stop_mask": stop_mask,
        "congestion_mask": congestion_mask,
    }
    return metrics, arrays


def exp3_wind_power_curve_failure(rng: np.random.Generator, n: int = 120_000) -> dict[str, float]:
    """Compare true available power vs naive quantile & zero-filtered estimators.

    Realistic regime-dependent grid curtailment:
    - High-wind grid congestion increases curtailment probability when v >= 9.0 m/s
      (positive dependence between A and curtailment severity).
    - Some unflagged zero-output downtime occurs across all wind speeds.
    - Status flag is frozen at 1 (a common SCADA telemetry failure).
    """
    metrics, _ = _simulate_exp3(rng, n=n)
    return metrics


# ---------------------------------------------------------------------------
# Public Kelmarsh SCADA + Status Adapter
# ---------------------------------------------------------------------------

KELMARSH_AUDIT_BINS: tuple[tuple[float, float], ...] = (
    (2.5, 3.5),
    (6.0, 7.0),
    (9.0, 10.0),
    (10.0, 11.0),
    (11.0, 12.0),
)


def _find_col(headers: Iterable[str], candidates: tuple[str, ...]) -> str | None:
    """Find column name matching candidates (exact match first, then substring)."""
    header_list = list(headers)
    lower_map = {h.strip().lower(): h for h in header_list}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for cand in candidates:
        for h_low, orig in lower_map.items():
            if cand in h_low:
                return orig
    return None


def _iter_header_and_rows(f: Iterable[str]) -> Iterator[str]:
    """Skip leading '#' metadata lines and yield the CSV header + remaining rows.

    Handles both real Greenbyte/Kelmarsh exports (where lines 1-9 are '#'
    metadata comments and line 10 is either '# Date and time,...' or an
    un-prefixed header) and plain CSV files without '#' prefixes.
    """
    for line in f:
        stripped = line.lstrip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            candidate = stripped[1:].lstrip()
            if "," not in candidate:
                continue
            low = candidate.lower()
            if (
                low.startswith(("date and time", "timestamp"))
                or candidate.count(",") >= 2
                or any(k in low for k in ("wind speed", "power", "status", "iec category"))
            ):
                yield candidate
                break
        elif "," in stripped:
            yield line
            break
    yield from f


def _parse_utc_timestamp(raw: str) -> float:
    """Parse an ISO-like UTC timestamp string into POSIX seconds."""
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.timestamp()


def _merge_intervals(intervals: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Merge possibly overlapping intervals into sorted disjoint (starts, ends) arrays."""
    if not intervals:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    intervals.sort()
    merged: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])
    arr = np.asarray(merged, dtype=float)
    return arr[:, 0], arr[:, 1]


def _intervals_overlap_scada(
    ts_arr: np.ndarray, starts: np.ndarray, ends: np.ndarray, step_sec: float = 600.0
) -> np.ndarray:
    """Return boolean mask where [ts, ts + step_sec) overlaps any sorted disjoint [s, e)."""
    if len(starts) == 0 or len(ts_arr) == 0:
        return np.zeros(len(ts_arr), dtype=bool)
    idx = np.searchsorted(starts, ts_arr + step_sec, side="left") - 1
    valid = idx >= 0
    out = np.zeros(len(ts_arr), dtype=bool)
    out[valid] = ends[idx[valid]] > ts_arr[valid]
    return out


def _load_status_intervals(
    status_csv_path: Path,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Load durational non-Full-Performance and Stop intervals from Status_Kelmarsh CSV."""
    if not status_csv_path.exists():
        raise FileNotFoundError(f"Status CSV file not found: {status_csv_path}")

    non_fp_intervals: list[tuple[float, float]] = []
    stop_intervals: list[tuple[float, float]] = []

    with status_csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(_iter_header_and_rows(f))
        if not reader.fieldnames:
            raise ValueError(f"Could not parse header in status CSV: {status_csv_path}")

        start_col = _find_col(reader.fieldnames, ("timestamp start", "start"))
        end_col = _find_col(reader.fieldnames, ("timestamp end", "end"))
        status_col = _find_col(reader.fieldnames, ("status",))
        iec_col = _find_col(reader.fieldnames, ("iec category",))
        if not start_col or not end_col or not iec_col:
            raise ValueError(
                f"Expected Timestamp start/end and IEC category columns; found {reader.fieldnames}"
            )

        for row in reader:
            end_raw = (row.get(end_col) or "").strip()
            if not end_raw or end_raw == "-":
                continue
            start_raw = (row.get(start_col) or "").strip()
            if not start_raw:
                continue
            try:
                t0 = _parse_utc_timestamp(start_raw)
                t1 = _parse_utc_timestamp(end_raw)
            except ValueError:
                continue
            if t1 <= t0:
                t1 = t0 + 1e-3

            status_val = (row.get(status_col) or "").strip() if status_col else ""
            iec_val = (row.get(iec_col) or "").strip()
            is_stop = status_val == "Stop"
            # Greenbyte Warning/Communication rows often leave IEC category blank across
            # multi-month periods without interrupting generation; treat explicit non-Full
            # Performance IEC categories or Status == 'Stop' as non-clean intervals.
            if is_stop or (iec_val != "" and iec_val != "Full Performance"):
                non_fp_intervals.append((t0, t1))
            if is_stop:
                stop_intervals.append((t0, t1))

    return _merge_intervals(non_fp_intervals), _merge_intervals(stop_intervals)


def _analyze_kelmarsh(
    csv_path: Path, status_csv_path: Path | None = None
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load Kelmarsh SCADA CSV, align optional status log, and compute bin audits."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(_iter_header_and_rows(f))
        if not reader.fieldnames:
            raise ValueError("Could not parse CSV header.")

        ts_col = _find_col(reader.fieldnames, ("date and time", "timestamp", "time"))
        ws_col = _find_col(reader.fieldnames, ("wind speed (m/s)", "wdsp_avg", "wind speed"))
        pw_col = _find_col(reader.fieldnames, ("power (kw)", "p_avg", "active power"))
        pp_col = _find_col(reader.fieldnames, ("potential power default pc (kw)",))
        if not ws_col or not pw_col:
            raise ValueError(
                f"Expected wind speed and power columns; found headers sample: {reader.fieldnames[:10]}"
            )
        if status_csv_path is not None and not ts_col:
            raise ValueError(
                f"Status alignment requires a timestamp column; found headers sample: {reader.fieldnames[:10]}"
            )

        ts_vals: list[float] = []
        ws_vals: list[float] = []
        pw_vals: list[float] = []
        pp_vals: list[float] = []

        for row in reader:
            try:
                w = float(row[ws_col])
                p = float(row[pw_col])
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(w) and math.isfinite(p)):
                continue

            if ts_col:
                ts_raw = (row.get(ts_col) or "").strip()
                if status_csv_path is not None:
                    try:
                        ts_num = _parse_utc_timestamp(ts_raw)
                    except ValueError:
                        continue
                    ts_vals.append(ts_num)
                else:
                    ts_vals.append(float(len(ws_vals)))
            else:
                ts_vals.append(float(len(ws_vals)))

            ws_vals.append(w)
            pw_vals.append(p)

            if pp_col:
                try:
                    pp_num = float(row[pp_col])
                except (TypeError, ValueError):
                    pp_num = float("nan")
                pp_vals.append(pp_num if math.isfinite(pp_num) else float("nan"))
            else:
                pp_vals.append(float("nan"))

    ts = np.asarray(ts_vals, dtype=float)
    ws = np.asarray(ws_vals, dtype=float)
    pw = np.asarray(pw_vals, dtype=float)
    pp = np.asarray(pp_vals, dtype=float)

    has_status = status_csv_path is not None
    if has_status:
        (nfp_s, nfp_e), (stp_s, stp_e) = _load_status_intervals(status_csv_path)
        is_non_fp = _intervals_overlap_scada(ts, nfp_s, nfp_e, step_sec=600.0)
        is_stop = _intervals_overlap_scada(ts, stp_s, stp_e, step_sec=600.0)
        is_clean = ~is_non_fp
    else:
        is_non_fp = np.zeros(len(ws), dtype=bool)
        is_stop = np.zeros(len(ws), dtype=bool)
        is_clean = np.ones(len(ws), dtype=bool)

    unflagged_low_v_ge_6: int | None = None
    if has_status and pp_col is not None:
        mask_unflagged = (
            (ws >= 6.0) & is_clean & np.isfinite(pp) & (pw > 1.0) & (pw < 0.85 * pp)
        )
        unflagged_low_v_ge_6 = int(mask_unflagged.sum())

    bins_out: list[dict[str, Any]] = []
    for lo, hi in KELMARSH_AUDIT_BINS:
        m = (ws >= lo) & (ws < hi)
        if m.sum() == 0:
            continue
        p_sub = pw[m]
        n_bin = int(m.sum())
        n_le_1 = int(np.sum(p_sub <= 1.0))
        pct_le_1 = 100.0 * float(np.mean(p_sub <= 1.0))
        q50_all, q95_all, q99_all = [float(x) for x in np.quantile(p_sub, [0.50, 0.95, 0.99])]
        p_gt1 = p_sub[p_sub > 1.0]
        q50_gt1 = float(np.quantile(p_gt1, 0.50)) if len(p_gt1) > 0 else float("nan")

        entry: dict[str, Any] = {
            "lo": lo,
            "hi": hi,
            "n": n_bin,
            "n_p_le_1": n_le_1,
            "pct_p_le_1": pct_le_1,
            "q50_all": q50_all,
            "q50_gt1": q50_gt1,
            "q95_all": q95_all,
            "q99_all": q99_all,
        }

        if has_status:
            mc = m & is_clean
            ms = m & is_stop
            p_clean = pw[mc]
            entry["n_clean"] = int(mc.sum())
            entry["n_stop"] = int(ms.sum())
            entry["pct_stop"] = 100.0 * float(np.mean(ms[m]))
            if len(p_clean) > 0:
                q50_clean, q95_clean = [float(x) for x in np.quantile(p_clean, [0.50, 0.95])]
                entry["q50_clean"] = q50_clean
                entry["q95_clean"] = q95_clean
                entry["obs_exceed_clean_q95_pct"] = 100.0 * float(np.mean(p_sub > q95_clean))
                entry["clean_exceed_naive_q95_pct"] = 100.0 * float(np.mean(p_clean > q95_all))
                entry["rem_clean_p_le_1"] = int(np.sum(p_clean <= 1.0))
            else:
                entry["q50_clean"] = float("nan")
                entry["q95_clean"] = float("nan")
                entry["obs_exceed_clean_q95_pct"] = float("nan")
                entry["clean_exceed_naive_q95_pct"] = float("nan")
                entry["rem_clean_p_le_1"] = 0

        bins_out.append(entry)

    audit: dict[str, Any] = {
        "file": csv_path.name,
        "status_file": status_csv_path.name if status_csv_path else None,
        "ws_col": ws_col,
        "pw_col": pw_col,
        "pp_col": pp_col,
        "n_rows": int(len(ws)),
        "n_clean": int(is_clean.sum()),
        "n_non_fp": int(is_non_fp.sum()),
        "n_stop": int(is_stop.sum()),
        "unflagged_low_output_v_ge_6": unflagged_low_v_ge_6,
        "bins": bins_out,
    }
    arrays = {
        "ws": ws,
        "pw": pw,
        "pp": pp,
        "is_clean": is_clean,
        "is_non_fp": is_non_fp,
        "is_stop": is_stop,
    }
    return audit, arrays


def inspect_kelmarsh_csv(
    csv_path: Path, status_csv_path: Path | None = None
) -> dict[str, Any]:
    """Lightweight diagnostic adapter for public Kelmarsh Wind Farm SCADA CSVs."""
    audit, _ = _analyze_kelmarsh(csv_path, status_csv_path=status_csv_path)
    _print_kelmarsh_audit(audit)
    return audit


def _print_kelmarsh_audit(audit: dict[str, Any]) -> None:
    """Print formatted summary of Kelmarsh SCADA and optional status alignment."""
    print(f"\n[Public SCADA Audit] {audit['file']}")
    print(
        f"  Parsed finite pairs: {audit['n_rows']:,} "
        f"(wind='{audit['ws_col']}', power='{audit['pw_col']}')"
    )
    if audit["status_file"] is not None:
        print(
            f"  Status alignment   : {audit['status_file']} -> "
            f"clean={audit['n_clean']:,}, non_FullPerf={audit['n_non_fp']:,}, "
            f"stop={audit['n_stop']:,}"
        )
        if audit["unflagged_low_output_v_ge_6"] is not None:
            print(
                f"  Unflagged low output (v>=6 m/s, clean, 1 < P < 0.85*PC): "
                f"{audit['unflagged_low_output_v_ge_6']:,} rows"
            )

    for b in audit["bins"]:
        base = (
            f"  Bin [{b['lo']:4.1f}, {b['hi']:4.1f}) m/s | n={b['n']:6,d} | "
            f"P<=1kW: {b['n_p_le_1']:4,d} ({b['pct_p_le_1']:5.2f}%) | "
            f"q50_all={b['q50_all']:6.1f} | q50_gt1={b['q50_gt1']:6.1f} | "
            f"q95_all={b['q95_all']:6.1f} | q99_all={b['q99_all']:6.1f} kW"
        )
        print(base)
        if audit["status_file"] is not None:
            print(
                f"    -> clean={b['n_clean']:5,d} (stop={b['n_stop']:3,d}, {b['pct_stop']:5.2f}%) | "
                f"rem_clean_P<=1={b['rem_clean_p_le_1']:4,d} | "
                f"q50_clean={b['q50_clean']:6.1f} | q95_clean={b['q95_clean']:6.1f} kW | "
                f"P(all>q95_clean)={b['obs_exceed_clean_q95_pct']:5.2f}% | "
                f"P(clean>q95_all)={b['clean_exceed_naive_q95_pct']:5.2f}%"
            )


# ---------------------------------------------------------------------------
# Publication-grade Figure Rendering (Lazy matplotlib import)
# ---------------------------------------------------------------------------

PALETTE = {
    "navy": "#1B365D",
    "teal": "#007788",
    "crimson": "#C44536",
    "amber": "#D97706",
    "slate": "#64748B",
    "grid": "#CBD5E1",
}


def _apply_style(plt: Any) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.6,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.8,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "legend.framealpha": 0.94,
        }
    )


def _save_fig1(
    plt: Any, out_path: Path, r1: dict[str, float], arr1: dict[str, np.ndarray]
) -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.6, 4.6), constrained_layout=True)

    # Left: Observable survival S_P(p)
    p1_sorted = np.sort(arr1["p1"])
    p2_sorted = np.sort(arr1["p2"])
    x_l = np.linspace(0.0, 5.0, 400)
    sp1 = 1.0 - np.searchsorted(p1_sorted, x_l, side="right") / len(p1_sorted)
    sp2 = 1.0 - np.searchsorted(p2_sorted, x_l, side="right") / len(p2_sorted)

    ax_l.plot(x_l, sp1, color=PALETTE["navy"], lw=2.6, label=r"World 1: $S_P(p)$ ($\lambda_A=0.85,\ \lambda_C=0.15$)")
    ax_l.plot(x_l, sp2, color=PALETTE["teal"], lw=2.0, ls="--", label=r"World 2: $S_P(p)$ ($\lambda_A=0.40,\ \lambda_C=0.60$)")
    ax_l.axhline(0.05, color=PALETTE["slate"], lw=1.0, ls=":")
    q95_p = 0.5 * (r1["world1_q95_P"] + r1["world2_q95_P"])
    ax_l.plot([q95_p], [0.05], marker="o", color=PALETTE["teal"], ms=6, zorder=5)
    ax_l.annotate(
        f"Both worlds overlap\n$q_{{0.95}}(P) \\approx {q95_p:.2f}$\nKS = {r1['ks_distance_P1_vs_P2']:.5f}",
        xy=(q95_p, 0.05),
        xytext=(2.35, 0.34),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1"),
        arrowprops=dict(arrowstyle="->", color=PALETTE["slate"], lw=1.1),
    )
    ax_l.set_title("Observable Metered Power Survival $S_P(p)$")
    ax_l.set_xlabel("Metered power $p$")
    ax_l.set_ylabel(r"Survival probability $\mathbb{P}(P > p)$")
    ax_l.set_xlim(0.0, 5.0)
    ax_l.set_ylim(-0.02, 1.03)
    ax_l.legend(loc="upper right")

    # Right: Latent survival S_A(a)
    a1_sorted = np.sort(arr1["a1"])
    a2_sorted = np.sort(arr1["a2"])
    x_r = np.linspace(0.0, 10.5, 450)
    sa1 = 1.0 - np.searchsorted(a1_sorted, x_r, side="right") / len(a1_sorted)
    sa2 = 1.0 - np.searchsorted(a2_sorted, x_r, side="right") / len(a2_sorted)

    ax_r.plot(x_r, sa1, color=PALETTE["navy"], lw=2.3, label=r"World 1: $S_A(a)$ ($\lambda_A=0.85$)")
    ax_r.plot(x_r, sa2, color=PALETTE["crimson"], lw=2.3, label=r"World 2: $S_A(a)$ ($\lambda_A=0.40$)")
    ax_r.axhline(0.05, color=PALETTE["slate"], lw=1.0, ls=":")

    q1_a = r1["world1_q95_A"]
    q2_a = r1["world2_q95_A"]
    ax_r.plot([q1_a, q2_a], [0.05, 0.05], "o", color=PALETTE["crimson"], ms=6, zorder=5)
    ax_r.plot([q1_a, q1_a], [0.05, 0.13], color=PALETTE["navy"], lw=0.9, ls=":")
    ax_r.plot([q2_a, q2_a], [0.05, 0.13], color=PALETTE["crimson"], lw=0.9, ls=":")
    ax_r.annotate(
        "",
        xy=(q2_a, 0.105),
        xytext=(q1_a, 0.105),
        arrowprops=dict(arrowstyle="<->", color=PALETTE["crimson"], lw=1.6),
    )
    ax_r.text(
        0.5 * (q1_a + q2_a),
        0.135,
        f"{r1['true_q95_ratio_w2_over_w1']:.2f}× gap\n({q1_a:.2f} vs {q2_a:.2f})",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#FECACA"),
    )
    ax_r.set_title("Latent Available Power Survival $S_A(a)$")
    ax_r.set_xlabel("Latent available power $a$")
    ax_r.set_ylabel(r"Survival probability $\mathbb{P}(A > a)$")
    ax_r.set_xlim(0.0, 10.5)
    ax_r.set_ylim(-0.02, 1.03)
    ax_r.legend(loc="upper right")

    fig.suptitle(
        "Experiment 1: Observational Equivalence Under Unlabeled One-Sided Censoring",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _save_fig2(
    plt: Any, out_path: Path, r2: dict[str, float], arr2: dict[str, np.ndarray]
) -> None:
    fig = plt.figure(figsize=(11.8, 4.9), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.0])
    ax_cdf = fig.add_subplot(gs[:, 0])
    ax_top = fig.add_subplot(gs[0, 1])
    ax_bot = fig.add_subplot(gs[1, 1])

    grid = np.linspace(0.85, 1.0, 500)
    n = len(arr2["a"])

    def _ecdf(vals: np.ndarray) -> np.ndarray:
        return np.searchsorted(np.sort(vals), grid, side="right") / n

    ax_cdf.plot(grid, _ecdf(arr2["a"]), color=PALETTE["slate"], lw=2.8, alpha=0.55, label=r"True $A \sim \mathrm{Uniform}(0,1)$")
    ax_cdf.plot(grid, _ecdf(arr2["p_caseA"]), color=PALETTE["teal"], lw=2.0, ls="-", label=f"Case A: below-0.95 cut ($q_{{0.95}}={r2['caseA_q95_P']:.3f}$)")
    ax_cdf.plot(grid, _ecdf(arr2["p_caseC"]), color=PALETTE["amber"], lw=2.1, ls="--", label=f"Case C: non-crossing tail cut ($q_{{0.95}}={r2['caseC_q95_P']:.3f}$)")
    ax_cdf.plot(grid, _ecdf(arr2["p_caseB"]), color=PALETTE["crimson"], lw=2.2, ls="-", label=f"Case B: threshold-crossing cut ($q_{{0.95}}={r2['caseB_q95_P']:.3f}$)")

    ax_cdf.axhline(0.95, color=PALETTE["navy"], lw=1.0, ls=":")
    ax_cdf.axvline(0.95, color=PALETTE["slate"], lw=0.9, ls=":")
    ax_cdf.plot([r2["caseB_q95_P"], r2["true_q95_A"]], [0.95, 0.95], "o", color=PALETTE["navy"], ms=5, zorder=5)
    ax_cdf.annotate(
        f"Case B crosses below 0.95\n$q_{{0.95}}(P)={r2['caseB_q95_P']:.3f}$",
        xy=(r2["caseB_q95_P"], 0.95),
        xytext=(0.862, 0.968),
        fontsize=8.5,
        color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#FECACA"),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.1),
    )
    ax_cdf.annotate(
        "Case C step at $C=0.955 > 0.95$\n($q_{0.95}$ untouched)",
        xy=(0.955, 0.97),
        xytext=(0.865, 0.908),
        fontsize=8.3,
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#FDE68A"),
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=1.1),
    )
    ax_cdf.set_title("Empirical CDFs Zoomed Near Upper Tail $[0.85, 1.00]$")
    ax_cdf.set_xlabel("Output level $p$")
    ax_cdf.set_ylabel(r"Empirical CDF $\hat{F}(p)$")
    ax_cdf.set_xlim(0.85, 1.002)
    ax_cdf.set_ylim(0.845, 1.005)
    ax_cdf.legend(loc="lower right", fontsize=8.2)

    # Right top: Overall curtailment share vs upper-tail share
    labels = ["Case A\n(below 0.95)", "Case C\n(tail >=0.97->0.955)", "Case B\n(crosses <0.95)"]
    shares = [
        100.0 * r2["caseA_curtail_share"],
        100.0 * r2["caseC_curtail_share"],
        100.0 * r2["caseB_curtail_share"],
    ]
    colors = [PALETTE["teal"], PALETTE["amber"], PALETTE["crimson"]]
    y_pos = np.arange(len(labels))
    bars = ax_top.barh(y_pos, shares, color=colors, height=0.55)
    ax_top.set_yticks(y_pos)
    ax_top.set_yticklabels(labels, fontsize=8.6)
    ax_top.invert_yaxis()
    ax_top.set_xlim(0.0, 62.0)
    ax_top.set_title("Overall Curtailed Share (%)")
    for idx, (bar, val) in enumerate(zip(bars, shares)):
        extra = (
            f" ({100*r2['caseC_tail_curtail_share']:.0f}% of A>=0.95)"
            if idx == 1
            else ""
        )
        ax_top.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%{extra}", va="center", fontsize=8.5)

    # Right bottom: Shift in q95(P) - true q95(A)
    shifts = [
        r2["caseA_q95_P"] - r2["true_q95_A"],
        r2["caseC_q95_P"] - r2["true_q95_A"],
        r2["caseB_q95_P"] - r2["true_q95_A"],
    ]
    bars_s = ax_bot.barh(y_pos, shifts, color=colors, height=0.55)
    ax_bot.axvline(0.0, color=PALETTE["navy"], lw=1.0)
    ax_bot.set_yticks(y_pos)
    ax_bot.set_yticklabels(labels, fontsize=8.6)
    ax_bot.invert_yaxis()
    ax_bot.set_xlim(-0.042, 0.012)
    ax_bot.set_title(r"Bias in $q_{0.95}(P) - q_{0.95}(A)$")
    for bar, val in zip(bars_s, shifts):
        if val < -0.005:
            ax_bot.text(val + 0.001, bar.get_y() + bar.get_height() / 2, f"{val:+.4f}", va="center", ha="left", color="white", fontweight="bold", fontsize=8.5)
        else:
            ax_bot.text(0.0012, bar.get_y() + bar.get_height() / 2, f"{val:+.4f} (unmoved)", va="center", ha="left", fontsize=8.4)

    fig.suptitle(
        "Experiment 2: Overall Curtailment Share > 5% Is Neither Necessary Nor Sufficient",
        fontsize=12.3,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _binned_quantiles(
    ws: np.ndarray, vals: np.ndarray, edges: np.ndarray, qs: tuple[float, ...], min_n: int = 30
) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    centers: list[float] = []
    out: dict[float, list[float]] = {q: [] for q in qs}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ws >= lo) & (ws < hi)
        if int(m.sum()) < min_n:
            continue
        centers.append(0.5 * (lo + hi))
        q_vals = np.quantile(vals[m], qs)
        for q, v in zip(qs, np.atleast_1d(q_vals)):
            out[q].append(float(v))
    return np.asarray(centers), {q: np.asarray(v) for q, v in out.items()}


def _save_fig3(
    plt: Any, out_path: Path, r3: dict[str, float], arr3: dict[str, np.ndarray]
) -> None:
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(12.0, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0]}, constrained_layout=True
    )

    v = arr3["v"]
    a = arr3["a"]
    p = arr3["p"]
    stop_m = arr3["stop_mask"]
    cong_m = arr3["congestion_mask"]
    unc_m = (~stop_m) & (~cong_m)

    plot_rng = np.random.default_rng(7)

    def _sample(mask: np.ndarray, max_pts: int) -> np.ndarray:
        idx = np.flatnonzero(mask)
        if len(idx) > max_pts:
            idx = plot_rng.choice(idx, size=max_pts, replace=False)
        return idx

    iu = _sample(unc_m, 2200)
    ic = _sample(cong_m, 900)
    is_ = _sample(stop_m, 450)

    ax_l.scatter(v[iu], p[iu], s=7, alpha=0.25, color=PALETTE["slate"], edgecolors="none", label="Unconstrained ($P = A$)")
    ax_l.scatter(v[ic], p[ic], s=9, alpha=0.45, color=PALETTE["amber"], edgecolors="none", label="High-wind partial cap ($v \\geq 9$ m/s)")
    ax_l.scatter(v[is_], p[is_], s=10, alpha=0.60, color=PALETTE["crimson"], edgecolors="none", label="Unflagged zero-output stop (8%)")

    edges = np.arange(0.5, 24.5, 0.5)
    c_a, q_a = _binned_quantiles(v, a, edges, (0.95,), min_n=30)
    c_p, q_p = _binned_quantiles(v, p, edges, (0.95,), min_n=30)
    ax_l.plot(c_a, q_a[0.95], color=PALETTE["navy"], lw=2.3, label=r"True $q_{0.95}(A \mid v)$")
    ax_l.plot(c_p, q_p[0.95], color=PALETTE["crimson"], lw=2.2, ls="--", label=r"Naive $q_{0.95}(P \mid v)$")

    ax_l.axvspan(9.5, 10.5, color=PALETTE["teal"], alpha=0.14)
    ax_l.annotate(
        f"Eval bin [9.5, 10.5) m/s ({100*r3['bin_curtailed_share']:.1f}% curtailed)\n"
        f"True $q_{{0.95}}(A) = {r3['true_q95_kw']:,.1f}$ kW (obs exceed: {r3['obs_exceed_rate_at_true_q95_pct']:.2f}%)\n"
        f"Naive $q_{{0.95}}(P) = {r3['naive_q95_all_kw']:,.1f}$ kW (clean exceed: {r3['true_A_exceed_rate_at_naive_q95_pct']:.2f}%)",
        xy=(9.85, r3["true_q95_kw"]),
        xytext=(0.45, 1600.0),
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1"),
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=1.2),
    )
    ax_l.set_title("2.05 MW Synthetic SCADA Under Unlabeled Congestion")
    ax_l.set_xlabel("Wind speed $v$ (m/s)")
    ax_l.set_ylabel("Active power (kW)")
    ax_l.set_xlim(0.0, 24.5)
    ax_l.set_ylim(-60.0, 2220.0)
    ax_l.legend(loc="lower right", fontsize=8.0)

    # Right: Cut-in transition zoom [1.5, 5.5] m/s using 1.0 m/s bins centered on [2.5, 3.5)
    edges_z = np.arange(1.5, 6.5, 1.0)
    cz_a, qz_a = _binned_quantiles(v, a, edges_z, (0.50,), min_n=30)
    cz_p, qz_p = _binned_quantiles(v, p, edges_z, (0.50,), min_n=30)
    nz = p > 1.0
    cz_nz, qz_nz = _binned_quantiles(v[nz], p[nz], edges_z, (0.50,), min_n=20)

    ax_r.axvspan(2.5, 3.5, color=PALETTE["teal"], alpha=0.14)
    ax_r.plot(cz_a, qz_a[0.50], "o-", color=PALETTE["navy"], lw=2.2, ms=6, label=r"True $q_{0.50}(A \mid v)$")
    ax_r.plot(cz_p, qz_p[0.50], "s--", color=PALETTE["slate"], lw=1.8, ms=5, label=r"Observed all-rows $q_{0.50}(P \mid v)$")
    ax_r.plot(cz_nz, qz_nz[0.50], "^-", color=PALETTE["crimson"], lw=2.2, ms=6, label=r"Naive $P > 1$ kW $q_{0.50}(P \mid v)$")

    ratio = r3["low_wind_nonzero_q50_kw"] / r3["low_wind_true_q50_kw"]
    ax_r.annotate(
        f"Bin [2.5, 3.5) m/s:\nTrue $q_{{0.50}} = {r3['low_wind_true_q50_kw']:.1f}$ kW\n"
        f"Filtered $P>1$ kW $= {r3['low_wind_nonzero_q50_kw']:.1f}$ kW\n({ratio:.1f}× upward distortion)",
        xy=(3.0, r3["low_wind_nonzero_q50_kw"]),
        xytext=(1.62, 84.0),
        fontsize=8.4,
        color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#FECACA"),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.2),
    )
    ax_r.set_title("Cut-In Zoom [1.5, 5.5] m/s: Zero-Filter Bias")
    ax_r.set_xlabel("Wind speed $v$ (m/s)")
    ax_r.set_ylabel("Median power $q_{0.50}$ (kW)")
    ax_r.set_xlim(1.5, 5.5)
    ax_r.set_ylim(-5.0, 148.0)
    ax_r.legend(loc="upper left", fontsize=8.1)

    fig.suptitle(
        "Experiment 3: Quantile Exceedance Inversion & Cut-In Zero-Filter Distortion",
        fontsize=12.3,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _save_fig4(
    plt: Any, out_path: Path, audit: dict[str, Any], arrays: dict[str, np.ndarray]
) -> None:
    ws = arrays["ws"]
    pw = arrays["pw"]
    is_clean = arrays["is_clean"]
    is_stop = arrays["is_stop"]
    is_other_nfp = arrays["is_non_fp"] & (~is_stop)
    has_status = audit["status_file"] is not None

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(12.4, 5.1), gridspec_kw={"width_ratios": [1.38, 1.0]}, constrained_layout=True
    )

    plot_rng = np.random.default_rng(11)

    def _sample(mask: np.ndarray, max_pts: int) -> np.ndarray:
        idx = np.flatnonzero(mask)
        if len(idx) > max_pts:
            idx = plot_rng.choice(idx, size=max_pts, replace=False)
        return idx

    if has_status:
        ic = _sample(is_clean, 4500)
        io = _sample(is_other_nfp, 1800)
        is_ = _sample(is_stop, 2000)
        ax_l.scatter(ws[ic], pw[ic], s=6, alpha=0.28, color=PALETTE["slate"], edgecolors="none", label="Status-clean")
        ax_l.scatter(ws[io], pw[io], s=8, alpha=0.45, color=PALETTE["amber"], edgecolors="none", label="Other non-Full Performance")
        ax_l.scatter(ws[is_], pw[is_], s=9, alpha=0.60, color=PALETTE["crimson"], edgecolors="none", label="Logged Stop")
    else:
        ia = _sample(np.ones(len(ws), dtype=bool), 5500)
        ax_l.scatter(ws[ia], pw[ia], s=6, alpha=0.30, color=PALETTE["slate"], edgecolors="none", label="Observed SCADA")

    edges = np.arange(0.0, 24.5, 0.5)
    c_all, q_all = _binned_quantiles(ws, pw, edges, (0.50, 0.95, 0.99), min_n=25)
    ax_l.plot(c_all, q_all[0.50], color=PALETTE["teal"], lw=2.0, ls="--", label="Binned $q_{0.50}$ (all rows)")
    ax_l.plot(c_all, q_all[0.95], color=PALETTE["navy"], lw=2.2, label="Binned $q_{0.95}$ (all rows)")
    ax_l.plot(c_all, q_all[0.99], color="#334155", lw=1.6, ls=":", label="Binned $q_{0.99}$ (all rows)")

    # Locate [11.0, 12.0) bin for exact callout pointing to Logged Stop band at P ≈ 0
    b11 = next((b for b in audit["bins"] if b["lo"] == 11.0 and b["hi"] == 12.0), None)
    if b11 is not None:
        if has_status:
            diff_kw = b11["q95_all"] - b11["q95_clean"]
            diff_pct = 100.0 * diff_kw / b11["q95_clean"]
            callout = (
                f"11–12 m/s (n={b11['n']:,}):\n"
                f"{b11['pct_p_le_1']:.1f}% $P\\leq 1$ kW ({b11['pct_stop']:.1f}% stopped)\n"
                f"$q_{{0.95}}$ drops {diff_kw:+.1f} kW ({diff_pct:+.2f}%),\n"
                f"clean-day exceed: 5.0% → {b11['clean_exceed_naive_q95_pct']:.2f}%"
            )
        else:
            callout = (
                f"11–12 m/s (n={b11['n']:,}):\n"
                f"{b11['pct_p_le_1']:.1f}% $P\\leq 1$ kW\n"
                f"$q_{{0.95}}={b11['q95_all']:,.1f}$ kW"
            )
        ax_l.annotate(
            callout,
            xy=(11.5, 18.0),
            xytext=(0.45, 1600.0),
            fontsize=8.1,
            bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec="#FECACA"),
            arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.4),
        )

    ax_l.set_title("Panel A: Kelmarsh 6 (2021) SCADA & Logged Outages")
    ax_l.set_xlabel("Wind speed (m/s)")
    ax_l.set_ylabel("Active power (kW)")
    ax_l.set_xlim(0.0, 23.5)
    ax_l.set_ylim(-90.0, 2240.0)
    ax_l.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), fontsize=8.0)

    # Panel B: Cut-in transition [1.5, 5.5] m/s zoom using 1.0 m/s bins centered on [2.5, 3.5)
    edges_z = np.arange(1.5, 6.5, 1.0)
    cz_all, qz_all = _binned_quantiles(ws, pw, edges_z, (0.50,), min_n=25)
    nz = pw > 1.0
    cz_nz, qz_nz = _binned_quantiles(ws[nz], pw[nz], edges_z, (0.50,), min_n=20)

    ax_r.axvspan(2.5, 3.5, color=PALETTE["teal"], alpha=0.14)
    ax_r.plot(cz_all, qz_all[0.50], "s--", color=PALETTE["slate"], lw=2.0, ms=5, label="All-rows $q_{0.50}$")
    if has_status:
        cz_cln, qz_cln = _binned_quantiles(ws[is_clean], pw[is_clean], edges_z, (0.50,), min_n=25)
        ax_r.plot(cz_cln, qz_cln[0.50], "o-", color=PALETTE["teal"], lw=2.3, ms=6, label="Status-clean $q_{0.50}$ (zeros kept)")
    ax_r.plot(cz_nz, qz_nz[0.50], "^-", color=PALETTE["crimson"], lw=2.3, ms=6, label="Naive $P > 1$ kW $q_{0.50}$")

    b25 = next((b for b in audit["bins"] if b["lo"] == 2.5 and b["hi"] == 3.5), None)
    if b25 is not None:
        r_all = b25["q50_gt1"] / b25["q50_all"]
        if has_status:
            r_cln = b25["q50_gt1"] / b25["q50_clean"]
            txt = (
                f"[2.5, 3.5) m/s:\n"
                f"Naive $P>1$ kW: {b25['q50_gt1']:.1f} kW\n"
                f"Status-clean: {b25['q50_clean']:.1f} kW ({r_cln:.2f}×)\n"
                f"All rows: {b25['q50_all']:.1f} kW ({r_all:.2f}×)"
            )
        else:
            txt = (
                f"[2.5, 3.5) m/s:\n"
                f"Naive $P>1$ kW: {b25['q50_gt1']:.1f} kW\n"
                f"All rows: {b25['q50_all']:.1f} kW ({r_all:.2f}×)"
            )
        ax_r.annotate(
            txt,
            xy=(3.0, b25["q50_gt1"]),
            xytext=(1.62, 165.0),
            fontsize=8.3,
            color=PALETTE["crimson"],
            bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#FECACA"),
            arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.2),
        )

    ax_r.set_title("Panel B: Cut-In Transition [1.5, 5.5] m/s")
    ax_r.set_xlabel("Wind speed (m/s)")
    ax_r.set_ylabel("Median power $q_{0.50}$ (kW)")
    ax_r.set_xlim(1.5, 5.5)
    ax_r.set_ylim(-10.0, 290.0)
    ax_r.legend(loc="upper left", fontsize=8.0)

    fig.suptitle(
        "Empirical Audit: Kelmarsh Turbine 6 (2021, Zenodo CC-BY-4.0)",
        fontsize=12.3,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_figures(
    fig_dir: Path,
    r1: dict[str, float],
    arr1: dict[str, np.ndarray],
    r2: dict[str, float],
    arr2: dict[str, np.ndarray],
    r3: dict[str, float],
    arr3: dict[str, np.ndarray],
    kelmarsh_audit: dict[str, Any] | None = None,
    kelmarsh_arrays: dict[str, np.ndarray] | None = None,
) -> list[Path]:
    """Generate publication-grade PNG figures using lazy matplotlib import."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _apply_style(plt)
    fig_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    p1 = fig_dir / "fig1_observational_equivalence.png"
    _save_fig1(plt, p1, r1, arr1)
    written.append(p1)

    p2 = fig_dir / "fig2_threshold_crossing_censoring.png"
    _save_fig2(plt, p2, r2, arr2)
    written.append(p2)

    p3 = fig_dir / "fig3_wind_power_curve_failure.png"
    _save_fig3(plt, p3, r3, arr3)
    written.append(p3)

    if kelmarsh_audit is not None and kelmarsh_arrays is not None:
        p4 = fig_dir / "fig4_kelmarsh_empirical_scada.png"
        _save_fig4(plt, p4, kelmarsh_audit, kelmarsh_arrays)
        written.append(p4)

    return written


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="One-sided censoring identifiability demo.")
    parser.add_argument(
        "--kelmarsh-csv",
        type=Path,
        default=None,
        help="Optional path to a public Kelmarsh SCADA CSV (CC-BY-4.0).",
    )
    parser.add_argument(
        "--kelmarsh-status-csv",
        type=Path,
        default=None,
        help="Optional path to companion Kelmarsh Status CSV for clean-window alignment.",
    )
    parser.add_argument(
        "--save-figures",
        type=Path,
        default=None,
        help="Optional output directory to save publication-grade 200-DPI PNG figures.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    r1, arr1 = _simulate_exp1(rng)
    print("=== Experiment 1: Observational Equivalence (Identical F_P, Different F_A) ===")
    print(f"  Samples per world        : {int(r1['n']):,}")
    print(
        f"  Observable q95(P)        : World 1 = {r1['world1_q95_P']:.4f} | "
        f"World 2 = {r1['world2_q95_P']:.4f} (analytic = {r1['analytic_q95_P']:.4f})"
    )
    print(f"  KS distance(F_P1, F_P2)  : {r1['ks_distance_P1_vs_P2']:.5f} (observationally identical)")
    print(
        f"  True latent q95(A)       : World 1 = {r1['world1_q95_A']:.4f} (analytic {r1['analytic_world1_q95_A']:.4f}) | "
        f"World 2 = {r1['world2_q95_A']:.4f} (analytic {r1['analytic_world2_q95_A']:.4f})"
    )
    print(
        f"  True q95(A) ratio W2/W1  : {r1['true_q95_ratio_w2_over_w1']:.2f}x "
        f"(analytic {r1['analytic_ratio']:.3f}x) gap hidden behind identical P"
    )

    r2, arr2 = _simulate_exp2(rng)
    print("\n=== Experiment 2: Overall Curtailment Share vs Tail-Crossing Condition ===")
    print(f"  True q95(A)              : {r2['true_q95_A']:.5f} (n={int(r2['n']):,})")
    print(
        f"  Case A (below-q95 cut)   : curtailed = {100*r2['caseA_curtail_share']:5.2f}% -> "
        f"q95(P) = {r2['caseA_q95_P']:.5f} (unchanged!)"
    )
    print(
        f"  Case B (crossing cut)    : curtailed = {100*r2['caseB_curtail_share']:5.2f}% -> "
        f"q95(P) = {r2['caseB_q95_P']:.5f} (strictly biased down!)"
    )
    print(
        f"  Case C (non-cross tail)  : overall = {100*r2['caseC_curtail_share']:5.2f}% "
        f"(tail A>=0.95 share = {100*r2['caseC_tail_curtail_share']:5.2f}%) -> "
        f"q95(P) = {r2['caseC_q95_P']:.5f} (unchanged!)"
    )

    r3, arr3 = _simulate_exp3(rng)
    print("\n=== Experiment 3: Wind Power Curve Under Unlabeled Grid Congestion ===")
    print(
        f"  Ramp bin [9.5,10.5)m/s   : n={int(r3['bin_n']):,}, "
        f"actual curtailed share = {100*r3['bin_curtailed_share']:.2f}%"
    )
    print(f"  True latent q95(A)       : {r3['true_q95_kw']:.1f} kW (q50 = {r3['true_q50_kw']:.1f} kW)")
    print(
        f"  Naive q95(P) [all rows]  : {r3['naive_q95_all_kw']:.1f} kW "
        f"(q50 = {r3['naive_q50_all_kw']:.1f} kW, {r3['q95_underbias_all_pct']:+.2f}% bias)"
    )
    print(f"  Naive q95(P) [P > 1 kW]  : {r3['naive_q95_nonzero_kw']:.1f} kW")
    print(
        f"  P(A > true q95(A))       : {r3['true_exceed_rate_at_true_q95_pct']:.2f}% (nominal 5%)"
    )
    print(
        f"  P(P > true q95(A))       : {r3['obs_exceed_rate_at_true_q95_pct']:.2f}% "
        f"(strictly <= 5%, NOT == 5%)"
    )
    print(
        f"  P(true A > naive q95(P)) : {r3['true_A_exceed_rate_at_naive_q95_pct']:.2f}% "
        f"(inflated exceedance on unconstrained days)"
    )
    print(
        f"  Cut-in [2.5,3.5)m/s q50  : true = {r3['low_wind_true_q50_kw']:.1f} kW vs "
        f"zero-filtered = {r3['low_wind_nonzero_q50_kw']:.1f} kW"
    )

    kelmarsh_audit: dict[str, Any] | None = None
    kelmarsh_arrays: dict[str, np.ndarray] | None = None
    if args.kelmarsh_csv is not None:
        kelmarsh_audit, kelmarsh_arrays = _analyze_kelmarsh(
            args.kelmarsh_csv, status_csv_path=args.kelmarsh_status_csv
        )
        _print_kelmarsh_audit(kelmarsh_audit)

    if args.save_figures is not None:
        saved = save_figures(
            args.save_figures,
            r1,
            arr1,
            r2,
            arr2,
            r3,
            arr3,
            kelmarsh_audit=kelmarsh_audit,
            kelmarsh_arrays=kelmarsh_arrays,
        )
        print("\n[Figures Saved]")
        for path in saved:
            print(f"  {path}")


if __name__ == "__main__":
    main()
