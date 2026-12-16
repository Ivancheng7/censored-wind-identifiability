# Why Wind Available Power Cannot Be Identified from Metered Output Alone: Unlabeled One-Sided Censoring in Renewable SCADA Data

> **Abstract.** In renewable power trading, settlement auditing, and asset monitoring, engineers often estimate a wind turbine's *available power*—the output it would have produced absent grid curtailment, derating, or downtime—by fitting conditional upper quantiles (e.g., $q_{0.95}(P \mid v)$) or filtering out zero-output rows from historical SCADA records. This note proves from first principles why that target is **not point-identified** when dispatch caps and censoring indicators are unobserved: metered power identifies only a sharp, distribution-free lower bound on any conditional quantile. We derive the exact threshold-crossing condition governing downward quantile bias (separating bias from non-identifiability), illustrate two pipeline failure modes in a synthetic congestion benchmark, and audit the predictions on one full year of public Kelmarsh Wind Farm SCADA data (2021, CC BY 4.0). All experiments and figures are reproducible via [`demo.py`](demo.py) and tested in [`tests/test_demo.py`](tests/test_demo.py).

---

## 1. The Problem: Metered Power Is a Minimum, Not a Direct Measurement

At timestamp $t$, for a wind turbine (or wind farm) under observable meteorological covariates $X_t$ (such as nacelle wind speed, air density, and yaw misalignment), three quantities govern observed output:

| Symbol | Quantity | Observable in basic SCADA? |
|---|---|---|
| $A_t$ | **Latent available power**: unconstrained output under normal operation without curtailment, derating, or outage | No (target estimand) |
| $C_t$ | **Effective dispatch cap**: grid curtailment setpoint, feeder constraint, derating ceiling, or $0$ during downtime | Often missing or unaligned |
| $P_t$ | **Metered active power**: realized electrical generation recorded at the meter | Yes |

Because curtailment, derating, and outages can only restrict generation below what the wind resource supports, metered power satisfies the structural equation

$$
P_t = \min(A_t, C_t), \qquad C_t \ge 0.
$$

This resembles classical right-censoring in survival analysis (Kaplan & Meier, 1958), but operational wind SCADA is strictly less informative:

- In survival analysis, one observes both $Y_t = \min(T_t, C_t)$ and the censoring indicator $\delta_t = \mathbf{1}\{T_t \le C_t\}$, which identifies the distribution of $T_t$ under independent censoring.
- In basic wind SCADA tables, neither $C_t$ nor a reliable indicator $\delta_t = \mathbf{1}\{A_t \le C_t\}$ is recorded inline; status logs often reside in separate event tables, freeze at a default code, or miss external grid dispatch caps altogether.

When both $C_t$ and $\delta_t$ are unobserved, recovering $A_t$ is blocked not by model capacity—no neural network or gradient-boosted tree can bypass it—but by a missing-information boundary.

---

## 2. Formal Non-Identifiability and the Distribution-Free Lower Bound

Fix covariates $X_t = x$, and let $F_A(\cdot \mid x)$, $F_C(\cdot \mid x)$, and $F_P(\cdot \mid x)$ be the conditional CDFs of $A_t$, $C_t$, and $P_t$, with survival functions $S_A = 1 - F_A$, $S_C = 1 - F_C$, and $S_P = 1 - F_P$.

### 2.1 Observational Equivalence Under Independence

Even under conditional independence ($A_t \perp C_t \mid X_t = x$), the event $\{\min(A_t, C_t) > p\}$ holds if and only if $A_t > p$ and $C_t > p$. Therefore,

$$
S_P(p \mid x) = S_A(p \mid x) \cdot S_C(p \mid x).
$$

Without $\delta_t$, this product admits infinitely many factorizations. For any observable survival curve $S_P$ and any $\theta \in (0, 1)$, setting $S_A(p) = [S_P(p)]^\theta$ and $S_C(p) = [S_P(p)]^{1-\theta}$ yields valid distributions whose minimum reproduces $S_P$ identically (more generally, any valid $S_A \ge S_P$ with non-increasing ratio $S_C = S_P / S_A$ does the same).

**Experiment 1 (`demo.py`, $n = 400{,}000$ per world, seed `42`).** Let $A \sim \mathrm{Exp}(\lambda_A)$ and $C \sim \mathrm{Exp}(\lambda_C)$ independently with $\lambda_A + \lambda_C = 1.0$. Then $P \sim \mathrm{Exp}(1.0)$ with exact $q_{0.95}(P) = -\ln(0.05)/1.0 = 2.9957$:

- **World 1** ($\lambda_A = 0.85, \lambda_C = 0.15$): analytic $q_{0.95}(A) = 3.5244$; Monte Carlo $q_{0.95}(P) = 2.9876$, $q_{0.95}(A) = 3.5108$.
- **World 2** ($\lambda_A = 0.40, \lambda_C = 0.60$): analytic $q_{0.95}(A) = 7.4893$; Monte Carlo $q_{0.95}(P) = 2.9949$, $q_{0.95}(A) = 7.4911$.

The empirical Kolmogorov–Smirnov distance between $F_{P_1}$ and $F_{P_2}$ is `0.00168` (finite-sample noise), yet true latent $q_{0.95}(A)$ differs by an exact factor of $0.85 / 0.40 = 2.125\times$ (Monte Carlo **`2.13×`**). No estimator observing only $P$ can tell World 1 from World 2.

Physical wind power is bounded on $[0, P_{\text{rated}}]$, and observational equivalence persists on bounded support. For example, power-law survival curves $S_A(p) = (1 - p / P_{\text{rated}})^{\gamma_A}$ and $S_C(p) = (1 - p / P_{\text{rated}})^{\gamma_C}$ produce the identical observable distribution $S_P(p) = (1 - p / P_{\text{rated}})^{\gamma_A + \gamma_C}$ for every positive split of $\gamma_A + \gamma_C$.

![Figure 1: Observational equivalence](figures/fig1_observational_equivalence.png)
*Figure 1. Identical observable metered survival $S_P(p)$ across two latent worlds (left, KS $= 0.00168$) conceals a $2.13\times$ gap in latent $q_{0.95}(A)$ (right).*

Relaxing independence enlarges the identified set rather than shrinking it: in real grids, transmission congestion spikes during high-wind regimes, creating positive dependence between high $A_t$ and binding caps $C_t$.

### 2.2 The Distribution-Free Lower Bound

Without assuming independence, $P_t \le A_t$ implies $F_P(p \mid x) \ge F_A(p \mid x)$ for all $p$, and hence

$$
q_\alpha(P \mid x) \le q_\alpha(A \mid x) \qquad \forall \alpha \in (0, 1).
$$

In partial identification terms (Manski, 1990, 2003), unlabeled metered output yields a sharp, distribution-free **lower bound** on every conditional quantile of $A_t$, and no upper bound tighter than $P_{\text{rated}}$ without external data or structural restrictions.

---

## 3. The Exact Quantile-Bias Condition

A common heuristic claims that $q_{0.95}(P \mid x)$ breaks down whenever overall curtailment exceeds 5%. That rule is neither necessary nor sufficient. To state the exact condition cleanly, two notions must be separated:

- **Point non-identifiability** concerns what an analyst seeing only $F_P(\cdot \mid x)$ can infer. It persists even when a particular data-generating process (DGP) happens to incur zero bias, unless structural restrictions rule out threshold-crossing caps.
- **Downward quantile bias** ($q_\alpha(P \mid x) < q_\alpha(A \mid x)$) is a property of a fixed joint DGP for $(A_t, C_t) \mid X_t = x$.

Let $q^* = q_\alpha(A \mid x)$. Partitioning $\{P_t \le p\} = \{A_t \le p\} \cup \{A_t > p,\, C_t \le p\}$ gives

$$
F_P(p \mid x) = F_A(p \mid x) + \mathbb{P}(A_t > p,\; C_t \le p \mid X_t = x).
$$

Assume $F_A(\cdot \mid x)$ is continuous with strictly positive density around $q^*$ (so $F_A(q^* \mid x) = \alpha$ and $F_A(p \mid x) < \alpha$ for $p < q^*$), and censoring does not completely empty any interval $(q^* - \varepsilon, q^*]$ ($\varepsilon > 0$). Then strict downward bias $q_\alpha(P \mid x) < q^*$ occurs **if and only if** censoring pushes upper-tail mass strictly across $q^*$:

$$
\mathbb{P}\big(A_t > q_\alpha(A \mid x),\; C_t < q_\alpha(A \mid x) \mid X_t = x\big) > 0.
$$

Consequently, censoring strictly below $q^*$ leaves $q_\alpha(P \mid x)$ intact, and censoring *inside* the upper tail ($A_t > q^*$) also leaves $q_\alpha(P \mid x)$ unchanged whenever the cap stays above $q^*$ ($q^* < C_t < A_t$). Thus $\mathbb{P}(C_t < A_t \mid A_t \ge q^*, X_t = x) > 0$ alone is not sufficient for quantile bias.

**Experiment 2 (`demo.py`, $A \sim \mathrm{Uniform}(0, 1)$, $n = 300{,}000$, true $q_{0.95}(A) = 0.94970$).** Three counterexamples isolate the boundary:

| Case | Censoring rule | Overall curtailed | Upper-tail ($A \ge 0.95$) cut | Observed $q_{0.95}(P)$ | Impact on $q_{0.95}$ |
|---|---|---:|---:|---:|---|
| **Case A** (below-threshold) | 50% of $A < 0.95$ cut to $0$ | `47.47%` | `0.00%` | `0.94950` | Unchanged |
| **Case C** (non-crossing tail) | 60% of $A \ge 0.97$ cut to $0.955$ | `1.81%` | `36.36%` | `0.94970` | Unchanged |
| **Case B** (threshold-crossing) | 60% of $A \ge 0.95$ cut into $[0.50, 0.90]$ | `3.00%` | `60.00%` | `0.91985` | Biased by `-0.0299` |

Case A zeroes nearly half the sample without moving $q_{0.95}$ (the `-0.0002` shift is finite-sample rounding near `0.94970 < 0.95`). Case C strictly curtails `36.36%` of the upper tail ($C < A$), yet because $C = 0.955 > 0.95$, $q_{0.95}(P)$ remains `0.94970`. Case B touches only `3.00%` of rows, yet crossing `0.95` biases $q_{0.95}(P)$ down by `-0.0299`.

![Figure 2: Threshold-crossing censoring](figures/fig2_threshold_crossing_censoring.png)
*Figure 2. Upper-tail empirical CDFs (left), overall curtailed shares (top right), and $q_{0.95}$ bias (bottom right). Only threshold-crossing censoring (Case B) shifts $q_{0.95}(P)$.*

---

## 4. Two Practical Failure Modes in Production Pipelines

**Experiment 3** (`demo.py`, $n = 120{,}000$) simulates a 2.05 MW IEC-style wind power curve under unlabeled regime-dependent congestion: `8%` unflagged zero stops across all wind speeds plus `45%` partial caps at `45%–72%` rated when $v \ge 9.0\text{ m/s}$. In the ramp bin $v \in [9.5, 10.5)\text{ m/s}$ ($n = 9{,}267$, `49.62%` curtailed), true $q_{0.95}(A) = 1{,}787.6\text{ kW}$ ($q_{0.50} = 1{,}593.7\text{ kW}$), whereas naive all-rows $q_{0.95}(P) = 1{,}750.7\text{ kW}$ (`-2.07%` bias; $q_{0.50} = 1{,}417.4\text{ kW}$). Two common engineering heuristics fail:

1. **Equality (`== 5%`) vs one-sided inequality (`<= 5%`) exceedance gates.**
   Unconstrained exceedance at the true curve is $\mathbb{P}(A > q_{0.95}(A)) = 5.01\%$, whereas *observable* metered exceedance satisfies

   $$
   \mathbb{P}\big(P > q_{0.95}(A \mid x)\big) = \mathbb{P}\big(\min(A, C) > q_{0.95}(A \mid x)\big) \le 5\%.
   $$

   In the simulation, observed exceedance drops to **`2.51%`**. An acceptance gate requiring `≈ 5%` observed exceedance rejects the physically correct curve and forces calibration downward toward $q_{0.95}(P)$; deploying naive $q_{0.95}(P)$ then produces **`9.74%`** exceedance on unconstrained days.

2. **Naive zero-filtering (`P > 1 kW`) leaves partial caps intact while distorting cut-in physics.**
   In `[9.5, 10.5) m/s`, filtering `P > 1 kW` raises $q_{0.95}$ only to `1,756.4 kW` because partial caps ($0 < C_t < A_t$) survive the filter. Meanwhile, in cut-in bin `[2.5, 3.5) m/s`, dropping genuine sub-cut-in zeros inflates the median from **`7.7 kW`** to **`24.0 kW`** (**`3.1×`** upward distortion).

![Figure 3: Synthetic wind power curve failure modes](figures/fig3_wind_power_curve_failure.png)
*Figure 3. Left: unlabeled congestion depresses $q_{0.95}(P \mid v)$ and inverts exceedance rates in `[9.5, 10.5) m/s`. Right: `P > 1 kW` filtering distorts the cut-in median by $3.1\times$.*

---

## 5. Empirical Audit on Public Kelmarsh Wind Farm SCADA (2021)

To evaluate these patterns on open-access field telemetry, we audit the **Kelmarsh Wind Farm Open Data** release (Plumley, 2022 / updated 2025; Zenodo record `16807551`, DOI [`10.5281/zenodo.16807551`](https://doi.org/10.5281/zenodo.16807551), concept DOI [`10.5281/zenodo.5841833`](https://doi.org/10.5281/zenodo.5841833), CC BY 4.0). From `Kelmarsh_SCADA_2021_4456.zip`, **Turbine 6** (Senvion MM92, `2,050 kW` rated, 10-minute intervals) yields `52,017 / 52,560` (`98.97%`) finite wind-power pairs. Aligning the companion log `Status_Kelmarsh_6` identifies `45,495` status-clean (`Full Performance`) intervals, `6,522` non-`Full Performance` intervals, and `4,646` `Stop` intervals.

| Wind bin (m/s) | $n$ | $P \le 1\text{ kW}$ | $q_{0.50}$: all / clean / $P>1$ (kW) | $q_{0.95}$: all / clean (kW) | $\mathbb{P}(\text{all} > q_{0.95}^{\text{clean}})$ | $\mathbb{P}(\text{clean} > q_{0.95}^{\text{all}})$ |
|---|---:|---:|---:|---:|---:|---:|
| `[2.5, 3.5)` | `7,334` | `39.23% (2,877)` | `9.1 / 17.3 / 28.4` | `66.7 / 70.4` | `3.95%` | `6.34%` |
| `[6.0, 7.0)` | `6,265` | `8.48% (531)` | `543.2 / 557.7 / 557.5` | `745.0 / 750.8` | `4.57%` | `5.49%` |
| `[9.0, 10.0)` | `1,920` | `16.61% (319)` | `1,601.1 / 1,639.5 / 1,639.5` | `1,857.8 / 1,867.3` | `4.17%` | `6.00%` |
| `[10.0, 11.0)` | `1,561` | `21.08% (329)` | `1,870.9 / 1,901.2 / 1,901.1` | `2,013.6 / 2,017.8` | `3.97%` | `6.34%` |
| `[11.0, 12.0)` | `1,027` | `23.76% (244)` | `1,985.1 / 2,005.5 / 2,005.4` | `2,049.5 / 2,052.8` | `3.80%` | `6.66%` |

![Figure 4: Kelmarsh Turbine 6 empirical SCADA audit](figures/fig4_kelmarsh_empirical_scada.png)
*Figure 4. Kelmarsh Turbine 6 (2021). Panel A: full SCADA curve with aligned `Status_Kelmarsh_6` outages; Panel B: cut-in medians comparing all rows, status-clean rows (zeros kept), and naive `P > 1 kW` filtering.*

Three findings stand out:

1. **Cut-in zero-filtering distortion.** In status-clean `[2.5, 3.5) m/s`, `1,789` genuine sub-cut-in rows with $P \le 1\text{ kW}$ remain (with idle parasitic draw reaching `-17.79 kW`). Dropping $P \le 1\text{ kW}$ inflates the median to `28.4 kW`—**`3.12×`** all-rows (`9.1 kW`) and **`1.64×`** status-clean (`17.3 kW`).
2. **High-wind stops and exceedance asymmetry.** Across `9–12 m/s`, logged stops account for `16.61%–23.95%` of intervals. Near the rated plateau `[11.0, 12.0) m/s`, $q_{0.95}$ shifts by only `-3.3 kW` (`-0.16%`), yet observed exceedance of $q_{0.95}^{\text{clean}}$ falls to `3.80%–4.17%` while clean-day exceedance of naive $q_{0.95}^{\text{all}}$ rises to `6.00%–6.66%`.
3. **Scope boundary and status-log imperfection.** `Turbine_Data_Kelmarsh_6` has no inline status column, requiring external `Status_Kelmarsh_6` interval alignment. Moreover, all six turbines report `0.0` logged grid curtailment (`Lost Production to Curtailment`) in 2021, so censoring here represents full outages ($C_t = 0$) rather than partial congestion caps ($0 < C_t < A_t$)—complementing Experiment 3. Even after status alignment, `143` status-clean intervals on Turbine 6 (`63–440` across the six turbines) at $v \ge 6\text{ m/s}$ still record $1 < P < 0.85 \times \text{Potential power default PC}$ with zero logged downtime, showing that status logs are necessary yet imperfect.

---

## 6. What Actually Makes Available Power Estimable?

Moving beyond a distribution-free lower bound requires one of three explicit regimes:

1. **Direct observation of $C_t$ (Point identification).** Ingest exogenous dispatch setpoints, real-time clearing schedules, or independent curtailment logs aligned at SCADA resolution, recovering $\delta_t = \mathbf{1}\{A_t \le C_t\}$ and unlocking survival, Tobit, or censored-quantile estimators.
2. **Certified unconstrained windows (Partial identification).** Isolate intervals verified externally as unconstrained (e.g., positive locational marginal prices with zero congestion flags and no active grid instructions); calibrate strictly on those windows without extrapolating beyond observed wind speeds.
3. **Explicit parametric or physical frontier assumptions (Model-dependent extrapolation).** Apply IEC 61400-12-1 (2017) physical power-curve methods (manufacturer curves with air-density corrections), Stochastic Frontier Analysis ($\ln P_t = f(X_t) + v_t - u_t,\ u_t \ge 0$; Aigner, Lovell, & Schmidt, 1977), or extreme-value tail models—labeled explicitly as model-dependent assumptions, never ground truth.

**Operational takeaway.** Treat empirical quantiles from unlabeled SCADA strictly as lower bounds, replace equality exceedance checks with one-sided inequalities ($\le 1 - \alpha$), and prioritize acquiring independent dispatch records over tuning heavier regression models on censored active power.

---

## 7. Reproducibility, Testing & License

Core experiments depend only on `numpy`; `matplotlib` is imported lazily only when saving figures:

```bash
pip install -r requirements.txt
# Optional for --save-figures: pip install matplotlib>=3.7

python demo.py
python demo.py --save-figures figures

# Reproduce Kelmarsh Turbine 6 audit and Figure 4 (Zenodo 16807551)
python demo.py \
  --kelmarsh-csv path/to/Turbine_Data_Kelmarsh_6.csv \
  --kelmarsh-status-csv path/to/Status_Kelmarsh_6.csv \
  --save-figures figures

pytest -v
```

`demo.py` handles Kelmarsh's `#`-prefixed metadata header lines (including `# Date and time,...`) automatically and keeps `matplotlib` optional.

### License & Data Attribution

- **Code** ([`demo.py`](demo.py), [`tests/test_demo.py`](tests/test_demo.py)): **MIT License** ([`LICENSE`](LICENSE)).
- **Prose & figures** (`README.md`, `figures/`): **CC BY 4.0**.
- **Public SCADA attribution**: *Kelmarsh Wind Farm Data* (Cubico Sustainable Investments; Plumley, 2022 / updated 2025, Zenodo DOI [`10.5281/zenodo.16807551`](https://doi.org/10.5281/zenodo.16807551), concept DOI [`10.5281/zenodo.5841833`](https://doi.org/10.5281/zenodo.5841833)), licensed under **CC BY 4.0**.

---

## References

- Aigner, D., Lovell, C. A. K., & Schmidt, P. (1977). Formulation and estimation of stochastic frontier production function models. *Journal of Econometrics*, 6(1), 21–37.
- IEC 61400-12-1 (2017). *Wind energy generation systems — Part 12-1: Power performance measurements of electricity producing wind turbines* (2nd ed.). International Electrotechnical Commission.
- Kaplan, E. L., & Meier, P. (1958). Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association*, 53(282), 457–481.
- Manski, C. F. (1990). Nonparametric bounds on treatment effects. *American Economic Review*, 80(2), 319–323.
- Manski, C. F. (2003). *Partial Identification of Probability Distributions*. Springer-Verlag.
- Plumley, C. (2022; updated 2025). *Kelmarsh wind farm data* [Data set]. Zenodo. Version DOI: [`10.5281/zenodo.16807551`](https://doi.org/10.5281/zenodo.16807551); Concept DOI: [`10.5281/zenodo.5841833`](https://doi.org/10.5281/zenodo.5841833). Licensed under CC BY 4.0.
