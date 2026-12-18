# Pipeline Walkthrough

## The Scientific Question

The project asks: **given that a vehicle knows its starting position only to within some uncertainty, how much can a geophysical map reduce that uncertainty as the vehicle drives over it?**

The answer depends on six interacting factors:
- How uncertain the starting position is (`sigma_init`)
- How far and fast the vehicle travels (`speed`, `duration`)
- How badly the INS drifts between map measurements (`ins_drift_rate`)
- How noisy the sensor reading the map is (`sigma_meas`)
- How information-rich the map is (`beta`, `correlation_length`)
- How finely the map is resolved (`dx`)

The sweep runs all combinations of these and records the theoretical improvement ratio.

---

## The Pipeline, Stage by Stage

### Stage 1 — INS Calibration

```
calibrate_sigma_a(ins_drift_rate) → (sigma_a, Q)
```

The INS (Inertial Navigation System) drifts: it accumulates position error over time because accelerometer noise integrates twice into position. `calibrate_sigma_a` runs a binary search — it tries candidate noise levels, simulates 100 Monte Carlo dead-reckoning runs, and finds the `sigma_a` (acceleration noise spectral density, m/s^(3/2)) that produces the target drift rate (e.g. 1 km/hr error after 1 hour).

The result `Q` is the **per-step process noise covariance** (2×2, m²) used in the PCRB filter recursion. This gets pre-computed once per unique `(drift_rate, dt)` pair before the parallel workers launch — it's the slow part if done naïvely.

### Stage 2 — Map Generation

```
generate_field_spectral(shape, beta, correlation_length_px) → field (ny, nx)
```

A synthetic scalar map is created using spectral synthesis:
- A random Fourier spectrum is drawn, then shaped by a power-law filter `|f|^(-beta/2)` — higher `beta` → smoother, longer-wavelength features
- `correlation_length` controls the characteristic feature size; features smaller than this are suppressed
- The result is normalized to zero mean, unit variance

The map must be large enough to contain the trajectory. The auto-sizing logic is:

```
map_extent_m = max(2 × total_distance, 10 × correlation_length)
map_npix     = min(2048, ceil(map_extent_m / dx))   rounded to multiple of 64
```

The 2048-pixel cap prevents RAM explosions for extreme combinations (e.g. speed=20 m/s × duration=2400 s × dx=10 m/pixel would need a 9600-pixel field).

### Stage 3 — Map Metrics

```
map_information_content(field, dx, sigma_meas) → dict
```

Before running the PCRB, the map is characterized:
- **`gradient_rms`**: RMS of ∇h — how strongly the field changes per metre. Higher → more information per step.
- **`information_index`** [0,1]: normalized Shannon entropy of the power spectrum. 0 = single-frequency (useless), 1 = white noise (maximum spatial variety).
- **`localization_bound_m`**: `sigma_meas / gradient_rms` — the Cramér-Rao lower bound on position given a single measurement at a random location.
- **`localization_index`** [0,1]: log-scale summary of how sub-pixel the localization bound is.

These describe the map independently of the trajectory.

### Stage 4 — Trajectory Generation

```
star_trajectory(D, speed, dt) → (positions [N,2], times [N])
```

The default trajectory is an **8-armed star**: the vehicle drives from the center to each of 8 arm tips (at 45° intervals) and back. Arm length `D = 0.4 × map_extent_m`, so the trajectory fills ~80% of the map width.

The auto-selector switches to **lawnmower** when `total_distance > 2 × map_extent_m` — i.e. when a star trajectory would require driving so far that the map can't contain it meaningfully.

Why star by default? It gives uniform angular coverage and passes through many map features, which produces a well-conditioned Fisher Information Matrix.

### Stage 5 — PCRB (Posterior Cramér-Rao Bound)

```
pcrb_trajectory(positions, field, dx, sigma_meas, P_init, Q) → P_traj [N, 2, 2]
```

This is the theoretical heart of the pipeline. At each timestep:

1. **Predict**: `P_pred = P + Q` — uncertainty grows due to INS drift
2. **Measure**: read the map gradient at the true position → `H = [∂h/∂x, ∂h/∂y]`
3. **Update** (Joseph form for numerical stability):
   - Innovation variance: `S = H P_pred H^T + sigma_meas²`
   - Kalman gain: `K = P_pred H^T / S`
   - Posterior: `P = (I - KH) P_pred (I - KH)^T + K sigma_meas² K^T`

The result `P_traj[k]` is the **theoretical minimum covariance** achievable by any unbiased estimator at step `k`. It's a lower bound — a real filter (like the particle filter) will be equal to or worse than this.

### Stage 6 — Navigation Improvement Metrics

```
navigation_improvement(P_traj) → dict
```

From the covariance trajectory:
- **`initial_cep_m`**: Circular Error Probable at step 0 — the radius of the circle containing 50% probability, derived from `sigma_init`
- **`final_cep_m`**: CEP at the end of the trajectory
- **`cep_improvement_ratio`**: `initial_cep / final_cep` — the headline number. A ratio of 100 means the map reduced position uncertainty 100×.

CEP is computed as `sqrt(trace(P)/2) × sqrt(2 ln 2) ≈ 1.1774 × sigma_per_axis`.

### Stage 7 — Feature Extraction

```
extract_all_features(positions, times, field, dx, sigma_meas) → dict (~22 keys)
```

This builds the ML feature vector for each scenario — things like gradient RMS along the path, heading variance, alignment between heading and gradient direction, cumulative Fisher information trace, effective degrees of freedom (path length / correlation length). These are used later to train a regression model that can predict `cep_improvement_ratio` for new scenarios without running the full PCRB.

---

## The Parameter Sweep

### What's Being Swept

| Parameter | Values (full) | Meaning |
|---|---|---|
| `sigma_init` | 100, 500, 1000, 5000 m | Starting uncertainty — anything from GPS-denied dead reckoning (100 m) to catastrophic loss of fix (5 km) |
| `speed` | 2, 5, 10, 20 m/s | Vehicle speed — slow UGV to fast aircraft |
| `duration` | 300, 600, 1200, 2400 s | Mission length — 5 min to 40 min |
| `ins_drift_rate` | 0.1, 0.5, 1.0 km/hr | INS quality — tactical-grade to MEMS |
| `sigma_meas` | 0.01, 0.05, 0.1, 0.5 | Sensor noise relative to map std — precise to noisy |
| `beta` | 0.7, 1.3, 2.0, 3.5 | Map roughness — β=0.7 is nearly white noise, β=3.5 is very smooth |
| `correlation_length` | 300, 1000, 2500, 4500 m | Feature scale — fine to coarse |
| `dx` | 10, 25, 50, 100, 250, 500 m/px | Map resolution — high-res survey to coarse atlas |

Full grid: 4×4×4×3×4×4×4×6 = **18,432 scenarios**. The `--quick` flag takes the first 2 values per dimension → 256 scenarios.

### How the Workers Are Organized

```
main process:
  load config → build 18,432 ScenarioParams
  pre-compute calibration cache (3 unique drift rates × 1 dt = 3 binary searches)
  dispatch all scenarios to ProcessPoolExecutor

each worker process:
  receive (idx, params_dict, calibration_cache)
  look up (sigma_a, Q) from cache — no recalibration
  call run_scenario()
  return (idx, result_dict)

main process:
  collect results in original order
  write CSV
  generate summary plots
```

The calibration cache is the key efficiency trick: `calibrate_sigma_a` takes ~5 seconds each, and there are only 3 unique drift rates in the full sweep. Without caching, 18,432 scenarios × 5 s = 25 hours just for calibration. With caching, it's 3 × 5 s = 15 seconds.

### Output CSV

Each row is one scenario. The 35 columns include:
- All 8 input parameters
- Derived geometry (map size, trajectory type used, sigma_a)
- Map characterization (gradient_rms, information_index, etc.)
- PCRB results (`initial_cep_m`, `final_cep_m`, `cep_improvement_ratio`)
- Trajectory features for ML (`effective_dof`, `cumulative_fim_trace`, etc.)
- Status (`ok`, `warn_oob` if >5% of trajectory steps fell outside the map, `error: ...` on exception)

---

## Running It

```bash
# Quick test: 256 scenarios, ~20 seconds, 4 workers
uv run run-sweep --quick --workers 4

# Full sweep: 18,432 scenarios
uv run run-sweep --workers 8 --outdir data/sweep

# With particle filter (much slower — adds empirical PF comparison):
uv run run-sweep --quick --run-pf --n-particles 200

# Custom config or output directory:
uv run run-sweep --config sweep_config.yaml --outdir data/my_experiment

# Single scenario in Python:
from geo_fixability.pipeline import run_scenario, ScenarioParams
r = run_scenario(ScenarioParams(
    sigma_init=1000, speed=10, duration=600,
    ins_drift_rate=0.27778, sigma_meas=0.1,
    beta=2.0, correlation_length=1000, dx=50,
))
print(r['cep_improvement_ratio'])   # ~1677×
```

After the sweep CSV exists, the existing `analyze-results` CLI trains an XGBoost model on it and generates SHAP importance plots — that's the next step in the pipeline (currently in `run_pipeline.sh` step 5).

## Leak-free evaluation (`evaluate-m1`)

A sweep reuses each synthetic map for about 100 scenarios, so a random row split puts the same map in train and test. `evaluate-m1` scores models on held-out maps instead and reports ranking metrics alongside R².

```bash
uv run evaluate-m1 --csv runs/<run-id>/merged.csv.gz --outdir data/analysis_m1
```

It needs a `map_seed` column (sweep v2 or later). Stages, selectable with `--stages`:

| Stage | Output files | What it answers |
|---|---|---|
| `splits` | `splits_summary.csv`, `regimes_grouped.csv` | Accuracy and rank agreement under random, grouped-by-map, parameter-region and trajectory-family holdouts; error by operating regime |
| `baselines` | `baselines_rank.csv`, `baselines_fitted.csv`, `closed_form_*.{json,csv}` | Classic suitability metrics, the closed-form approximation and the scaling law against the learned model |
| `regressors` | `regressors_summary.csv` | Ridge, kNN, random forest, gradient boosting, XGBoost, MLP and GP on the same features and splits, with fit and inference time |
| `ablation` | `ablation_grouped.csv`, `ablation_sigma_meas_by_noise.csv` | Drop-one and drop-group feature ablation with fold intervals |
| `denominator` | `denominator.json`, `partial_dependence.csv` | How much of the σ0-vs-improvement-ratio relation is arithmetic |
| `shap` | `shap_importance_final.csv`, `final_features.json` | SHAP importance for the chosen feature set on held-out maps |

`--quick` runs every stage on a 6,000-row subsample in about three minutes. The full run on 49,342 rows takes roughly an hour on 24 cores; `--no-gp` skips the slowest model.

When many paths are evaluated on one map, build the per-map quantities once with `geo_fixability.mapcache.prepare_map(field, dx)` and pass `.gradients` to `pcrb_trajectory` and `.gradients` / `.base` to `extract_all_features`.

## Regenerating a single row

Every row of a sweep or PF campaign is determined by the config stored in the run's `manifest.json`, the code version in the row's `git_sha`, and the row's `noise_seed`.

```python
import json
import pandas as pd
import yaml
from geo_fixability.pipeline import load_sweep_config, run_scenario
from geo_fixability.trajectory import sigma_a_for_drift

run = "runs/<run-id>"
row = pd.read_csv(f"{run}/merged.csv.gz").iloc[0]
config = yaml.safe_load(json.load(open(f"{run}/manifest.json"))["config"])
scenarios, _ = load_sweep_config(config)
scenario = next(p for p in scenarios if p.noise_seed == row.noise_seed)
# The runner sets the INS noise density in closed form; pass the same value.
sigma_a, Q = sigma_a_for_drift(scenario.ins_drift_rate, eval_time=3600.0, dt=scenario.dt)
again = run_scenario(scenario, sigma_a=sigma_a, Q=Q)   # check out row.git_sha first for an exact match
assert abs(again["final_cep_m"] - row.final_cep_m) < 1e-9 * row.final_cep_m
```

Calling `run_scenario(scenario)` without `sigma_a` falls back to a Monte Carlo calibration of the INS noise and gives a final CEP about 1 % different from the stored row.

Seeds recorded per row:

| Column | Seeds |
|---|---|
| `map_seed` | The map. Shared by every scenario on that map; depends only on (β, correlation length, dx, realization). |
| `noise_seed` | The scenario's Sobol index; also the join key between a PF campaign and the PCRB sweep it was drawn from. |
| `pf_seed` | Root of the PF Monte Carlo trials. Trial *i* uses the *i*-th child of `numpy.random.SeedSequence(pf_seed)`. |

## PF ground-truth campaign

```bash
uv run pf-tuning --config configs/pf_campaign_v2.yaml --outdir data/pf_tuning      # particle count and roughening study
uv run run-shard --config configs/pf_campaign_v2.yaml --outdir runs/<run-id>       # resumable; rerun to continue
uv run merge-shards --outdir runs/<run-id>
uv run analyze-pf --csv runs/<run-id>/merged.csv.gz --outdir data/analysis_pf
```

`configs/pf_campaign_v2.yaml` selects a subset of the sweep v2 design (`design.subset`), so each PF scenario is identical to a PCRB row. The particle count is chosen per scenario: `n_particles` when σ0 divided by the measured correlation length is at most `pf_large_threshold`, otherwise `n_particles_large`. The count used is recorded in `pf_n_particles`, and the per-trial final radial errors in `pf_radial_error_final_m`.

## Bound Jacobian (2026-12-18)

`pcrb_trajectory` evaluates the measurement Jacobian as the exact gradient of the bilinearly interpolated map (`gradient_method="interpolant"`, `ScenarioParams.pcrb_gradient`), which is the surface the particle filter measures. Runs before commit `f6bb5a0` inclusive used interpolated central differences (`pcrb_gradient: central` under `fixed:` reproduces them); that bound is too large on rough or coarsely sampled maps and the PF beat it in 9 % of converged scenarios (#27). Map features (`gradient_rms`, `localization_bound_m`, `cumulative_fim_trace`) still use central differences.

PF trials do not depend on the bound. After a change to the bound, regenerate the PCRB sweep and pass it to the analysis instead of rerunning the campaign:

```bash
uv run analyze-pf --csv runs/<pf-id>/merged.csv.gz --bound-from runs/<sweep-id>/merged.csv.gz
```
