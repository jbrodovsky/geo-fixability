"""PF campaign design, seeds and per-trial outputs (#14, #24)."""

from dataclasses import asdict

import numpy as np
import pytest

from geo_fixability.design import _subset_mask, sobol_design
from geo_fixability.filtering import run_pf_mc
from geo_fixability.mapping import generate_field_spectral
from geo_fixability.pipeline import ScenarioParams, run_scenario

DESIGN = {
    "type": "sobol", "n": 512, "seed": 5, "realizations": 2, "max_map_npix": 512, "margin": 1.25,
    "trajectory_families": ["star", "transect"],
    "continuous": {"sigma_init": [10, 500, "log"], "speed": [1, 10, "log"], "duration": [100, 600, "log"],
                   "ins_drift_rate": [0.02, 0.3, "log"], "sigma_meas": [0.01, 1.0, "log"]},
    "discrete": {"beta": [1.3, 2.7], "correlation_length": [100, 500], "dx": [10, 25]},
}
IGNORED = {"run_pf", "n_particles", "n_pf_mc", "pf_roughening"}


def test_subset_mask_prefix_and_extra():
    vals = {"x": np.linspace(0, 1, 100)}
    ok = np.ones(100, dtype=bool)
    ok[60] = False
    keep = _subset_mask({"n": 10, "extra": [{"column": "x", "min": 0.5, "n": 12}]}, vals, ok)
    assert keep[:10].all() and keep.sum() == 22
    extra = np.where(keep)[0][10:]
    assert extra.min() == 50 and 60 not in extra and len(extra) == 12   # infeasible point skipped
    assert _subset_mask(None, vals, ok).all()


def test_subset_scenarios_identical_to_full_design():
    full, rep_full = sobol_design(dict(DESIGN), {"error_model": "ins4"})
    sub_design = dict(DESIGN, subset={"n": 128, "extra": [{"column": "sigma_meas", "min": 0.3, "n": 20}]})
    sub, rep = sobol_design(sub_design, {"error_model": "ins4", "run_pf": True, "n_pf_mc": 3})
    by_seed = {p.noise_seed: p for p in full}
    assert 0 < len(sub) < len(full) and rep["feasible"] == rep_full["accepted"]
    for p in sub:
        a, b = asdict(by_seed[p.noise_seed]), asdict(p)
        assert {k: v for k, v in a.items() if k not in IGNORED} == {k: v for k, v in b.items() if k not in IGNORED}
        assert p.run_pf and p.pf_seed == p.noise_seed
    frac_hi_full = np.mean([p.sigma_meas >= 0.3 for p in full])
    frac_hi_sub = np.mean([p.sigma_meas >= 0.3 for p in sub])
    assert frac_hi_sub > frac_hi_full + 0.05      # high-noise regime oversampled


def _pf_setup():
    np.random.seed(2)
    field = generate_field_spectral((128, 128), beta=1.3, correlation_length=6.0)
    t = np.arange(0.0, 60.0)
    pos = np.column_stack([5.0 * t - 150.0, 0.5 * t])
    return dict(positions_true=pos, times=t, field=field, dx=10.0, sigma_meas=0.1,
                P_init=np.eye(2) * 50.0**2, Q=np.eye(2) * 0.01, n_particles=300)


def test_pf_trials_reproducible_and_independent_across_adjacent_seeds():
    kw = _pf_setup()
    a = run_pf_mc(n_mc=4, base_seed=100, **kw)["radial_error_final"]
    b = run_pf_mc(n_mc=4, base_seed=100, **kw)["radial_error_final"]
    c = run_pf_mc(n_mc=4, base_seed=101, **kw)["radial_error_final"]
    np.testing.assert_array_equal(a, b)
    # With seeds base+i, trial 1 of seed 100 would equal trial 0 of seed 101.
    assert not np.isin(np.round(a, 9), np.round(c, 9)).any()
    assert len(set(np.round(a, 9))) == 4


def test_pipeline_records_pf_seed_and_per_trial_errors():
    p = ScenarioParams(sigma_init=50.0, speed=5.0, duration=60.0, ins_drift_rate=0.1, sigma_meas=0.1, beta=1.3,
                       correlation_length=100.0, dx=10.0, seed=3, map_seed=9, noise_seed=77, pf_seed=1234,
                       map_npix_fixed=128, star_from_duration=True, trajectory_type="star", run_pf=True, n_particles=300, n_pf_mc=6, pf_roughening=0.05)
    r = run_scenario(p)
    assert r["status"] == "ok", r["status"]
    assert r["pf_seed"] == 1234 and r["pf_n_mc"] == 6 and r["pf_n_particles"] == 300 and r["pf_roughening"] == 0.05
    errs = np.array([float(x) for x in r["pf_radial_error_final_m"].split(";")])
    assert len(errs) == 6
    assert np.median(errs) == pytest.approx(r["pf_cep_empirical_final_m"], rel=1e-3)
    assert np.sqrt(np.mean(errs**2)) == pytest.approx(r["pf_rmse_final_m"], rel=1e-3)
    assert r["pf_convergence_rate"] == pytest.approx(np.mean(errs < r["pf_convergence_radius_m"]))
    assert r["pf_weight_reset_fraction"] == 0.0
    # A different pf_seed changes the PF trials but not the bound.
    r2 = run_scenario(ScenarioParams(**{**asdict(p), "pf_seed": 99}))
    assert r2["final_cep_m"] == r["final_cep_m"] and r2["pf_radial_error_final_m"] != r["pf_radial_error_final_m"]


def test_particle_count_switches_on_sigma0_over_correlation_length():
    common = dict(speed=5.0, duration=40.0, ins_drift_rate=0.1, sigma_meas=0.1, beta=1.3, correlation_length=100.0,
                  dx=10.0, seed=3, map_seed=9, map_npix_fixed=128, star_from_duration=True, trajectory_type="star",
                  run_pf=True, n_particles=100, n_particles_large=250, pf_large_threshold=0.3, n_pf_mc=2)
    small = run_scenario(ScenarioParams(sigma_init=5.0, **common))
    large = run_scenario(ScenarioParams(sigma_init=200.0, **common))
    lam = small["correlation_length_m"]
    assert 5.0 / lam < 0.3 < 200.0 / lam
    assert small["pf_n_particles"] == 100 and large["pf_n_particles"] == 250


def _family_eta2(scenarios, key):
    """Share of the variance of log ``key`` explained by trajectory family."""
    x = np.log(np.array([getattr(p, key) for p in scenarios]))
    fam = np.array([p.trajectory_type for p in scenarios])
    within = sum(((x[fam == f] - x[fam == f].mean()) ** 2).sum() for f in np.unique(fam))
    return 1.0 - within / ((x - x.mean()) ** 2).sum()


def test_trajectory_family_independent_of_continuous_inputs():
    """#62: family must not be confounded with any sampled input."""
    design = dict(DESIGN, n=4096, trajectory_families=["star", "lawnmower", "transect", "dubins"])
    scenarios, rep = sobol_design(design, {"error_model": "ins4"})
    for key in ("sigma_init", "ins_drift_rate", "sigma_meas"):   # not coupled to family by feasibility
        assert _family_eta2(scenarios, key) < 0.01, key
    counts = list(rep["trajectory_families"].values())
    assert min(counts) > 0.5 * max(counts)
    legacy, _ = sobol_design(dict(design, family_draw="legacy_sobol"), {"error_model": "ins4"})
    assert _family_eta2(legacy, "sigma_init") > 0.5               # the old draw is the confounded one
    with pytest.raises(ValueError):
        sobol_design(dict(design, family_draw="nope"), {"error_model": "ins4"})


def test_rebase_bound_recomputes_convergence():
    import pandas as pd
    from geo_fixability.baselines import CEP_FACTOR
    from geo_fixability.scripts.analyze_pf import rebase_bound

    base = {"noise_seed": [1, 2], "sigma_init": [10.0, 20.0], "sigma_meas": [0.1, 0.2], "map_seed": [7, 7],
            "trajectory_type": ["star", "star"], "dx": [5.0, 5.0]}
    pf = pd.DataFrame(base | {"final_cep_m": [100.0, 100.0], "pf_final_cep_m": [9.0, 9.0],
                              "pf_convergence_rate": [1.0, 1.0], "pf_convergence_radius_m": [1.0, 1.0],
                              "pf_radial_error_final_m": ["1;2;30", "1;2;3"]})
    sigma = 4.0                                   # new bound: sqrt(trace P) = 4 m -> radius 12 m
    sweep = pd.DataFrame(base | {"final_cep_m": [CEP_FACTOR * sigma / np.sqrt(2)] * 2,
                                 "pf_final_cep_m": [np.nan] * 2})[::-1]
    out = rebase_bound(pf, sweep)
    assert out.noise_seed.tolist() == [1, 2] and out.pf_final_cep_m.tolist() == [9.0, 9.0]
    np.testing.assert_allclose(out.pf_convergence_radius_m, 12.0)
    np.testing.assert_allclose(out.pf_convergence_rate, [2 / 3, 1.0])
    with pytest.raises(ValueError):
        rebase_bound(pf, sweep.assign(sigma_init=[1.0, 2.0]))
