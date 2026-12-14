"""Tests for form_ballast.py (run:  python test_form.py   or   pytest test_form.py)."""
import numpy as np
import form_ballast as fb
from form_ballast import (make_variables, form, form_reference, form_robust, monte_carlo, check_design_points, q_ult, PHI_SINGULAR)

def test_1_bounded_distribution_avoids_singularity():
    V = make_variables(46.6)
    m, s = V.phi.moments()
    assert abs(m - 46.6) < 1e-6 and abs(s - 4.66) < 1e-6          # truncated distribution has the requested mean and sd
    x = V.phi.rvs(500_000, np.random.default_rng(0))
    assert x.min() >= fb.PHI_LO and x.max() <= fb.PHI_HI < PHI_SINGULAR
    try: q_ult(PHI_SINGULAR, 17.0); raise AssertionError("no guard")
    except ValueError: pass

def test_2_same_distributions_in_all_three_methods():
    for phi in (46.6, 36.2, 31.2):
        V = make_variables(phi)
        r, ref, mc = form(phi, 192, 1.0, vars_=V), form_reference(phi, 192, 1.0, vars_=V), monte_carlo(phi, 192, 1.0, vars_=V, n=1_000_000)
        assert abs(r["beta"] - ref["beta"]) < 1e-8
        assert abs(r["beta"] - mc["beta"]) < 0.01

def test_3_convergence_requires_residual_and_step():
    r = form(46.6, 192, 1.0)
    assert r["converged"] and r["residual"] < 1e-9
    r2 = form(46.6, 192, 1.0, maxit=2)
    assert not r2["converged"] and r2["status"] == "max_iterations"

def test_4_5_line_search_failure_is_flagged_and_not_accepted():
    r = form(46.6, 192, 1.0, armijo=50.0, max_halvings=5)         # impossible Armijo condition -> no acceptable step
    assert r["status"] == "line_search_failed" and not r["converged"]
    rr = form_robust(46.6, 192, 1.0, armijo=50.0, max_halvings=5)  # falls back on the reference solver
    assert rr["converged"] and abs(rr["beta"] - form(46.6, 192, 1.0)["beta"]) < 1e-8

def test_6_reference_solver_does_not_crash():
    for S in (1e9, 1e-9):                                          # no limit-state surface inside the domain
        r = form_reference(46.6, S, 1.0)
        assert isinstance(r, dict) and ("converged" in r)

def test_7_monte_carlo_reports_failures_and_ci():
    mc = monte_carlo(40.5, 192, 1.0, n=500_000)
    assert mc["n_fail"] > 0 and mc["pf_ci"][0] <= mc["pf"] <= mc["pf_ci"][1]
    z = monte_carlo(46.6, 1.0, 1.0, n=10_000)                      # no failures: interval still defined
    assert z["n_fail"] == 0 and z["pf_ci"][0] == 0.0 and z["pf_ci"][1] > 0

def test_8_single_design_point():
    for phi in (46.6, 31.2):
        d = check_design_points(phi, 192, 1.0, n_starts=15)
        assert d["unique"] and d["n_failure_regions"] == 1

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok  ", name)
