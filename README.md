# ballast-form-solver

A small, tested FORM (first-order reliability) solver for the bearing capacity of railway ballast.

- Limit state `Z = q_ult(phi, gamma)/FS - S`, `q_ult = S_g N_g (0.5 gamma B - du)`, `N_g = (N_q - 1) tan(1.4 phi)`.
- `phi`: Gumbel (maximum type) **truncated** to a physical range (default 20-60 degrees; `N_g` is singular at 64.286 degrees), with the underlying parameters solved so the truncated distribution keeps the requested mean and COV. `gamma`: normal.
- Solvers: improved HL-RF in standard normal space (merit function, Armijo line search, convergence on design-point change **and** limit-state residual); an independent SLSQP reference solver that reports failure instead of crashing; Monte Carlo with failure counts and exact 95% intervals; a check for multiple design points.
- FORM, the reference solver and Monte Carlo use the same distribution objects.

```python
from form_ballast import make_variables, form, monte_carlo
V = make_variables(46.6)                  # mean friction angle (deg), COV 0.10
r = form(46.6, S=192.0, FS=1.0, vars_=V)  # S = applied stress (kPa)
print(r["beta"], r["converged"], r["status"])
mc = monte_carlo(46.6, 192.0, 1.0, vars_=V, n=1_000_000)
print(mc["beta"], mc["beta_ci"], mc["n_fail"])
```

```
pip install -r requirements.txt
python test_form.py
```

Defaults (`B = 0.25 m`, `L = 2.5 m`, unit weight 17 kN/m3 with COV 0.11, friction-angle bounds 20-60 degrees) are module constants in `form_ballast.py`.
Absolute values of beta depend on `FS`, the friction-angle COV, the bounds and the applied stress, so use them mainly to compare cases. The formulation has no cohesion term.

## Citation
If you use this code, please cite it using `CITATION.cff` (GitHub shows a "Cite this repository" button).

MIT licence (see `LICENSE`).
