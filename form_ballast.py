"""
Reliability of ballast bearing capacity: FORM (iHL-RF), reference solver, Monte Carlo.

Limit state   Z = q_ult(phi, gamma)/FS - S
              q_ult = S_g * N_g * (0.5*gamma*B - du),  N_g = (N_q-1)*tan(1.4*phi)   (Meyerhof-type factors, strip-footing shape factor S_g)

Random variables (independent), identical in FORM, the reference solver and Monte Carlo:
  phi    Gumbel (maximum type) TRUNCATED to [PHI_LO, PHI_HI]; the underlying (loc, scale) are solved so the
         TRUNCATED distribution has the requested mean and COV.  PHI_HI < 90/1.4 = 64.286 deg, where
         tan(1.4*phi) -> infinity, so N_g is finite and increasing on the whole support.
  gamma  Normal, untruncated (P(gamma <= 0) ~ 1e-20 for COV = 0.11, so truncation is immaterial).
All three methods draw from the same objects returned by make_variables(); none uses a private distribution.
"""
from dataclasses import dataclass, field
from functools import lru_cache
import numpy as np
from scipy import stats, optimize, integrate, ndimage

B, L = 0.25, 2.5                       # sleeper width, length (m)
GAMMA_MEAN, GAMMA_COV = 17.0, 0.11     # kN/m3
PHI_COV = 0.10
PHI_SINGULAR = 90.0 / 1.4              # 64.2857 deg: tan(1.4*phi) is singular here
PHI_LO, PHI_HI = 20.0, 60.0            # bounds of the friction angle distribution (deg)


# ----------------------------------------------------------------------------- mechanics
def q_ult(phi_deg, gamma, du=0.0):
    phi_deg = np.asarray(phi_deg, float)
    if np.any(phi_deg >= PHI_SINGULAR - 1e-6):
        raise ValueError("friction angle at or above the N_gamma singularity (64.286 deg)")
    phi = np.radians(phi_deg)
    Kq = (1 + np.sin(phi)) / (1 - np.sin(phi))
    Nq = Kq * np.exp(np.pi * np.tan(phi))
    Ng = (Nq - 1) * np.tan(1.4 * phi)
    Sg = 1 + 0.1 * Kq * (B / L)
    return Sg * Ng * (0.5 * gamma * B - du)


def g_x(x, S, FS, du=0.0):
    return q_ult(x[0], x[1], du) / FS - S


# ----------------------------------------------------------------------------- distributions
class TruncatedDist:
    """base distribution restricted to [lo, hi]; exposes cdf, pdf, ppf, rvs."""
    def __init__(self, base, lo, hi):
        self.base, self.lo, self.hi = base, lo, hi
        self.Flo, self.Fhi = float(base.cdf(lo)), float(base.cdf(hi))
        self.Z = self.Fhi - self.Flo
        if self.Z <= 0:
            raise ValueError("empty truncation interval")
    def cdf(self, x):
        return np.clip((self.base.cdf(x) - self.Flo) / self.Z, 0.0, 1.0)
    def pdf(self, x):
        x = np.asarray(x, float)
        return np.where((x >= self.lo) & (x <= self.hi), self.base.pdf(x) / self.Z, 0.0)
    def ppf(self, p):
        return self.base.ppf(self.Flo + np.asarray(p, float) * self.Z)
    def rvs(self, size, random_state):
        return self.ppf(random_state.random(size))
    def moments(self):
        f = lambda x: self.base.pdf(x) / self.Z
        m1 = integrate.quad(lambda x: x * f(x), self.lo, self.hi, limit=200)[0]
        m2 = integrate.quad(lambda x: (x - m1) ** 2 * f(x), self.lo, self.hi, limit=200)[0]
        return m1, np.sqrt(m2)


@lru_cache(maxsize=4096)
def _gumbel_trunc_params(mean, sd, lo, hi):
    """(loc, scale) of the underlying Gumbel-max so the truncated distribution has the target mean and sd."""
    scale0 = sd * np.sqrt(6) / np.pi
    x0 = np.array([mean - np.euler_gamma * scale0, scale0])
    def resid(p):
        loc, scale = p
        if scale <= 0: return [1e3, 1e3]
        m, s = TruncatedDist(stats.gumbel_r(loc=loc, scale=scale), lo, hi).moments()
        return [m - mean, s - sd]
    sol, info, ier, msg = optimize.fsolve(resid, x0, full_output=True, xtol=1e-12)
    if ier != 1 or max(abs(np.array(resid(sol)))) > 1e-7:
        raise ValueError(f"cannot moment-match truncated Gumbel (mean={mean}, sd={sd}, bounds=[{lo},{hi}]): {msg}")
    return float(sol[0]), float(sol[1])


@dataclass
class Variables:
    phi: TruncatedDist
    gamma: object
    phi_mean: float
    phi_cov: float
    def x_of_u(self, u):
        pu = stats.norm.cdf(np.clip(u, -9, 9))
        return np.array([float(self.phi.ppf(pu[0])), float(self.gamma.ppf(pu[1]))])


def make_variables(phi_mean, phi_cov=PHI_COV, phi_lo=None, phi_hi=None, gamma_mean=None):
    lo = PHI_LO if phi_lo is None else phi_lo
    hi = PHI_HI if phi_hi is None else phi_hi
    gm = GAMMA_MEAN if gamma_mean is None else gamma_mean
    if not (lo < phi_mean < hi):
        raise ValueError(f"mean friction angle {phi_mean} outside bounds [{lo}, {hi}]")
    loc, scale = _gumbel_trunc_params(round(float(phi_mean), 10), round(float(phi_mean * phi_cov), 10), float(lo), float(hi))
    return Variables(TruncatedDist(stats.gumbel_r(loc=loc, scale=scale), lo, hi),
                     stats.norm(gm, gm * GAMMA_COV), phi_mean, phi_cov)


# ----------------------------------------------------------------------------- FORM (iHL-RF, standard normal space)
def _grad_u(gfun, u, h=1e-5):
    gr = np.zeros(2)
    for i in range(2):
        e = np.zeros(2); e[i] = h
        gr[i] = (gfun(u + e) - gfun(u - e)) / (2 * h)
    return gr


def form(phi_mean, S, FS, phi_cov=PHI_COV, du=0.0, vars_=None, tol_u=1e-9, tol_g=1e-9, tol_beta=1e-10,
         maxit=200, max_halvings=30, armijo=1e-4):
    """
    improved HL-RF with Zhang & Der Kiureghian merit function  m(u) = 0.5|u|^2 + c|G(u)|, c > |u|/|grad G|.
    Convergence requires ALL of: change in design point, change in beta, and the limit-state residual
    |G(u*)| / S small.  A step is accepted only if the Armijo condition holds; otherwise the run stops with
    status 'line_search_failed' (it never accepts an unchecked step).
    Returns dict(beta, converged, status, ...).  Use form_robust() for an automatic fallback.
    """
    V = vars_ or make_variables(phi_mean, phi_cov)
    gfun = lambda u: g_x(V.x_of_u(u), S, FS, du)
    merit = lambda u, c: 0.5 * u @ u + c * abs(gfun(u))
    u, c, status = np.zeros(2), 0.0, "max_iterations"
    beta_old = np.inf
    for it in range(1, maxit + 1):
        gk, gr = gfun(u), _grad_u(gfun, u)
        ng = np.linalg.norm(gr)
        if not np.isfinite(gk) or ng < 1e-14:
            status = "zero_or_invalid_gradient"; break
        d = ((gr @ u - gk) / ng**2) * gr - u                     # HL-RF direction
        c = max(c, 2.0 * np.linalg.norm(u) / ng + 1e-3 / ng)     # penalty re-evaluated each iteration (c > |u|/|grad G|)
        slope = u @ d - c * abs(gk)                               # directional derivative of m along d (grad G . d = -G)
        if slope >= 0 and abs(gk) > 0:                            # make d a descent direction for m
            c = 1.5 * max(u @ d, 0.0) / abs(gk) + c
            slope = u @ d - c * abs(gk)
        accepted, lam = False, 1.0
        m0 = merit(u, c)
        for _ in range(max_halvings + 1):
            un = u + lam * d
            if np.all(np.isfinite(un)) and merit(un, c) <= m0 + armijo * lam * min(slope, 0.0) + 1e-14:
                accepted = True; break
            lam *= 0.5
        if not accepted:
            status = "line_search_failed"; break
        du_norm = np.linalg.norm(un - u)
        u = un
        beta_new = np.linalg.norm(u)
        resid = abs(gfun(u)) / max(abs(S), 1.0)
        if du_norm <= tol_u * (1 + np.linalg.norm(u)) and abs(beta_new - beta_old) <= tol_beta * (1 + beta_new) and resid <= tol_g:
            status = "converged"; break
        beta_old = beta_new
    x = V.x_of_u(u)
    g_med = gfun(np.zeros(2))                                     # sign: is the median point (u = 0) safe?
    beta = np.linalg.norm(u) * (1.0 if g_med >= 0 else -1.0)
    alpha = u / max(np.linalg.norm(u), 1e-300)
    resid = abs(gfun(u)) / max(abs(S), 1.0)
    return dict(beta=beta, converged=(status == "converged"), status=status, iters=it, u_star=u, x_star=x,
                alpha=alpha, g_star=gfun(u), residual=resid)


# ----------------------------------------------------------------------------- reference solver
def form_reference(phi_mean, S, FS, phi_cov=PHI_COV, du=0.0, vars_=None, n_starts=12, tol_g=1e-6, seed=0):
    """
    Independent check: min |u|^2 s.t. G(u) = 0 by SLSQP from several starts (same variables/bounds as form()).
    Never raises on solver failure: returns converged=False, beta=nan, status explaining why.
    """
    V = vars_ or make_variables(phi_mean, phi_cov)
    gfun = lambda u: g_x(V.x_of_u(u), S, FS, du)
    rng = np.random.default_rng(seed)
    starts = [np.zeros(2), np.array([-1., -1.]), np.array([-2., 0.]), np.array([0., -2.]), np.array([1., 1.])]
    starts += [rng.uniform(-4, 4, 2) for _ in range(max(0, n_starts - len(starts)))]
    found, msgs = [], []
    for u0 in starts:
        try:
            r = optimize.minimize(lambda u: u @ u, u0, method="SLSQP", bounds=[(-8, 8)] * 2,
                                  constraints=[{"type": "eq", "fun": gfun}], options=dict(ftol=1e-14, maxiter=500))
        except Exception as ex:                                   # e.g. singular evaluation
            msgs.append(str(ex)); continue
        if r.success and np.all(np.isfinite(r.x)) and abs(gfun(r.x)) / max(abs(S), 1.0) <= tol_g:
            found.append(r.x)
        else:
            msgs.append(r.message if hasattr(r, "message") else "failed")
    if not found:
        return dict(beta=np.nan, converged=False, status="slsqp_failed: " + "; ".join(sorted(set(msgs)))[:200],
                    n_found=0, u_star=None, distinct=[])
    norms = np.array([np.linalg.norm(u) for u in found])
    best = found[int(np.argmin(norms))]
    g_med = gfun(np.zeros(2))
    distinct = []
    for u in found:
        if not any(np.linalg.norm(u - v) < 1e-3 for v in distinct): distinct.append(u)
    return dict(beta=float(norms.min()) * (1.0 if g_med >= 0 else -1.0), converged=True, status="converged",
                n_found=len(found), u_star=best, distinct=distinct)


def form_robust(phi_mean, S, FS, **kw):
    """iHL-RF first; if it does not converge, fall back on the reference solver; raise only if both fail."""
    r = form(phi_mean, S, FS, **kw)
    if r["converged"]: return r
    ref = form_reference(phi_mean, S, FS, **{k: v for k, v in kw.items() if k in ("phi_cov", "du", "vars_")})
    if ref["converged"]:
        r = dict(r); r.update(beta=ref["beta"], converged=True, status="fallback_reference", u_star=ref["u_star"])
        return r
    raise RuntimeError(f"FORM failed: {r['status']}; reference: {ref['status']}")


# ----------------------------------------------------------------------------- Monte Carlo with confidence intervals
def monte_carlo(phi_mean, S, FS, phi_cov=PHI_COV, du=0.0, vars_=None, n=2_000_000, seed=1, chunk=1_000_000, conf=0.95):
    """
    Same variables as FORM (truncated Gumbel phi, normal gamma).  Returns the number of failures, Pf with an exact
    Clopper-Pearson interval, and beta = -Phi^-1(Pf) with the corresponding interval (monotone transform).
    """
    V = vars_ or make_variables(phi_mean, phi_cov)
    rng = np.random.default_rng(seed)
    nf, done = 0, 0
    while done < n:
        m = min(chunk, n - done)
        phi = V.phi.rvs(m, rng); gam = V.gamma.rvs(m, random_state=rng)
        nf += int(np.count_nonzero(q_ult(phi, gam, du) / FS - S <= 0.0)); done += m
    a = (1 - conf) / 2
    pf = nf / n
    lo = 0.0 if nf == 0 else stats.beta.ppf(a, nf, n - nf + 1)
    hi = 1.0 if nf == n else stats.beta.ppf(1 - a, nf + 1, n - nf)
    tob = lambda p: -stats.norm.ppf(p) if 0 < p < 1 else (np.inf if p == 0 else -np.inf)
    return dict(n=n, n_fail=nf, pf=pf, pf_ci=(float(lo), float(hi)), beta=tob(pf), beta_ci=(tob(hi), tob(lo)), conf=conf)


# ----------------------------------------------------------------------------- multiple design points
def check_design_points(phi_mean, S, FS, phi_cov=PHI_COV, du=0.0, vars_=None, grid=801, extent=8.0, n_starts=60, seed=0):
    """
    (a) monotonicity: if dG/dphi > 0 and dG/dgamma > 0 on the support, the failure domain {G<0} is a single connected
        region bounded by one surface, so the design point is unique;
    (b) numerical scan: label connected components of {G<0} on a grid in standard normal space;
    (c) multi-start: collect distinct local minima of |u| on G = 0 from many random starts.
    """
    V = vars_ or make_variables(phi_mean, phi_cov)
    gfun = lambda u: g_x(V.x_of_u(u), S, FS, du)
    # (a)
    ph = np.linspace(V.phi.lo + 1e-3, V.phi.hi - 1e-3, 400); gam = np.linspace(V.gamma.ppf(1e-6), V.gamma.ppf(1 - 1e-6), 50)
    P, G = np.meshgrid(ph, gam, indexing="ij"); Q = q_ult(P, G) / FS - S
    monotone = bool(np.all(np.diff(Q, axis=0) > 0) and np.all(np.diff(Q, axis=1) > 0))
    # (b)
    ug = np.linspace(-extent, extent, grid)
    Pu = V.phi.ppf(stats.norm.cdf(ug))[:, None] * np.ones((1, grid))
    Gu = V.gamma.ppf(stats.norm.cdf(ug))[None, :] * np.ones((grid, 1))
    Z = q_ult(Pu, Gu, du) / FS - S
    labels, n_regions = ndimage.label(Z < 0)
    # (c)
    rng = np.random.default_rng(seed); sols = []
    for _ in range(n_starts):
        u0 = rng.uniform(-6, 6, 2)
        try:
            r = optimize.minimize(lambda u: u @ u, u0, method="SLSQP", bounds=[(-8, 8)] * 2,
                                  constraints=[{"type": "eq", "fun": gfun}], options=dict(ftol=1e-14, maxiter=500))
        except Exception:
            continue
        if r.success and abs(gfun(r.x)) / max(abs(S), 1.0) < 1e-6:
            if not any(np.linalg.norm(r.x - v) < 1e-3 for v in sols): sols.append(r.x)
    return dict(monotone_in_both_variables=monotone, n_failure_regions=int(n_regions),
                n_distinct_design_points=len(sols), design_point_norms=sorted(float(np.linalg.norm(v)) for v in sols),
                unique=(monotone and n_regions <= 1 and len(sols) <= 1))
