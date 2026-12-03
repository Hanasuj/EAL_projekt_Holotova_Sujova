"""Nezávislé kontroly optimality pre úlohu  min f(x) = ||Hx - d||^2 + lam ||Dx||^2,  x >= 0.

Všetko je počítané vlastným numpy kódom, nezávisle od CVXPY:
  * KKT podmienky (prípustnosť, stacionarita, duálna prípustnosť, komplementarita),
  * prepočet cieľa,
  * duálna (Lagrangeova) dolná hranica a duálna medzera – certifikát optimality,
  * riešenie iným solverom (OSQP cez CVXPY, scipy.optimize.lsq_linear bez CVXPY).
"""
from __future__ import annotations

import time

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.optimize import lsq_linear


def gradient(x: np.ndarray, H: sp.spmatrix, D: sp.spmatrix, d: np.ndarray, lam: float) -> np.ndarray:
    """∇f(x) = 2 Hᵀ(Hx − d) + 2 lam DᵀD x."""
    xv = x.ravel()
    return 2 * (H.T @ (H @ xv - d)) + 2 * lam * (D.T @ (D @ xv))


def hodnota_ciela(x, H, D, d, lam) -> float:
    xv = x.ravel()
    return float(np.sum((H @ xv - d) ** 2) + lam * np.sum((D @ xv) ** 2))


def kkt(x: np.ndarray, H, D, d, lam, tol_aktivne: float = 1e-6) -> dict:
    """Porušenia KKT podmienok, relatívne k mierke gradientu s = ||∇f(0)||_∞ = ||2Hᵀd||_∞.

    Pixel je aktívny (na hranici x = 0), ak x_i <= tol_aktivne * max(x).
      primarna      max(0, −min x) / max x         (x >= 0)
      stacionarita  max |g_i| na voľných pixeloch / s   (g_i = 0)
      dualna        max(0, −min g_i) na aktívnych / s   (g_i >= 0, teda μ_i = g_i >= 0)
      komplementarita  max |x_i g_i| / (s · max x)
      proj_grad     ||x − max(x − g/L, 0)||_∞ · L / s, L = 2·||Q||  (jedno číslo, nezávisí od tol)
    """
    xv = x.ravel()
    g = gradient(x, H, D, d, lam)
    s = float(np.abs(2 * (H.T @ d)).max())
    xmax = float(xv.max()) if xv.max() > 0 else 1.0
    akt = xv <= tol_aktivne * xmax
    L = 2 * (1.0 + 8.0 * lam)  # horná hranica ||Q||: ||H||<=1, ||D||^2<=8
    proj = np.abs(xv - np.maximum(xv - g / L, 0)).max() * L / s
    return {
        "primarna": max(0.0, -float(xv.min())) / xmax,
        "stacionarita": float(np.abs(g[~akt]).max()) / s if (~akt).any() else 0.0,
        "dualna": max(0.0, -float(g[akt].min())) / s if akt.any() else 0.0,
        "komplementarita": float(np.abs(xv * g).max()) / (s * xmax),
        "proj_grad": float(proj),
        "podiel_aktivnych": float(akt.mean()),
    }


def dualna_medzera(x: np.ndarray, HtH: np.ndarray, DtD: np.ndarray, Htd: np.ndarray, dtd: float, lam: float) -> dict:
    """Lagrangeova dolná hranica a duálna medzera.

    L(x, μ) = f(x) − μᵀx, μ >= 0. Pre pevné μ je L kvadratická v x s minimom
    x(μ) = Q⁻¹(Hᵀd + μ/2), Q = HᵀH + lam DᵀD. Duálna funkcia q(μ) = L(x(μ), μ)
    je dolná hranica optima p* (slabá dualita). Za μ berieme max(∇f(x̂), 0)
    (KKT odhad multiplikátorov). Medzera f(x̂) − q(μ) >= f(x̂) − p* >= 0.
    """
    Q = HtH + lam * DtD
    xv = x.ravel()
    f = float(xv @ Q @ xv - 2 * Htd @ xv + dtd)
    g = 2 * (Q @ xv - Htd)
    mu = np.maximum(g, 0.0)
    xm = la.solve(Q, Htd + mu / 2, assume_a="pos")
    q = float(xm @ Q @ xm - 2 * Htd @ xm + dtd - mu @ xm)
    return {"f": f, "dolna_hranica": q, "medzera": f - q, "medzera_rel": (f - q) / f}


def ries_lsq_linear(H, D, d, lam, tol: float = 1e-12) -> dict:
    """Iný solver bez CVXPY: ohraničené najmenšie štvorce min ||[H; √lam D] x − [d; 0]||², x >= 0."""
    A = sp.vstack([H, np.sqrt(lam) * D]).tocsr()
    b = np.concatenate([d, np.zeros(D.shape[0])])
    t0 = time.perf_counter()
    r = lsq_linear(A, b, bounds=(0, np.inf), method="trf", tol=tol, lsmr_tol="auto", max_iter=5000)
    return {"x": r.x, "cas_s": time.perf_counter() - t0, "status": int(r.status), "iteracie": int(r.nit)}
