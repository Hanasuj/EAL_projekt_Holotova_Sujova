"""Vlastný experiment M03: čo spraví zle odhadnuté pozadie b a čo pomôže.

* Tichonov / nezáporný model s pevným (chybným) b̂,
* rozšírenie: pozadie ako ďalšia neznáma (skalár b >= 0). Úloha zostáva
  konvexná – b vstupuje lineárne: ||Hx + b·1 − y||² + lam ||Dx||².
"""
from __future__ import annotations

import time

import cvxpy as cp
import numpy as np
import scipy.linalg as la


def tichonov_b_neznama(HtH, DtD, H, y: np.ndarray, lam: float, tvar_x) -> tuple[np.ndarray, float]:
    """min_{x,b} ||Hx + b1 − y||² + lam||Dx||² (bez obmedzení) – rozšírené normálne rovnice.

    [HᵀH + lam DᵀD   Hᵀ1] [x]   [Hᵀy]
    [1ᵀH             m  ] [b] = [1ᵀy]
    """
    yv = y.ravel()
    m = yv.size
    h1 = np.asarray(H.sum(axis=0)).ravel()  # Hᵀ1 (= 1 pri normovanej PSF a plnej konvolúcii)
    n = HtH.shape[0]
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = HtH + lam * DtD
    A[:n, n] = A[n, :n] = h1
    A[n, n] = m
    rhs = np.concatenate([H.T @ yv, [yv.sum()]])
    z = la.solve(A, rhs, assume_a="pos")
    return z[:n].reshape(tvar_x), float(z[n])


def nezaporny_b_neznama(H, D, y: np.ndarray, lam: float, tvar_x, solver="CLARABEL") -> dict:
    """min_{x>=0, b>=0} ||Hx + b1 − y||² + lam||Dx||²  (konvexný QP)."""
    x = cp.Variable(H.shape[1], nonneg=True)
    b = cp.Variable(nonneg=True)
    obj = cp.sum_squares(H @ x + b - y.ravel()) + lam * cp.sum_squares(D @ x)
    pr = cp.Problem(cp.Minimize(obj))
    t0 = time.perf_counter()
    pr.solve(solver=solver)
    return {"x": np.asarray(x.value).reshape(tvar_x), "b": float(b.value), "status": pr.status,
            "cas_s": time.perf_counter() - t0, "ciel": float(pr.value)}


def posun_tichonova(HtH, DtD, H, lam: float, tvar_x) -> np.ndarray:
    """u = (HᵀH + lam DᵀD)⁻¹ Hᵀ1: o koľko sa zmení Tichonovovo riešenie, keď b̂ = b + 1.

    Tichonov je lineárny: x(b̂) = x(b) − (b̂ − b)·u  (presne, pre akékoľvek dáta).
    """
    h1 = np.asarray(H.sum(axis=0)).ravel()
    return la.solve(HtH + lam * DtD, h1, assume_a="pos").reshape(tvar_x)
