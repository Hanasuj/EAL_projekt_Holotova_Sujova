"""Voľba regularizačného parametra lambda LEN z nameraných dát (bez pravdy).

Pravidlá:
  * princíp diskrepancie: ||H x_lam − (y − b)||² = tau · Σ y
        (pri Poissonovom šume E||y − Hx − b||² = Σ μ ≈ Σ y)
  * L-krivka: bod maximálnej krivosti krivky (log fit, log ||Dx||²)
  * GCV (zovšeobecnená krížová validácia): min  m·||r||² / (m − tr A_lam)²;
    pre nezáporný model s aktívnou množinou (riešenie je lokálne lineárne v y
    na voľných pixeloch).
Žiadna funkcia tu nesmie dostať truth ani cells.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as la
from scipy.optimize import brentq


def ciel_diskrepancie(y: np.ndarray, tau: float = 1.0) -> float:
    """Očakávaná veľkosť šumu odhadnutá z dát: tau · Σ y."""
    return float(tau * np.sum(y))


def diskrepancia_z_mriezky(lambdy: np.ndarray, fit: np.ndarray, ciel: float) -> float:
    """Lambda, kde fit(λ) pretne cieľ (lineárna interpolácia v log λ, log fit).

    fit(λ) je rastúca funkcia λ; ak cieľ leží mimo rozsahu, vráti krajný bod.
    """
    lf, ll = np.log(fit), np.log(lambdy)
    if ciel <= fit[0]:
        return float(lambdy[0])
    if ciel >= fit[-1]:
        return float(lambdy[-1])
    j = int(np.searchsorted(fit, ciel))
    t = (np.log(ciel) - lf[j - 1]) / (lf[j] - lf[j - 1])
    return float(np.exp(ll[j - 1] + t * (ll[j] - ll[j - 1])))


def diskrepancia_tichonov(solver, H, d: np.ndarray, ciel: float, lo=1e-6, hi=1e2) -> float:
    """Presný koreň fit(λ) = ciel pre Tichonov (Brentova metóda v log λ)."""
    def g(t):
        x = solver.ries(np.exp(t)).ravel()
        return np.sum((H @ x - d) ** 2) - ciel
    return float(np.exp(brentq(g, np.log(lo), np.log(hi), xtol=1e-4)))


def diskrepancia_bisekcia(ries, ciel: float, lo: float, hi: float, iteracie: int = 7) -> tuple[float, list]:
    """Bisekcia v log λ pre model, kde jedno riešenie je drahé (nezáporný model).

    ries(lam) -> fit(lam). Fit je rastúci v λ, takže stačí ~7 riešení na presnosť
    faktora (hi/lo)^(1/128).
    """
    a, b = np.log(lo), np.log(hi)
    hist = []
    for _ in range(iteracie):
        c = 0.5 * (a + b)
        f = ries(float(np.exp(c)))
        hist.append((float(np.exp(c)), float(f)))
        if f < ciel:
            a = c
        else:
            b = c
    return float(np.exp(0.5 * (a + b))), hist


def krivost_l_krivky(lambdy: np.ndarray, fit: np.ndarray, hladkost: np.ndarray) -> np.ndarray:
    """Krivosť krivky (ξ, η) = (log fit, log ||Dx||²) parametrizovanej t = log λ.

    κ = (ξ' η'' − η' ξ'') / (ξ'² + η'²)^{3/2}; roh L-krivky = maximum κ.
    """
    t = np.log(lambdy)
    xi, eta = np.log(fit), np.log(hladkost)
    x1, y1 = np.gradient(xi, t), np.gradient(eta, t)
    x2, y2 = np.gradient(x1, t), np.gradient(y1, t)
    return (x1 * y2 - y1 * x2) / (x1**2 + y1**2) ** 1.5


def l_krivka(lambdy, fit, hladkost) -> tuple[int, np.ndarray]:
    k = krivost_l_krivky(lambdy, fit, hladkost)
    vnutro = np.arange(2, len(lambdy) - 2)  # okraje mriežky majú nepresné derivácie
    return int(vnutro[np.argmax(k[vnutro])]), k


def stopa_tichonov(HtH: np.ndarray, DtD: np.ndarray, lam: float) -> float:
    """tr A_λ = tr( H (HᵀH + λDᵀD)⁻¹ Hᵀ ) = tr( (HᵀH + λDᵀD)⁻¹ HᵀH )  (efektívny počet parametrov)."""
    Q = HtH + lam * DtD
    return float(np.trace(la.solve(Q, HtH, assume_a="pos")))


def stopa_nezaporny(x: np.ndarray, HtH: np.ndarray, DtD: np.ndarray, lam: float, tol: float = 1e-6) -> float:
    """Ako stopa_tichonov, ale len na voľných pixeloch (aktívna množina je pevná)."""
    F = x.ravel() > tol * x.max()
    Q = HtH[np.ix_(F, F)] + lam * DtD[np.ix_(F, F)]
    return float(np.trace(la.solve(Q, HtH[np.ix_(F, F)], assume_a="pos")))


def gcv(fit: float, stopa: float, m: int) -> float:
    """GCV(λ) = m ||r||² / (m − tr A)²."""
    return m * fit / (m - stopa) ** 2
