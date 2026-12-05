"""Richardsonova–Lucyho iterácia so známym pozadím (klasický algoritmus mikroskopie).

    x_{k+1} = x_k · Hᵀ( y / (H x_k + b) ) / Hᵀ1

Je to EM algoritmus pre Poissonovu vierohodnosť  Σ (Hx + b − y log(Hx + b)),  ktorá je
konvexná. Iterácia zachováva nezápornosť (násobí sa nezáporným číslom) a vierohodnosť
v každom kroku neklesne. Regularizáciou je počet iterácií: priskoré zastavenie dáva
hladký obraz, príliš veľa iterácií zosilní šum.
"""
from __future__ import annotations

import numpy as np


def poisson_nll(y: np.ndarray, mu: np.ndarray) -> float:
    """Záporná logaritmická vierohodnosť bez konštanty: Σ (mu − y log mu)."""
    return float(np.sum(mu - y * np.log(mu)))


def chi2_na_pixel(y: np.ndarray, mu: np.ndarray) -> float:
    """Σ (y − mu)² / mu / m; pri správnom modeli ≈ 1 (rozptyl Poissona = stredná hodnota)."""
    return float(np.mean((y - mu) ** 2 / mu))


def richardson_lucy(H, y: np.ndarray, bg: float, n_iter: int, tvar_x, kazdych: int = 1,
                    zastav_chi2: float | None = None):
    """Generátor: po každých `kazdych` iteráciách vráti (k, x, mu = Hx + b).

    Štart je konštantný obraz so správnym počtom fotónov. Ak je zadané zastav_chi2,
    iterácia skončí (a vráti stav), keď chi2_na_pixel prvýkrát klesne pod túto hodnotu.
    """
    yv = y.ravel().astype(float)
    n = int(np.prod(tvar_x))
    Ht1 = H.T @ np.ones_like(yv)
    x = np.full(n, max((yv - bg).sum() / n, 1e-3))
    mu = H @ x + bg
    for k in range(1, n_iter + 1):
        x = x * (H.T @ (yv / mu)) / Ht1
        mu = H @ x + bg
        stop = zastav_chi2 is not None and chi2_na_pixel(yv, mu) <= zastav_chi2
        if k % kazdych == 0 or k == n_iter or stop:
            yield k, x.reshape(tvar_x), mu.reshape(y.shape)
        if stop:
            return
