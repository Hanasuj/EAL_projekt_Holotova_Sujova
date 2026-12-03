"""Vlastný riešič nezáporného modelu bez CVXPY: primárno-duálna aktívna množina.

    min_x  xᵀQx − 2cᵀx     s.t.  x >= 0,      Q = HᵀH + lam DᵀD (kladne definitná), c = Hᵀ(y − b)

Je to tá istá úloha ako v m03/nezaporny.py (cieľ sa líši len o konštantu ||y − b||²).
KKT: μ = Qx − c (polovica gradientu), x >= 0, μ >= 0, x_i μ_i = 0.

Metóda: pre danú množinu voľných pixelov F vyriešime Q_FF x_F = c_F (Choleskyho rozklad),
ostatné pixely sú nulové. Novú množinu určí znamienko x − μ. Keď sa množina nezmení,
sú splnené všetky KKT podmienky a x je optimum. Jedno λ trvá desatiny sekundy, preto
tento riešič používajú experimenty, ktoré potrebujú stovky riešení (kroky 10 až 12).
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as la


def ries_nezaporne(Q: np.ndarray, c: np.ndarray, x0: np.ndarray | None = None, max_iter: int = 200) -> dict:
    """Vráti {"x", "iteracie", "konvergoval"}; x je vektor."""
    n = c.size
    if x0 is None:
        x = np.maximum(la.solve(Q, c, assume_a="pos"), 0.0)  # štart: orezaný Tichonov
    else:
        x = np.asarray(x0, dtype=float).ravel().copy()
    mu = Q @ x - c
    volne = (x - mu) > 0
    videne = set()
    for it in range(1, max_iter + 1):
        x = np.zeros(n)
        if volne.any():
            x[volne] = la.solve(Q[np.ix_(volne, volne)], c[volne], assume_a="pos")
        mu = Q @ x - c
        mu[volne] = 0.0
        nove = (x - mu) > 0
        if (nove == volne).all():
            return {"x": x, "iteracie": it, "konvergoval": True}
        kluc = nove.tobytes()
        if kluc in videne:
            # cyklus: opatrný krok – vyhoď len záporné voľné, inak pridaj jeden najhorší pixel
            zle_x = volne & (x < 0)
            nove = volne.copy()
            if zle_x.any():
                nove[zle_x] = False
            else:
                j = np.where((~volne) & (mu < 0))[0]
                nove[j[np.argmin(mu[j])]] = True
        videne.add(kluc)
        volne = nove
    return {"x": np.maximum(x, 0.0), "iteracie": max_iter, "konvergoval": False}


def kkt_porusenie(x: np.ndarray, Q: np.ndarray, c: np.ndarray, tol_aktivne: float = 1e-9) -> dict:
    """Porušenia KKT relatívne k mierke gradientu ||2c||_∞ (nezávislá kontrola riešenia)."""
    x = x.ravel()
    g = 2 * (Q @ x - c)
    s = float(np.abs(2 * c).max())
    xmax = float(x.max()) if x.max() > 0 else 1.0
    akt = x <= tol_aktivne * xmax
    return {
        "primarna": max(0.0, -float(x.min())) / xmax,
        "stacionarita": float(np.abs(g[~akt]).max()) / s if (~akt).any() else 0.0,
        "dualna": max(0.0, -float(g[akt].min())) / s if akt.any() else 0.0,
    }
