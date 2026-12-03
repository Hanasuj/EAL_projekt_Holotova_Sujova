"""Základný model M03: Tichonovova dekonvolúcia a „rýchla oprava“ orezom.

    min_x  ||H x - (y - b)||^2 + lam * ||D x||^2      (bez obmedzení)

Optimum spĺňa normálne rovnice (H^T H + lam D^T D) x = H^T (y - b).
Pre lam > 0 je matica kladne definitná (ker H ∩ ker D = {0}), riešenie je jediné.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp


@dataclass
class TichonovSolver:
    """Predpočíta H^T H, D^T D a H^T (y - b); potom rieši pre ľubovoľné lam."""

    HtH: np.ndarray
    DtD: np.ndarray
    Htd: np.ndarray
    tvar_x: tuple[int, int]

    @classmethod
    def zostav(cls, H: sp.spmatrix, D: sp.spmatrix, y: np.ndarray, bg: float, tvar_x):
        d = (y - bg).ravel()
        return cls(
            HtH=(H.T @ H).toarray(),
            DtD=(D.T @ D).toarray(),
            Htd=H.T @ d,
            tvar_x=tuple(tvar_x),
        )

    def ries(self, lam: float) -> np.ndarray:
        """x(lam) ako obraz tvaru tvar_x (Choleského rozklad, matica je SPD)."""
        A = self.HtH + lam * self.DtD
        x = la.solve(A, self.Htd, assume_a="pos")
        return x.reshape(self.tvar_x)


def orez(x: np.ndarray) -> np.ndarray:
    """Rýchla oprava: záporné pixely nastaví na nulu (dodatočne, mimo modelu)."""
    return np.maximum(x, 0.0)


def ciel(x: np.ndarray, H: sp.spmatrix, D: sp.spmatrix, y: np.ndarray, bg: float, lam: float) -> dict:
    """Hodnota pôvodného cieľa a jeho dve zložky."""
    xv = x.ravel()
    fit = float(np.sum((H @ xv - (y - bg).ravel()) ** 2))
    hlad = float(np.sum((D @ xv) ** 2))
    return {"fit": fit, "hladkost": hlad, "ciel": fit + lam * hlad}


def zaporne_fotony(x: np.ndarray, cells: np.ndarray | None = None) -> dict:
    """Koľko a kde je záporných fotónov (cells len na vyhodnotenie polohy)."""
    neg = np.minimum(x, 0.0)
    out = {
        "pocet_zapornych_px": int((x < 0).sum()),
        "zaporna_hmota": float(-neg.sum()),
        "kladna_hmota": float(np.maximum(x, 0).sum()),
        "min_hodnota": float(x.min()),
    }
    if cells is not None:
        pozadie = cells == 0
        out["zaporna_hmota_na_pozadi"] = float(-neg[pozadie].sum())
        out["zaporna_hmota_v_jadrach"] = float(-neg[~pozadie].sum())
    return out
