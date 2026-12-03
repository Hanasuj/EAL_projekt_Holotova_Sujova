"""Upravený model M03: Tichonov s obmedzením nezápornosti (CVXPY).

    min_x  ||H x - (y - b)||^2 + lam * ||D x||^2     s.t.  x >= 0

Konvexný QP (konvexná kvadratická funkcia + lineárne obmedzenia).
lam je cp.Parameter, takže problém sa skompiluje raz a pre ďalšie lam
sa len znova rieši. Každé riešenie sa ukladá do cache (npz), pri ďalšom
behu sa načíta – jedno riešenie trvá sekundy až desiatky sekúnd.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cvxpy as cp
import numpy as np
import scipy.sparse as sp


@dataclass
class NezapornyModel:
    H: sp.spmatrix
    D: sp.spmatrix
    d: np.ndarray  # y - b ako vektor
    tvar_x: tuple[int, int]
    x: cp.Variable = field(init=False)
    lam: cp.Parameter = field(init=False)
    problem: cp.Problem = field(init=False)

    def __post_init__(self):
        n = self.H.shape[1]
        self.x = cp.Variable(n, nonneg=True, name="x")  # x >= 0 priamo v modeli
        self.lam = cp.Parameter(nonneg=True, name="lam")
        ciel = cp.sum_squares(self.H @ self.x - self.d) + self.lam * cp.sum_squares(self.D @ self.x)
        self.problem = cp.Problem(cp.Minimize(ciel))

    @classmethod
    def zostav(cls, H, D, y, bg, tvar_x):
        return cls(H=H, D=D, d=(y - bg).ravel(), tvar_x=tuple(tvar_x))

    def ries(self, lam: float, solver: str = "CLARABEL", **kw) -> dict:
        """Vyrieši pre dané lam; vráti x (tvar obrazu) a informácie o behu."""
        self.lam.value = float(lam)
        t0 = time.perf_counter()
        self.problem.solve(solver=solver, **kw)
        t = time.perf_counter() - t0
        if self.problem.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"solver {solver} pri lam={lam}: {self.problem.status}")
        x = np.asarray(self.x.value).reshape(self.tvar_x)
        return {
            "x": x,
            "status": self.problem.status,
            "cas_s": t,
            "ciel_solver": float(self.problem.value),
            "solver": solver,
            "iteracie": int(self.problem.solver_stats.num_iters or -1),
        }


def cesta_cache(adresar: Path, lam: float, solver: str = "CLARABEL") -> Path:
    return Path(adresar) / f"nn_{solver.lower()}_lam_{lam:.6e}.npz"


def ries_s_cache(model: NezapornyModel, lam: float, adresar: Path, solver="CLARABEL",
                 prepocitat=False, **kw) -> dict:
    """Načíta riešenie z cache, alebo ho vypočíta a uloží."""
    p = cesta_cache(adresar, lam, solver)
    if p.exists() and not prepocitat:
        z = np.load(p, allow_pickle=False)
        return {"x": z["x"], "status": str(z["status"]), "cas_s": float(z["cas_s"]),
                "ciel_solver": float(z["ciel_solver"]), "solver": str(z["solver"]),
                "iteracie": int(z["iteracie"]), "z_cache": True}
    r = model.ries(lam, solver=solver, **kw)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, lam=lam, **{k: v for k, v in r.items()})
    return {**r, "z_cache": False}
