"""Načítanie dát úlohy M03.

Dáta sú zámerne rozdelené na dve časti:
  * Merania  – to, čo smie vidieť model (y, pozadie b, šírka PSF sigma),
  * Pravda   – len na vyhodnotenie (truth, cells); model ju nesmie použiť.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
VYSTUPY_DIR = Path(__file__).resolve().parent.parent / "vystupy"


@dataclass(frozen=True)
class Merania:
    y: np.ndarray  # 64 x 64, fotóny/px vrátane pozadia
    bg: float      # pozadie b, fotóny/px
    sigma: float   # šírka gaussovskej PSF v px

    @property
    def r(self) -> int:
        """Polomer orezania PSF r = ceil(3 sigma)."""
        return math.ceil(3 * self.sigma)

    @property
    def tvar_x(self) -> tuple[int, int]:
        """Tvar rekonštruovaného obrazu (48 x 48 pri 64 x 64 a r = 8)."""
        return (self.y.shape[0] - 2 * self.r, self.y.shape[1] - 2 * self.r)


@dataclass(frozen=True)
class Pravda:
    truth: np.ndarray  # 48 x 48, ostrý obraz vo fotónoch/px
    cells: np.ndarray  # 48 x 48, 0 = pozadie, 1..K = číslo jadra


def nacitaj_instanciu(cesta: str | Path | None = None) -> tuple[Merania, Pravda]:
    """Načíta instance_0.npz a vráti (merania, pravda)."""
    cesta = Path(cesta) if cesta is not None else DATA_DIR / "instance_0.npz"
    d = np.load(cesta)
    merania = Merania(
        y=np.asarray(d["y"], dtype=float),
        bg=float(d["bg"]),
        sigma=float(d["sigma"]),
    )
    pravda = Pravda(
        truth=np.asarray(d["truth"], dtype=float),
        cells=np.asarray(d["cells"], dtype=np.int32),
    )
    return merania, pravda
