"""Metriky kvality rekonštrukcie proti pravde (len na vyhodnotenie).

Žiadna funkcia tu nesmie byť použitá v modeli ani pri voľbe lambda bez pravdy.

Zvolené metriky (zdôvodnenie v kroky/krok04_teoria.md):
  rmse            – celková chyba obrazu (fotóny/px)
  rmse_jadra      – chyba vnútri masiek jadier (tvar a ostrosť jadier)
  rmse_pozadie    – chyba na pozadí (cells == 0), pravda je tam takmer všade 0
  jas_pozadia     – súčet x na pozadí so znamienkom (falošné fotóny mimo jadier)
  jas_mape        – priemerná |relatívna chyba| integrovaného jasu jadra  ← hlavná
  jas_max         – najhoršie jadro (|relatívna chyba|)
  jas_bias        – priemerná relatívna chyba so znamienkom (systematický posun)
"""
from __future__ import annotations

import numpy as np

HLAVNA_METRIKA = "jas_mape"

POPIS = {
    "rmse": "RMSE celého obrazu [fotóny/px]",
    "rmse_jadra": "RMSE v maskách jadier [fotóny/px]",
    "rmse_pozadie": "RMSE na pozadí [fotóny/px]",
    "jas_pozadia": "Σx na pozadí [fotóny] (pravda: %.0f)",
    "jas_mape": "jas jadier: priemer |rel. chyby|",
    "jas_max": "jas jadier: max |rel. chyby|",
    "jas_bias": "jas jadier: priemerná rel. chyba (bias)",
}


def jasy_jadier(x: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Integrovaný jas každého jadra k = 1..K (súčet x cez masku jadra)."""
    K = int(cells.max())
    return np.bincount(cells.ravel(), weights=x.ravel(), minlength=K + 1)[1:]


def vyhodnot(x: np.ndarray, truth: np.ndarray, cells: np.ndarray) -> dict[str, float]:
    e = x - truth
    jadra = cells > 0
    jt, jx = jasy_jadier(truth, cells), jasy_jadier(x, cells)
    rel = (jx - jt) / jt
    return {
        "rmse": float(np.sqrt(np.mean(e**2))),
        "rmse_jadra": float(np.sqrt(np.mean(e[jadra] ** 2))),
        "rmse_pozadie": float(np.sqrt(np.mean(e[~jadra] ** 2))),
        "jas_pozadia": float(x[~jadra].sum()),
        "jas_mape": float(np.mean(np.abs(rel))),
        "jas_max": float(np.max(np.abs(rel))),
        "jas_bias": float(np.mean(rel)),
    }


def oraklove_lambda(lambdy: np.ndarray, hodnoty: np.ndarray) -> tuple[int, float]:
    """Index a hodnota lambda s najmenšou hodnotou metriky (menej = lepšie)."""
    i = int(np.argmin(hodnoty))
    return i, float(lambdy[i])
