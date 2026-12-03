"""Integračné testy nad uloženými výsledkami (vystupy/cache).

Ak cache neexistuje (napr. čerstvé repo), testy sa preskočia; po behu
`uv run python model-uloha/reseni.py` overia, že uložené riešenia CVXPY
sú naozaj optimá na skutočných dátach.
"""
from pathlib import Path

import numpy as np
import pytest

from m03.data import VYSTUPY_DIR, nacitaj_instanciu
from m03.kontroly import dualna_medzera, hodnota_ciela, kkt
from m03.model import diferencna_matica, gauss_psf, konvolucna_matica
from m03.tichonov import TichonovSolver

CACHE = Path(VYSTUPY_DIR) / "cache"
SUBORY = sorted(CACHE.glob("nn_clarabel_lam_*.npz")) if CACHE.exists() else []


@pytest.fixture(scope="module")
def u():
    m, _ = nacitaj_instanciu()
    H = konvolucna_matica(m.tvar_x, gauss_psf(m.sigma))
    D = diferencna_matica(m.tvar_x)
    d = (m.y - m.bg).ravel()
    return m, H, D, d, TichonovSolver.zostav(H, D, m.y, m.bg, m.tvar_x)


@pytest.mark.skipif(not SUBORY, reason="cache riešení zatiaľ neexistuje (spusti reseni.py)")
def test_vsetky_ulozene_riesenia_su_optimalne(u):
    m, H, D, d, S = u
    dtd = float(d @ d)
    for f in SUBORY:
        z = np.load(f)
        lam, x = float(z["lam"]), z["x"]
        k = kkt(x, H, D, d, lam)
        g = dualna_medzera(x, S.HtH, S.DtD, S.Htd, dtd, lam)
        assert k["primarna"] < 1e-8, f.name
        assert k["proj_grad"] < 1e-3, f.name
        assert g["medzera_rel"] < 1e-7, f.name
        assert float(z["ciel_solver"]) == pytest.approx(hodnota_ciela(x, H, D, d, lam), rel=1e-6), f.name


@pytest.mark.skipif(not (CACHE / "pozadie_b_neznama_lam_5.623413e-03.npz").exists(), reason="cache experimentu chýba")
def test_odhad_pozadia_na_skutocnych_datach():
    z = np.load(CACHE / "pozadie_b_neznama_lam_5.623413e-03.npz")
    assert abs(float(z["b"]) - 20.0) < 1.0
    assert z["x"].min() >= -1e-8
