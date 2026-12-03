"""Batéria zámerne pokazených riešení na SKUTOČNÝCH dátach (instance_0).

Referencia: optimum nezáporného modelu pri λ*_jas = 5,62e-3 vypočítané OSQP
s polishing (presné KKT). Každé pokazené riešenie musí neprejsť kontrolou
optimality (projektovaný gradient alebo prípustnosť) a mať vyšší cieľ.
"""
import numpy as np
import pytest

from m03.data import nacitaj_instanciu
from m03.kontroly import dualna_medzera, hodnota_ciela, kkt
from m03.metriky import vyhodnot
from m03.model import diferencna_matica, dopredny_model, gauss_psf, konvolucna_matica, statistiky_rezidui
from m03.nezaporny import NezapornyModel
from m03.tichonov import TichonovSolver

LAM = 5.623413e-3
TOL_OPT = 1e-6  # projektovaný gradient optima (OSQP polishing ~1e-15)
TOL_ZLE = 1e-3  # pokazené riešenie musí byť aspoň o 3 rády horšie


@pytest.fixture(scope="module")
def u():
    m, p = nacitaj_instanciu()
    H = konvolucna_matica(m.tvar_x, gauss_psf(m.sigma))
    D = diferencna_matica(m.tvar_x)
    d = (m.y - m.bg).ravel()
    S = TichonovSolver.zostav(H, D, m.y, m.bg, m.tvar_x)
    opt = NezapornyModel.zostav(H, D, m.y, m.bg, m.tvar_x).ries(
        LAM, solver="OSQP", eps_abs=1e-9, eps_rel=1e-9, max_iter=400000, polishing=True)["x"]
    return {"m": m, "p": p, "H": H, "D": D, "d": d, "S": S, "opt": opt}


def test_referencne_optimum_prejde(u):
    k = kkt(u["opt"], u["H"], u["D"], u["d"], LAM)
    assert k["primarna"] == 0 and k["proj_grad"] < TOL_OPT
    g = dualna_medzera(u["opt"], u["S"].HtH, u["S"].DtD, u["S"].Htd, float(u["d"] @ u["d"]), LAM)
    assert g["medzera_rel"] < 1e-8


def _pokaz(u, ako):
    m, H, D, S, x = u["m"], u["H"], u["D"], u["S"], u["opt"].copy()
    rng = np.random.default_rng(42)
    if ako == "orez Tichonova":
        return np.maximum(S.ries(LAM), 0)
    if ako == "Tichonov bez obmedzenia":
        return S.ries(LAM)
    if ako == "posun o 1 px":
        return np.roll(x, 1, axis=0)
    if ako == "transpozícia (prehodené osi)":
        return x.T.copy()
    if ako == "pridaný šum":
        return np.maximum(x + rng.normal(0, 2.0, x.shape), 0)
    if ako == "jeden záporný pixel":
        x[10, 10] = -5.0
        return x
    if ako == "riešenie pre iné λ (10×)":
        return NezapornyModel.zostav(H, D, m.y, m.bg, m.tvar_x).ries(
            10 * LAM, solver="OSQP", eps_abs=1e-9, eps_rel=1e-9, max_iter=400000, polishing=True)["x"]
    if ako == "riešenie pre zlé pozadie (b̂ = 22)":
        return NezapornyModel.zostav(H, D, m.y, 22.0, m.tvar_x).ries(
            LAM, solver="OSQP", eps_abs=1e-9, eps_rel=1e-9, max_iter=400000, polishing=True)["x"]
    if ako == "vynásobené 1,05 (zle normovaná PSF)":
        return 1.05 * x
    raise ValueError(ako)


POKAZENIA = ["orez Tichonova", "Tichonov bez obmedzenia", "posun o 1 px", "transpozícia (prehodené osi)",
             "pridaný šum", "jeden záporný pixel", "riešenie pre iné λ (10×)",
             "riešenie pre zlé pozadie (b̂ = 22)", "vynásobené 1,05 (zle normovaná PSF)"]


@pytest.mark.parametrize("ako", POKAZENIA)
def test_pokazene_riesenie_neprejde_kontrolou(u, ako):
    x = _pokaz(u, ako)
    k = kkt(x, u["H"], u["D"], u["d"], LAM)
    assert k["proj_grad"] > TOL_ZLE or k["primarna"] > TOL_ZLE, k
    if k["primarna"] <= TOL_ZLE:
        # prípustné pokazené riešenie musí mať horší cieľ; neprípustné (napr. Tichonov
        # bez obmedzenia) môže mať cieľ aj nižší - je to minimum bez podmienky x >= 0
        assert hodnota_ciela(x, u["H"], u["D"], u["d"], LAM) > hodnota_ciela(u["opt"], u["H"], u["D"], u["d"], LAM)


def test_pokazeny_dopredny_model_odhali_chi2(u):
    # mutácie dopredného modelu: PSF bez normovania, zlá šírka, zlé pozadie -> χ² na pravde zjavne > 1
    m, p, H = u["m"], u["p"], u["H"]
    ok = statistiky_rezidui(m.y, dopredny_model(p.truth, H, m.bg, m.y.shape))
    sd = ok["sd_chi2_na_pixel"]
    assert abs(ok["chi2_na_pixel"] - 1) < 4 * sd
    # prah: o 2,5 sd nad χ² správneho modelu (χ² mutácie aj správneho modelu sú na tých istých dátach,
    # rozdiel teda nie je zaťažený šumom tak ako porovnanie s 1)
    prah = ok["chi2_na_pixel"] + 2.5 * sd
    psf = gauss_psf(m.sigma)
    mutacie = {
        "PSF bez normovania (súčet 1,2)": konvolucna_matica(m.tvar_x, psf / psf.sum() * 1.2),
        "sigma 3,0": konvolucna_matica(m.tvar_x, gauss_psf(3.0, m.r)),
    }
    for meno, Hm in mutacie.items():
        st = statistiky_rezidui(m.y, dopredny_model(p.truth, Hm, m.bg, m.y.shape))
        assert st["chi2_na_pixel"] > prah, meno
    st = statistiky_rezidui(m.y, dopredny_model(p.truth, H, 22.0, m.y.shape))
    assert st["chi2_na_pixel"] > prah, "pozadie 22"


def test_metriky_odhalia_systematicky_posun_jasu(u):
    p = u["p"]
    v = vyhodnot(1.1 * p.truth, p.truth, p.cells)
    assert v["jas_bias"] == pytest.approx(0.1) and v["jas_mape"] == pytest.approx(0.1)
