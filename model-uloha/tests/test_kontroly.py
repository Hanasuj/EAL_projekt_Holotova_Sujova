"""Kontroly optimality musia optimum potvrdiť a pokazené riešenie odhaliť."""
import numpy as np
import pytest

from m03.kontroly import dualna_medzera, hodnota_ciela, kkt, ries_lsq_linear
from m03.model import diferencna_matica, gauss_psf, konvolucna_matica
from m03.nezaporny import NezapornyModel
from m03.tichonov import TichonovSolver, orez

N, SIGMA, BG, LAM = 14, 1.2, 20.0, 1e-2


@pytest.fixture(scope="module")
def uloha():
    rng = np.random.default_rng(7)
    q = np.arange(N)
    x_true = np.zeros((N, N))
    for c1, c2, a in [(4, 4, 150), (5, 9, 90), (10, 6, 120)]:
        x_true += a * ((q[:, None] - c1) ** 2 + (q[None, :] - c2) ** 2 <= 4)
    psf = gauss_psf(SIGMA)
    H = konvolucna_matica((N, N), psf)
    D = diferencna_matica((N, N))
    m = N + psf.shape[0] - 1
    y = rng.poisson((H @ x_true.ravel()).reshape(m, m) + BG).astype(float)
    d = (y - BG).ravel()
    S = TichonovSolver.zostav(H, D, y, BG, (N, N))
    x_nn = NezapornyModel.zostav(H, D, y, BG, (N, N)).ries(LAM, solver="OSQP", eps_abs=1e-10,
                                                           eps_rel=1e-10, max_iter=100000, polishing=True)["x"]
    return H, D, d, S, x_nn


def test_optimum_prejde_kkt_a_ma_nulovu_medzeru(uloha):
    H, D, d, S, x = uloha
    k = kkt(x, H, D, d, LAM)
    assert k["primarna"] < 1e-9 and k["proj_grad"] < 1e-6 and k["dualna"] < 1e-6
    g = dualna_medzera(x, S.HtH, S.DtD, S.Htd, float(d @ d), LAM)
    assert -1e-9 <= g["medzera_rel"] < 1e-8


def test_orez_nie_je_optimum(uloha):
    H, D, d, S, x = uloha
    xo = orez(S.ries(LAM))
    k = kkt(xo, H, D, d, LAM)
    assert k["proj_grad"] > 1e-3
    assert dualna_medzera(xo, S.HtH, S.DtD, S.Htd, float(d @ d), LAM)["medzera_rel"] > 1e-3
    assert hodnota_ciela(xo, H, D, d, LAM) > hodnota_ciela(x, H, D, d, LAM)


@pytest.mark.parametrize("pokazenie", ["posun", "sum", "zaporny_pixel"])
def test_zamerne_pokazene_riesenie_neprejde(uloha, pokazenie):
    H, D, d, S, x = uloha
    rng = np.random.default_rng(0)
    xb = x.copy()
    if pokazenie == "posun":
        xb = np.roll(xb, 1, axis=1)
    elif pokazenie == "sum":
        xb = np.maximum(xb + rng.normal(0, 1.0, xb.shape), 0)
    else:
        xb[0, 0] = -5.0
    k = kkt(xb, H, D, d, LAM)
    assert k["proj_grad"] > 1e-3 or k["primarna"] > 1e-3


def test_dualna_hranica_je_vzdy_pod_optimom(uloha):
    # slabá dualita: pre ľubovoľný bod (aj zlý) je q(μ) <= f(optimum)
    H, D, d, S, x = uloha
    f_opt = hodnota_ciela(x, H, D, d, LAM)
    for xb in [orez(S.ries(LAM)), np.zeros_like(x), x + 3.0]:
        assert dualna_medzera(xb, S.HtH, S.DtD, S.Htd, float(d @ d), LAM)["dolna_hranica"] <= f_opt + 1e-6


def test_lsq_linear_dava_to_iste_optimum(uloha):
    H, D, d, _, x = uloha
    r = ries_lsq_linear(H, D, d, LAM)
    assert r["x"].min() >= 0
    assert hodnota_ciela(r["x"], H, D, d, LAM) == pytest.approx(hodnota_ciela(x, H, D, d, LAM), rel=1e-8)
