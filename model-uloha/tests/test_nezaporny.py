"""Testy nezáporného modelu na malej syntetickej úlohe (beží za pár sekúnd)."""
import numpy as np
import pytest

from m03.model import diferencna_matica, gauss_psf, konvolucna_matica
from m03.nezaporny import NezapornyModel, cesta_cache, ries_s_cache
from m03.tichonov import TichonovSolver, ciel, orez

N, SIGMA, BG, LAM = 14, 1.2, 20.0, 1e-2


@pytest.fixture(scope="module")
def mala_uloha():
    rng = np.random.default_rng(3)
    q = np.arange(N)
    x_true = np.zeros((N, N))
    for c1, c2, a in [(4, 4, 150), (5, 9, 90), (10, 6, 120)]:  # tri „jadrá“ na nulovom pozadí
        x_true += a * ((q[:, None] - c1) ** 2 + (q[None, :] - c2) ** 2 <= 4)
    psf = gauss_psf(SIGMA)
    H = konvolucna_matica((N, N), psf)
    D = diferencna_matica((N, N))
    m = N + psf.shape[0] - 1
    y = rng.poisson((H @ x_true.ravel()).reshape(m, m) + BG).astype(float)
    return H, D, y, x_true


def gradient(x, H, D, y):
    xv = x.ravel()
    return 2 * H.T @ (H @ xv - (y - BG).ravel()) + 2 * LAM * (D.T @ (D @ xv))


def test_riesenie_je_nezaporne_a_splna_kkt(mala_uloha):
    H, D, y, _ = mala_uloha
    r = NezapornyModel.zostav(H, D, y, BG, (N, N)).ries(LAM)
    x = r["x"].ravel()
    g = gradient(r["x"], H, D, y)
    skala = np.abs(2 * H.T @ (y - BG).ravel()).max()
    assert r["status"] == "optimal"
    assert x.min() > -1e-6
    aktivne = x < 1e-4 * x.max()
    assert np.abs(g[~aktivne]).max() < 1e-4 * skala  # stacionarita na voľných pixeloch
    assert g[aktivne].min() > -1e-4 * skala  # gradient nesmeruje „do zápornej“ oblasti


def test_lepsie_ako_orez_horsie_ako_tichonov(mala_uloha):
    H, D, y, _ = mala_uloha
    x_nn = NezapornyModel.zostav(H, D, y, BG, (N, N)).ries(LAM)["x"]
    x_t = TichonovSolver.zostav(H, D, y, BG, (N, N)).ries(LAM)
    f = lambda x: ciel(x, H, D, y, BG, LAM)["ciel"]
    assert x_t.min() < 0  # bez obmedzenia sú záporné fotóny
    assert f(x_t) <= f(x_nn) + 1e-6  # obmedzenie nemôže cieľ zlepšiť
    assert f(x_nn) < f(orez(x_t))  # orez nie je optimum úlohy s x >= 0


def test_solver_a_prepocet_ciela_sedia(mala_uloha):
    H, D, y, _ = mala_uloha
    r = NezapornyModel.zostav(H, D, y, BG, (N, N)).ries(LAM)
    assert r["ciel_solver"] == pytest.approx(ciel(r["x"], H, D, y, BG, LAM)["ciel"], rel=1e-6)


def test_pokazene_riesenie_porusi_kkt(mala_uloha):
    # zámerne pokazené riešenie (posun o 1 px) nesmie prejsť kontrolou stacionarity
    H, D, y, _ = mala_uloha
    x = np.roll(NezapornyModel.zostav(H, D, y, BG, (N, N)).ries(LAM)["x"], 1, axis=0)
    g = gradient(x, H, D, y)
    volne = x.ravel() > 1e-4 * x.max()
    assert np.abs(g[volne]).max() > 1e-2 * np.abs(2 * H.T @ (y - BG).ravel()).max()


def test_cache(mala_uloha, tmp_path):
    H, D, y, _ = mala_uloha
    model = NezapornyModel.zostav(H, D, y, BG, (N, N))
    r1 = ries_s_cache(model, LAM, tmp_path)
    assert not r1["z_cache"] and cesta_cache(tmp_path, LAM).exists()
    r2 = ries_s_cache(model, LAM, tmp_path)
    assert r2["z_cache"] and np.array_equal(r1["x"], r2["x"])
