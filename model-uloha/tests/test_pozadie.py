"""Testy experimentu s pozadím."""
import numpy as np
import pytest

from m03.model import diferencna_matica, gauss_psf, konvolucna_matica
from m03.pozadie import nezaporny_b_neznama, posun_tichonova, tichonov_b_neznama
from m03.tichonov import TichonovSolver

N, B_PRAVE, LAM = 14, 20.0, 1e-2


@pytest.fixture(scope="module")
def uloha():
    rng = np.random.default_rng(11)
    q = np.arange(N)
    x_true = np.zeros((N, N))
    for c1, c2, a in [(4, 4, 150), (5, 9, 90), (10, 6, 120)]:
        x_true += a * ((q[:, None] - c1) ** 2 + (q[None, :] - c2) ** 2 <= 4)
    psf = gauss_psf(1.2)
    H = konvolucna_matica((N, N), psf)
    D = diferencna_matica((N, N))
    m = N + psf.shape[0] - 1
    y = rng.poisson((H @ x_true.ravel()).reshape(m, m) + B_PRAVE).astype(float)
    return H, D, y, x_true


def test_tichonov_je_linearny_v_pozadi(uloha):
    # x(b̂) = x(b) − (b̂ − b)·u presne
    H, D, y, _ = uloha
    S20 = TichonovSolver.zostav(H, D, y, 20.0, (N, N))
    S23 = TichonovSolver.zostav(H, D, y, 23.0, (N, N))
    u = posun_tichonova(S20.HtH, S20.DtD, H, LAM, (N, N))
    assert np.allclose(S23.ries(LAM), S20.ries(LAM) - 3.0 * u, atol=1e-8)


def test_b_ako_neznama_sa_odhadne(uloha):
    H, D, y, _ = uloha
    S = TichonovSolver.zostav(H, D, y, 0.0, (N, N))
    _, b_t = tichonov_b_neznama(S.HtH, S.DtD, H, y, LAM, (N, N))
    r = nezaporny_b_neznama(H, D, y, LAM, (N, N))
    assert r["status"] == "optimal" and r["x"].min() > -1e-6
    assert abs(b_t - B_PRAVE) < 1.5 and abs(r["b"] - B_PRAVE) < 1.5


def test_b_neznama_nie_je_horsia_ako_pevne_b(uloha):
    # s b ako ďalšou premennou je minimum cieľa ≤ minimum pri akomkoľvek pevnom b
    H, D, y, _ = uloha
    S = TichonovSolver.zostav(H, D, y, 0.0, (N, N))
    x_b, b = tichonov_b_neznama(S.HtH, S.DtD, H, y, LAM, (N, N))
    f = lambda x, bb: np.sum((H @ x.ravel() + bb - y.ravel()) ** 2) + LAM * np.sum((D @ x.ravel()) ** 2)
    for bb in [18.0, 20.0, 22.0]:
        x_f = TichonovSolver.zostav(H, D, y, bb, (N, N)).ries(LAM)
        assert f(x_b, b) <= f(x_f, bb) + 1e-6
