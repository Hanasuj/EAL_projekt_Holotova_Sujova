"""Testy Richardsonovej–Lucyho iterácie na malej syntetickej úlohe."""
import numpy as np
import pytest

from m03.model import gauss_psf, konvolucna_matica
from m03.richardson_lucy import chi2_na_pixel, poisson_nll, richardson_lucy

N, SIGMA, BG = 14, 1.2, 20.0


@pytest.fixture(scope="module")
def mala_uloha():
    rng = np.random.default_rng(5)
    q = np.arange(N)
    x_true = 200.0 * ((q[:, None] - 6) ** 2 + (q[None, :] - 7) ** 2 <= 6)
    psf = gauss_psf(SIGMA)
    H = konvolucna_matica((N, N), psf)
    m = N + psf.shape[0] - 1
    y = rng.poisson((H @ x_true.ravel()).reshape(m, m) + BG).astype(float)
    return H, y, x_true


def test_nezapornost_a_rast_vierohodnosti(mala_uloha):
    H, y, _ = mala_uloha
    nll = []
    for k, x, mu in richardson_lucy(H, y, BG, 60, (N, N)):
        assert x.min() >= 0
        nll.append(poisson_nll(y, mu))
    assert len(nll) == 60
    assert np.all(np.diff(nll) <= 1e-9 * abs(nll[0]))  # EM: vierohodnosť nikdy neklesne


def test_iteracia_sa_blizi_k_pravde_a_zachovava_fotony(mala_uloha):
    H, y, x_true = mala_uloha
    stavy = {k: x.copy() for k, x, _ in richardson_lucy(H, y, BG, 50, (N, N))}
    chyba = lambda x: np.sqrt(np.mean((x - x_true) ** 2))  # noqa: E731
    assert chyba(stavy[50]) < 0.5 * chyba(stavy[1])
    assert stavy[50].sum() == pytest.approx((y - BG).sum(), rel=0.05)


def test_zastavenie_podla_chi2(mala_uloha):
    H, y, _ = mala_uloha
    stavy = list(richardson_lucy(H, y, BG, 5000, (N, N), kazdych=10_000, zastav_chi2=1.05))
    k, _, mu = stavy[-1]
    assert k < 5000
    assert chi2_na_pixel(y, mu) <= 1.05


def test_zle_pozadie_zhorsi_zhodu_s_datami(mala_uloha):
    # zámerne pokazený vstup: pozadie o 50 % vyššie -> model už dáta nevysvetlí
    H, y, _ = mala_uloha
    *_, (_, _, mu_ok) = richardson_lucy(H, y, BG, 100, (N, N))
    *_, (_, _, mu_zle) = richardson_lucy(H, y, 1.5 * BG, 100, (N, N))
    assert chi2_na_pixel(y, mu_zle) > 1.5 * chi2_na_pixel(y, mu_ok)
