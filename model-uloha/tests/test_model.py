import numpy as np
import pytest

from m03.data import nacitaj_instanciu
from m03.model import (
    diferencna_matica,
    dopredny_model,
    gauss_psf,
    konvolucia_plna,
    konvolucna_matica,
    polomer_psf,
    statistiky_rezidui,
)


@pytest.fixture(scope="module")
def data():
    m, p = nacitaj_instanciu()
    psf = gauss_psf(m.sigma)
    H = konvolucna_matica(m.tvar_x, psf)
    return m, p, psf, H


def test_psf_normovana_symetricka():
    psf = gauss_psf(2.5)
    assert polomer_psf(2.5) == 8
    assert psf.shape == (17, 17)
    assert psf.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(psf, psf.T) and np.allclose(psf, psf[::-1, ::-1])
    assert np.unravel_index(psf.argmax(), psf.shape) == (8, 8)


def test_H_sedi_s_convolve2d():
    rng = np.random.default_rng(0)
    psf = gauss_psf(1.3)  # r = 4
    x = rng.random((7, 9))  # nesymetrický tvar odhalí prehodené osi
    H = konvolucna_matica(x.shape, psf)
    assert H.shape == (15 * 17, 63)
    assert np.allclose((H @ x.ravel()).reshape(15, 17), konvolucia_plna(x, psf))


def test_H_zachovava_fotony(data):
    _, _, _, H = data
    assert np.allclose(np.asarray(H.sum(axis=0)).ravel(), 1.0)


def test_jeden_pixel_lezi_pod_y_posunutym_o_r(data):
    m, _, psf, H = data
    x = np.zeros(m.tvar_x)
    x[10, 20] = 1.0
    y = (H @ x.ravel()).reshape(m.y.shape)
    assert np.unravel_index(y.argmax(), y.shape) == (10 + m.r, 20 + m.r)


def test_D_nuluje_konstantu_a_meria_skoky():
    D = diferencna_matica((4, 5))
    assert D.shape == (3 * 5 + 4 * 4, 20)
    assert np.allclose(D @ np.full(20, 7.0), 0)
    x = np.zeros((4, 5))
    x[:, 3:] = 1.0  # jeden zvislý skok výšky 1 cez 4 riadky
    assert np.sum((D @ x.ravel()) ** 2) == pytest.approx(4.0)


def test_model_sedi_s_meranim_na_pravde(data):
    m, p, _, H = data
    st = statistiky_rezidui(m.y, dopredny_model(p.truth, H, m.bg, m.y.shape))
    assert abs(st["chi2_na_pixel"] - 1) < 4 * st["sd_chi2_na_pixel"]


def test_chybny_posun_model_odhali(data):
    # zámerne pokazené indexovanie (posun o 1 px) musí dať zjavne horšie rezíduá
    m, p, _, H = data
    st = statistiky_rezidui(m.y, dopredny_model(np.roll(p.truth, 1, axis=0), H, m.bg, m.y.shape))
    assert st["chi2_na_pixel"] > 1 + 10 * st["sd_chi2_na_pixel"]
