import numpy as np
import pytest

from m03.data import nacitaj_instanciu
from m03.model import diferencna_matica, gauss_psf, konvolucna_matica
from m03.tichonov import TichonovSolver, ciel, orez, zaporne_fotony


@pytest.fixture(scope="module")
def uloha():
    m, p = nacitaj_instanciu()
    H = konvolucna_matica(m.tvar_x, gauss_psf(m.sigma))
    D = diferencna_matica(m.tvar_x)
    return m, p, H, D, TichonovSolver.zostav(H, D, m.y, m.bg, m.tvar_x)


def test_normalne_rovnice(uloha):
    m, _, H, D, S = uloha
    lam = 3e-3
    x = S.ries(lam).ravel()
    rez = H.T @ (H @ x - (m.y - m.bg).ravel()) + lam * (D.T @ (D @ x))
    assert np.linalg.norm(rez) < 1e-8 * np.linalg.norm(S.Htd)


def test_je_minimum_ciela(uloha):
    # gradient je nulový -> každá malá perturbácia cieľ zvýši
    m, _, H, D, S = uloha
    lam = 3e-3
    x = S.ries(lam)
    f0 = ciel(x, H, D, m.y, m.bg, lam)["ciel"]
    rng = np.random.default_rng(1)
    for _ in range(5):
        dx = rng.normal(size=x.shape)
        assert ciel(x + 0.1 * dx, H, D, m.y, m.bg, lam)["ciel"] > f0


def test_pokazene_riesenie_nie_je_optimum(uloha):
    # orez (ani posunutý obraz) nespĺňa normálne rovnice -> cieľ je vyšší
    m, _, H, D, S = uloha
    lam = 3e-3
    x = S.ries(lam)
    f0 = ciel(x, H, D, m.y, m.bg, lam)["ciel"]
    assert ciel(orez(x), H, D, m.y, m.bg, lam)["ciel"] > f0 * 1.001
    assert ciel(np.roll(x, 1, axis=1), H, D, m.y, m.bg, lam)["ciel"] > f0 * 1.01


def test_bez_sumu_a_male_lambda_vrati_obraz():
    # syntetika: hladký obraz, žiadny šum -> pri malom lambda takmer presná rekonštrukcia
    n = 12
    psf = gauss_psf(1.0)
    H = konvolucna_matica((n, n), psf)
    D = diferencna_matica((n, n))
    q = np.arange(n)
    x_true = 50 * np.exp(-((q[:, None] - 5) ** 2 + (q[None, :] - 6) ** 2) / 8)
    y = (H @ x_true.ravel()).reshape(n + 6, n + 6) + 20
    x = TichonovSolver.zostav(H, D, y, 20, (n, n)).ries(1e-8)
    assert np.abs(x - x_true).max() < 0.05


def test_zaporne_fotony_a_orez():
    x = np.array([[1.0, -2.0], [-0.5, 3.0]])
    z = zaporne_fotony(x, cells=np.array([[1, 0], [1, 1]]))
    assert z["pocet_zapornych_px"] == 2
    assert z["zaporna_hmota"] == pytest.approx(2.5)
    assert z["zaporna_hmota_na_pozadi"] == pytest.approx(2.0)
    assert (orez(x) >= 0).all() and orez(x).sum() == pytest.approx(4.0)


def test_vacsie_lambda_hladsie_a_horsi_fit(uloha):
    m, _, H, D, S = uloha
    c1 = ciel(S.ries(1e-3), H, D, m.y, m.bg, 1e-3)
    c2 = ciel(S.ries(1e-1), H, D, m.y, m.bg, 1e-1)
    assert c2["hladkost"] < c1["hladkost"] and c2["fit"] > c1["fit"]
