"""Testy vlastného riešiča nezáporného modelu (aktívna množina) – bez CVXPY."""
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import lsq_linear

from m03.aktivna_mnozina import kkt_porusenie, ries_nezaporne
from m03.model import diferencna_matica, gauss_psf, konvolucna_matica

N, SIGMA, BG, LAM = 14, 1.2, 20.0, 1e-2


@pytest.fixture(scope="module")
def mala_uloha():
    rng = np.random.default_rng(3)
    q = np.arange(N)
    x_true = np.zeros((N, N))
    for c1, c2, a in [(4, 4, 150), (5, 9, 90), (10, 6, 120)]:
        x_true += a * ((q[:, None] - c1) ** 2 + (q[None, :] - c2) ** 2 <= 4)
    H = konvolucna_matica((N, N), gauss_psf(SIGMA))
    D = diferencna_matica((N, N))
    d = rng.poisson(H @ x_true.ravel() + BG).astype(float) - BG
    Q = (H.T @ H + LAM * (D.T @ D)).toarray()
    return H, D, d, Q, H.T @ d


def ciel(x, H, D, d):
    return float(np.sum((H @ x - d) ** 2) + LAM * np.sum((D @ x) ** 2))


def test_riesenie_splna_kkt(mala_uloha):
    _, _, _, Q, c = mala_uloha
    r = ries_nezaporne(Q, c)
    assert r["konvergoval"]
    assert r["x"].min() >= 0
    assert (r["x"] == 0).sum() > 0  # obmedzenie je naozaj aktívne
    assert max(kkt_porusenie(r["x"], Q, c).values()) < 1e-10


def test_zhoda_s_inym_riesicom(mala_uloha):
    H, D, d, Q, c = mala_uloha
    x = ries_nezaporne(Q, c)["x"]
    A = sp.vstack([H, np.sqrt(LAM) * D]).tocsr()
    b = np.concatenate([d, np.zeros(D.shape[0])])
    x2 = lsq_linear(A, b, bounds=(0, np.inf), tol=1e-13, max_iter=5000).x
    assert ciel(x, H, D, d) <= ciel(x2, H, D, d) * (1 + 1e-9)
    assert ciel(x, H, D, d) == pytest.approx(ciel(x2, H, D, d), rel=1e-6)


def test_start_neovplyvni_optimum(mala_uloha):
    _, _, _, Q, c = mala_uloha
    x1 = ries_nezaporne(Q, c)["x"]
    x2 = ries_nezaporne(Q, c, x0=np.ones_like(c))["x"]
    assert np.allclose(x1, x2, atol=1e-8)


def test_bez_aktivneho_obmedzenia_je_to_tichonov():
    # kladne definitná Q a c také, že neobmedzené minimum je kladné
    rng = np.random.default_rng(0)
    A = rng.normal(size=(30, 10))
    Q = A.T @ A + np.eye(10)
    x_kladne = rng.uniform(1, 2, size=10)
    r = ries_nezaporne(Q, Q @ x_kladne)
    assert np.allclose(r["x"], x_kladne)


@pytest.mark.parametrize("pokaz", ["orez", "nasobok", "posun", "zaporny_pixel"])
def test_kkt_odhali_pokazene_riesenie(mala_uloha, pokaz):
    _, _, _, Q, c = mala_uloha
    x = ries_nezaporne(Q, c)["x"]
    if pokaz == "orez":
        zle = np.maximum(np.linalg.solve(Q, c), 0)  # orezaný Tichonov
    elif pokaz == "nasobok":
        zle = 1.05 * x
    elif pokaz == "posun":
        zle = np.roll(x.reshape(N, N), 1, axis=1).ravel()
    else:
        zle = x.copy()
        zle[np.argmax(x)] = -1.0
    assert max(kkt_porusenie(zle, Q, c).values()) > 1e-4
