"""Testy pravidiel voľby λ bez pravdy."""
import inspect

import numpy as np
import pytest

from m03 import volba_lambda as vl
from m03.model import diferencna_matica, gauss_psf, konvolucna_matica
from m03.tichonov import TichonovSolver


def test_pravidla_nedostavaju_pravdu():
    # žiadna verejná funkcia modulu nesmie mať parameter truth / cells / pravda
    for meno, f in inspect.getmembers(vl, inspect.isfunction):
        if f.__module__ == vl.__name__:
            parametre = set(inspect.signature(f).parameters)
            assert not parametre & {"truth", "cells", "pravda"}, meno


def test_ciel_diskrepancie_je_suma_merani():
    y = np.array([[10.0, 20.0], [30.0, 40.0]])
    assert vl.ciel_diskrepancie(y) == 100.0
    assert vl.ciel_diskrepancie(y, tau=1.1) == pytest.approx(110.0)


def test_diskrepancia_z_mriezky_interpoluje():
    lam = np.array([1e-3, 1e-2, 1e-1])
    fit = np.array([100.0, 200.0, 400.0])
    assert vl.diskrepancia_z_mriezky(lam, fit, 200.0) == pytest.approx(1e-2)
    assert 1e-3 < vl.diskrepancia_z_mriezky(lam, fit, 150.0) < 1e-2
    assert vl.diskrepancia_z_mriezky(lam, fit, 50.0) == 1e-3  # mimo rozsahu -> kraj


def test_bisekcia_najde_koren_monotonnej_funkcie():
    lam, hist = vl.diskrepancia_bisekcia(lambda l: 1000 * l, 5.0, 1e-4, 1.0, iteracie=20)
    assert lam == pytest.approx(5e-3, rel=1e-3)
    assert len(hist) == 20


def test_l_krivka_najde_roh():
    # umelá L-krivka: zvislá vetva pre malé λ, vodorovná pre veľké, roh pri λ = 1
    lam = np.logspace(-4, 4, 81)
    fit = 1 + lam
    hladkost = 1 + 1 / lam
    i, _ = vl.l_krivka(lam, fit, hladkost)
    assert 0.3 < lam[i] < 3


def test_stopa_a_diskrepancia_na_malej_ulohe():
    n = 10
    rng = np.random.default_rng(5)
    psf = gauss_psf(1.0)
    H = konvolucna_matica((n, n), psf)
    D = diferencna_matica((n, n))
    q = np.arange(n)
    x_true = 80 * ((q[:, None] - 5) ** 2 + (q[None, :] - 4) ** 2 <= 6)
    y = rng.poisson((H @ x_true.ravel()).reshape(n + 6, n + 6) + 20).astype(float)
    S = TichonovSolver.zostav(H, D, y, 20, (n, n))
    # tr A klesá s λ a leží v (0, n²)
    t1, t2 = vl.stopa_tichonov(S.HtH, S.DtD, 1e-3), vl.stopa_tichonov(S.HtH, S.DtD, 1.0)
    assert 0 < t2 < t1 < n * n
    # presná diskrepancia naozaj trafí cieľ
    d = (y - 20).ravel()
    c = vl.ciel_diskrepancie(y)
    lam = vl.diskrepancia_tichonov(S, H, d, c)
    fit = np.sum((H @ S.ries(lam).ravel() - d) ** 2)
    assert fit == pytest.approx(c, rel=1e-3)
