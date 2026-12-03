import numpy as np
import pytest

from m03.data import nacitaj_instanciu
from m03.metriky import jasy_jadier, oraklove_lambda, vyhodnot


def test_pravda_ma_nulove_chyby():
    _, p = nacitaj_instanciu()
    v = vyhodnot(p.truth, p.truth, p.cells)
    for k in ["rmse", "rmse_jadra", "rmse_pozadie", "jas_mape", "jas_max", "jas_bias"]:
        assert v[k] == pytest.approx(0.0, abs=1e-12)


def test_jasy_jadier_na_malom_priklade():
    cells = np.array([[0, 1, 1], [2, 2, 0]])
    x = np.array([[5.0, 1.0, 2.0], [3.0, 4.0, 9.0]])
    assert np.allclose(jasy_jadier(x, cells), [3.0, 7.0])


def test_metriky_odhalia_pokazene_riesenie():
    # pridanie konštanty 5 fotónov/px (napr. zle odčítané pozadie) musí metriky zhoršiť
    _, p = nacitaj_instanciu()
    v = vyhodnot(p.truth + 5.0, p.truth, p.cells)
    assert v["rmse"] == pytest.approx(5.0)
    assert v["jas_bias"] > 0.05
    pozadie = p.cells == 0
    assert v["jas_pozadia"] == pytest.approx(p.truth[pozadie].sum() + 5.0 * pozadie.sum())


def test_oraklove_lambda():
    i, lam = oraklove_lambda(np.array([1e-3, 1e-2, 1e-1]), np.array([3.0, 1.0, 2.0]))
    assert i == 1 and lam == 1e-2
