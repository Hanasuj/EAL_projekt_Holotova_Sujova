import numpy as np

from m03.data import nacitaj_instanciu


def test_tvary_a_parametre():
    m, p = nacitaj_instanciu()
    assert m.y.shape == (64, 64)
    assert m.bg == 20.0
    assert m.sigma == 2.5
    assert m.r == 8
    assert m.tvar_x == (48, 48)
    assert p.truth.shape == m.tvar_x
    assert p.cells.shape == m.tvar_x


def test_maska_jadier():
    _, p = nacitaj_instanciu()
    assert p.cells.min() == 0
    assert p.cells.max() == 19
    assert (p.truth >= 0).all()


def test_fotony_sedia_az_na_sum():
    # PSF je normovaná a mimo oblasti nič nesvieti -> súčet (y - b) ≈ súčet pravdy.
    # Poissonov šum: smerodajná odchýlka súčtu ≈ sqrt(súčet y).
    m, p = nacitaj_instanciu()
    rozdiel = (m.y - m.bg).sum() - p.truth.sum()
    assert abs(rozdiel) < 5 * np.sqrt(m.y.sum())
