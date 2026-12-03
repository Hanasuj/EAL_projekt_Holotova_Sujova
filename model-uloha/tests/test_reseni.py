"""Testy pomocných predpokladov v reseni.py."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("reseni", Path(__file__).resolve().parent.parent / "reseni.py")
reseni = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reseni)


def test_mriezka_nezaporneho_modelu_je_podmnozinou_tichonovovej():
    # porovnanie pri „rovnakom λ“ v kroku 6 predpokladá presne tie isté hodnoty λ
    for lam in reseni.LAMBDY_NN:
        assert np.isclose(reseni.LAMBDY, lam, rtol=1e-12, atol=0).sum() == 1
    assert np.isclose(reseni.LAMBDY_NN.min(), 1e-4) and np.isclose(reseni.LAMBDY_NN.max(), 1.0)


def test_oraklove_metriky_su_typu_menej_je_lepsie():
    # metriky so znamienkom (bias, súčet na pozadí) sa na hľadanie λ* nesmú použiť
    assert "jas_bias" not in reseni.METRIKY_ORAKULUM
    assert "jas_pozadia" not in reseni.METRIKY_ORAKULUM
    assert reseni.HLAVNA_METRIKA in reseni.METRIKY_ORAKULUM
