"""Testy simulačnej úlohy S06. Spustenie z koreňa repozitára: uv run pytest simulacni-uloha

Test načíta uložené riešenie (``vystupy/reseni.json``), znovu ho overí
funkciou ``kontrola`` (bezšumový simulátor) a skontroluje prípustnosť:
uloženým číslam sa neverí. Ďalšie testy odhaľujú zámerne pokazené riešenia
(recept mimo medzí, prekročený rozpočet, porušený režim merania, stratégia,
ktorá by sa pozerala na pravdu).

Priečinok sa volá ``simulacni-uloha`` (s pomlčkou), takže sa nedá importovať
ako balík; ``reseni.py`` sa preto načítava zo súboru funkciou ``nacti_reseni``.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ULOHA = Path(__file__).resolve().parents[1]
RTOL = 1e-6  # kontrola je deterministická
NAST = {"ofat": {}, "nahodne": {}, "es": dict(sigma0=0.25, mu=3), "bayes": dict(kappa=1.0, repliky=4)}


def nacti_reseni():
    spec = importlib.util.spec_from_file_location("simulace_reseni", ULOHA / "reseni.py")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def test_kostra_jde_nacist():
    nacti_reseni()


@pytest.fixture(scope="module")
def uloha():
    if not (ULOHA / "simulator.py").exists():
        pytest.skip("simulator.py ešte nie je v priečinku simulacni-uloha/")
    reseni = nacti_reseni()
    return reseni, reseni.nacti_simulator()


def test_ulozene_reseni_sedi_a_je_pripustne(uloha):
    reseni, sim = uloha
    if not reseni.RESENI.exists():
        pytest.skip(f"chýba {reseni.RESENI.relative_to(ULOHA)}, spustite simulacni-uloha/reseni.py")
    x, info = reseni.nacti(reseni.RESENI, sim)
    znovu = reseni.kontrola(x, sim)
    assert znovu["poruseni"] <= reseni.TOL, "uložené riešenie nie je prípustné"
    assert znovu["hodnota"] == pytest.approx(info["kontrola"]["hodnota"], rel=RTOL, abs=RTOL), \
        "kontrola dáva pre uložené riešenie inú hodnotu, než je zapísaná"
    assert np.isfinite(info["odhad_vytazku"]) and info["odhad_vytazku"] > 0


@pytest.mark.parametrize("zly", [[9.5, 37, 10, 30], [7, 15, 10, 30], [7, 37, 0.1, 30],
                                 [7, 37, 10, 121], [7, 37, 10], [7, 37, float("nan"), 30]])
def test_chybne_reseni(uloha, zly):
    """Recept mimo medzí (alebo nezmyselný) musí kontrola označiť."""
    reseni, sim = uloha
    assert reseni.kontrola(zly, sim)["poruseni"] > reseni.TOL
    assert reseni.kontrola([7, 37, 10, 30], sim)["poruseni"] <= reseni.TOL


def test_prekroceny_rozpocet(uloha):
    """Stratégia, ktorá chce 41. jamku, sa zastaví a audit to vidí."""
    reseni, sim = uloha
    f = reseni.Pocitadlo(reseni.vytvor_ucel(sim, 0, rezim="postupne"), reseni.ROZPOCET, cena=reseni.cena)
    for _ in range(reseni.ROZPOCET):
        f(reseni.VYCHODZI[None, :])
    with pytest.raises(reseni.RozpocetVycerpan):
        f(reseni.VYCHODZI[None, :])
    # aj bez počítadla to zastaví samotné laboratórium
    lab = sim.Laborator(0, 0)
    for _ in range(5):
        lab.zmer(np.tile(reseni.VYCHODZI, (8, 1)))
    with pytest.raises(RuntimeError):
        lab.zmer(reseni.VYCHODZI)
    # audit pokazeného záznamu: 41 jamiek a recept mimo medzí
    zly = lab.zaznam + [(6, np.array([9.5, 37.0, 10.0, 30.0]), 1.0)]
    chyby = reseni.V.audit(zly, "davky", reseni.ROZPOCET, sim)
    assert len(chyby) >= 3  # rozpočet, medze, počet dosiek


def test_poruseny_rezim(uloha):
    """Postupná metóda nesmie merať viac jamiek naraz, dávková nesmie šiestu dosku."""
    reseni, sim = uloha
    with pytest.raises(reseni.PorusenePravidlo):
        reseni.vytvor_ucel(sim, 0, rezim="postupne")(np.tile(reseni.VYCHODZI, (2, 1)))
    ucel = reseni.vytvor_ucel(sim, 0, rezim="davky")
    for _ in range(5):
        ucel(reseni.VYCHODZI[None, :])
    with pytest.raises(reseni.PorusenePravidlo):
        ucel(reseni.VYCHODZI[None, :])
    assert reseni.V.audit([(1, reseni.VYCHODZI, 1.0)] * 2, "postupne", 40, sim)


@pytest.mark.parametrize("metoda", ["ofat", "nahodne", "es", "bayes"])
@pytest.mark.parametrize("rezim", ["postupne", "davky"])
def test_metody_dodrzuju_pravidla(uloha, metoda, rezim):
    """Každá metóda v každom režime: presne 40 jamiek, správne dosky, medze,
    konečný kladný odhad – overené zo záznamu laboratória, nie z tvrdenia metódy."""
    reseni, sim = uloha
    b = reseni.spusti_beh(sim, metoda, rezim, seed=3, **NAST[metoda])
    assert b["chyby"] == []
    assert len(b["zaznam"]) == reseni.ROZPOCET == b["spotrebovano"]
    dosky = {d for d, _, _ in b["zaznam"]}
    assert len(dosky) == (40 if rezim == "postupne" else 5)
    assert b["poruseni"] <= reseni.TOL
    assert np.isfinite(b["odhad"]) and b["odhad"] > 0
    assert 0 < b["podiel"] <= 1 + 1e-9, "odporúčanie nemôže prekonať referenčné optimum"


def test_iny_rozpocet(uloha):
    """Otázka „čo ak je enzýmu len na 24 jamiek“: stratégie nemajú 40/8/5 natvrdo."""
    reseni, sim = uloha
    for metoda in NAST:
        b = reseni.spusti_beh(sim, metoda, "davky", seed=1, rozpocet=24, **NAST[metoda])
        assert b["chyby"] == [] and len(b["zaznam"]) == 24, metoda


def test_rovnaky_seed_rovnaky_zaznam(uloha):
    reseni, sim = uloha
    behy = []
    for _ in range(2):
        reseni._BEHY.clear()
        behy.append(reseni.spusti_beh(sim, "bayes", "davky", seed=5, **NAST["bayes"]))
    a, b = behy
    assert a is not b
    assert np.allclose([v for _, _, v in a["zaznam"]], [v for _, _, v in b["zaznam"]], rtol=0, atol=0)
    assert np.array_equal(a["x"], b["x"]) and a["odhad"] == b["odhad"]


def test_strategie_nevidia_pravdu():
    """Stratégie a model nesmú poznať simulátor ani jeho bezšumovú funkciu."""
    for subor in ("s06_strategie.py", "s06_model.py"):
        text = (ULOHA / subor).read_text(encoding="utf-8")
        for zakazane in ("import simulator", "pravy_vytezek", "_parametry", "s06_vyhodnoceni"):
            assert zakazane not in text, f"{subor} obsahuje {zakazane!r}"


def test_referencia_je_naozaj_najlepsia(uloha):
    """„Najlepšie možné“ neprekoná hustá náhodná vzorka ani okolie optima."""
    reseni, sim = uloha
    ref = reseni.V.referencia(sim, 0)
    rng = np.random.default_rng(0)
    X = sim.MEZE[:, 0] + rng.uniform(size=(100_000, 4)) * (sim.MEZE[:, 1] - sim.MEZE[:, 0])
    assert sim.pravy_vytezek(X, 0).max() <= ref["hodnota"]
    okolie = np.clip(ref["x"] + rng.normal(size=(20_000, 4)) * [0.05, 0.5, 0.5, 2.0],
                     sim.MEZE[:, 0], sim.MEZE[:, 1])
    assert sim.pravy_vytezek(okolie, 0).max() <= ref["hodnota"] * (1 + 1e-9)
    assert ref["x"][2] == pytest.approx(ref["substrat_analyticky"], rel=1e-3)
    assert ref["x"][3] == pytest.approx(sim.MEZE[3, 1])


def test_medze_po_prevode(uloha):
    """Prevod z jednotkovej kocky nesmie vyviesť recept mimo medze."""
    reseni, sim = uloha
    U = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [1 + 1e-16, 1, 1, 1]], float)
    X = reseni.M.z_jednotiek(U, sim.MEZE)
    assert np.all(X >= sim.MEZE[:, 0]) and np.all(X <= sim.MEZE[:, 1])
    sim.Laborator(0, 0).zmer(X)  # laboratórium ich prijme
