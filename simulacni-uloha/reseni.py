"""Simulační úloha S06 – Enzým na piatich doštičkách (hlavný skript).

Spustenie z koreňa repozitára: uv run python simulacni-uloha/reseni.py

Jedným príkazom prepočíta všetko do ``simulacni-uloha/vystupy/``:
referenčné optimá, ladenie nastavení na enzýmoch 1–3, porovnanie metód
(postupne aj po dávkach), kvalitu hláseného čísla, OFAT vo všetkých
poradiach, ostatné enzýmy a vlastný experiment s opakovaniami.

Kostra šablóny drží oddelene:

(a) ``vytvor_ucel`` – čo vidí stratégia: len ``lab.zmer`` (so strážením
    režimu a rozpočtu). Stratégie sú v ``s06_strategie.py`` a model
    v ``s06_model.py``; ani jeden neimportuje simulátor.
(b) ``kontrola`` – nezávislé overenie bezšumovým simulátorom a medze;
    stratégia ju nevidí.
(c) porovnanie cez seedy (medián a kvartily) a uloženie jedného riešenia
    podľa vopred daného pravidla ``vyber`` – nikdy podľa kontroly.

Konvencia šablóny: cieľ sa minimalizuje, preto účel = −nameraný výťažok.
"""

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ZDE = Path(__file__).resolve().parent
VYSTUPY = ZDE / "vystupy"
RESENI = VYSTUPY / "reseni.json"
sys.path.insert(0, str(ZDE))  # simulator.py a moduly s06_* z rovnakého priečinka

import s06_model as M  # noqa: E402
import s06_strategie as S  # noqa: E402
import s06_vyhodnoceni as V  # noqa: E402

ROZPOCET = 40                         # jamky
SEEDY = list(range(50))               # seedy šumu pre výsledky
SEEDY_LADENIA = list(range(100, 110))  # iné seedy než pre výsledky
SEEDY_INSTANCII = list(range(10))
INSTANCIE_LADENIA = (1, 2, 3)         # enzýmy, na ktorých sa volia nastavenia
INSTANCIE_OVERENIA = (4, 5, 6, 7, 8, 9)  # ladenie ich nikdy nevidelo
VYCHODZI = np.array([7.0, 37.0, 10.0, 30.0])  # východiskový recept zo zadania
METODY_PORADIE = ("ofat", "nahodne", "es", "bayes")
HLAVNA = ("bayes", "davky")           # metóda, ktorej riešenie sa ukladá
TOL = 1e-9

# Mriežky ladenia (zámerne malé, tri enzýmy sa dajú ľahko preučiť).
MRIEZKA_ES = [dict(sigma0=s, mu=m) for s in (0.15, 0.25, 0.35) for m in (2, 3)]
MRIEZKA_BAYES = [dict(kappa=k, repliky=r) for k in (0.5, 1.0, 2.0) for r in (0, 2, 4, 8)]
TOLERANCIA_VYTAZKU = 0.02  # pravidlo výberu počtu opakovaní, pozri ``nalad``


def nacti_simulator():
    """Vráti modul simulator.py."""
    if not (ZDE / "simulator.py").exists():
        raise FileNotFoundError("rozbaľte archív úlohy do simulacni-uloha/ (chýba simulator.py)")
    import simulator

    return simulator


# ---------------------------------------------------------------- (a) čo vidí stratégia

class PorusenePravidlo(RuntimeError):
    """Stratégia porušila režim merania (viac jamiek naraz, priveľa dosiek)."""


def vytvor_ucel(sim, seed, instance=0, rezim="davky", rozpocet=ROZPOCET):
    """Účelová funkcia jedného pokusu: −nameraný výťažok pre recepty (n, 4).

    Každé volanie je jedna doska. V režime ``"postupne"`` smie mať doska
    len jednu jamku (inak by „postupná“ metóda potichu dostala menší šum),
    v režime ``"davky"`` najviac ``rozpocet / 8`` dosiek. Laboratórium je
    v ``ucel.lab`` (záznam pre audit po pokuse)."""
    lab = sim.Laborator(instance=instance, seed_sumu=seed, rozpocet=rozpocet)
    max_dosiek = -(-rozpocet // sim.VELIKOST_DESTICKY)
    stav = dict(dosiek=0)

    def ucel(X):
        X = np.atleast_2d(np.asarray(X, float))
        if rezim == "postupne" and len(X) != 1:
            raise PorusenePravidlo("postupný režim: jedna jamka na meranie")
        if rezim == "davky" and stav["dosiek"] >= max_dosiek:
            raise PorusenePravidlo(f"dávkový režim: najviac {max_dosiek} dosiek")
        stav["dosiek"] += 1
        return -lab.zmer(X)

    ucel.lab = lab
    return ucel


def cena(x, *args, klic=None, **kwargs):
    """Cena volania v jamkách = počet receptov na doske."""
    return len(np.atleast_2d(np.asarray(x, float)))


# ---------------------------------------------------------------- (b) nezávislá kontrola

def kontrola(x, sim, instance=0):
    """Overí hotové odporúčanie mimo rozpočtu: skutočný (bezšumový) výťažok
    a medze. ``hodnota`` = −skutočný výťažok (menšie = lepšie), ``poruseni``
    = súčet prekročení medzí. Deterministická."""
    poruseni = V.poruseni_mezi(x, sim)
    if poruseni > 0:
        return dict(hodnota=float("inf"), poruseni=poruseni, pravda=float("nan"), podiel=float("nan"))
    pravda = float(sim.pravy_vytezek(np.asarray(x, float).ravel(), instance))
    return dict(hodnota=-pravda, poruseni=0.0, pravda=pravda,
                podiel=pravda / V.referencia(sim, instance)["hodnota"])


# ---------------------------------------------------------------- rozpočet

class RozpocetVycerpan(RuntimeError):
    pass


class Pocitadlo:
    """Obal účelovej funkcie zo šablóny: počíta spotrebu rozpočtu, pamätá si
    priebeh, najlepší nameraný bod a riešenie, ktoré metóda zvolila."""

    def __init__(self, fce, rozpocet, cena=lambda x, *a, **k: 1):
        self.fce, self.rozpocet, self.cena = fce, rozpocet, cena
        self.spotreba = {}
        self.prubeh = {}
        self.nejlepsi = {}
        self.zvolene, self.zvolena_hodnota = None, np.nan

    @property
    def spotrebovano(self):
        return sum(self.spotreba.values())

    @property
    def nejlepsi_y(self):
        return self.nejlepsi.get(None, (np.inf, None))[0]

    @property
    def nejlepsi_x(self):
        return self.nejlepsi.get(None, (np.inf, None))[1]

    def zvol(self, x, hodnota=None):
        if hodnota is None:
            hodnota = self.nejlepsi_y if x is self.nejlepsi_x else np.nan
        self.zvolene, self.zvolena_hodnota = x, float(hodnota)

    def __getitem__(self, klic):
        return lambda x, *args, **kwargs: self._volej(klic, x, *args, **kwargs)

    def __call__(self, x, *args, **kwargs):
        return self._volej(None, x, *args, **kwargs)

    def _volej(self, klic, x, *args, **kwargs):
        fce = self.fce if klic is None else self.fce[klic]
        c = self.cena(x, *args, klic=klic, **kwargs)
        zvlast = isinstance(self.rozpocet, dict)
        limit = self.rozpocet[klic] if zvlast else self.rozpocet
        if (self.spotreba.get(klic, 0) if zvlast else self.spotrebovano) + c > limit:
            raise RozpocetVycerpan(f"vyčerpaný rozpočet {limit}" + (f" pre {klic}" if zvlast else ""))
        self.spotreba[klic] = self.spotreba.get(klic, 0) + c
        y = fce(x, *args, **kwargs)
        pary = [(x, y)] if np.ndim(y) == 0 else zip(x, np.ravel(y))
        for xi, yi in pary:
            if float(yi) < self.nejlepsi.get(klic, (np.inf,))[0]:
                self.nejlepsi[klic] = (float(yi), copy.deepcopy(xi))
        self.prubeh.setdefault(klic, []).append(
            (self.spotrebovano, self.nejlepsi.get(klic, (np.inf,))[0]))
        return y


# ---------------------------------------------------------------- metódy

def vytvor_metodu(nazov, rezim, sim, **nastavenie):
    """Metóda so signatúrou šablóny ``(f, rozpocet, seed)``. Náhodnosť
    stratégie má vlastný generátor odvodený zo seedu (nie generátor šumu)."""
    def metoda(f, rozpocet, seed):
        rng = np.random.default_rng([int(seed), 7919])
        pokus = S.Pokus(lambda X: -np.asarray(f(np.atleast_2d(X))), rezim, rozpocet,
                        sim.VELIKOST_DESTICKY)
        vys = S.STRATEGIE[nazov](pokus, rng, sim.MEZE, VYCHODZI, **nastavenie)
        f.zvol(vys["x"], -vys["odhad"])
        return vys["x"]

    return metoda


# jméno -> funkce (f, rozpocet, seed); plní sa v main po ladení, prvá je hlavná
METODY = {}
_BEHY = {}


def spusti_beh(sim, nazov, rezim, seed, instance=0, rozpocet=ROZPOCET, spolocne=False, **nastavenie):
    """Jeden pokus: stratégia + laboratórium, potom (mimo rozpočtu) kontrola,
    audit záznamu a prípadne spoločné pravidlo odporúčania."""
    kluc = (nazov, rezim, seed, instance, rozpocet, spolocne, tuple(sorted(nastavenie.items())))
    if kluc in _BEHY:
        return _BEHY[kluc]
    ucel = vytvor_ucel(sim, seed, instance, rezim, rozpocet)
    f = Pocitadlo(ucel, rozpocet, cena=cena)
    try:
        vytvor_metodu(nazov, rezim, sim, **nastavenie)(f, rozpocet, seed)
    except RozpocetVycerpan:  # beh platí, berie sa posledné f.zvol
        pass
    zaznam = ucel.lab.zaznam
    x = f.zvolene
    ref = V.referencia(sim, instance)["hodnota"]
    k = dict(hodnota=np.inf, poruseni=np.inf, pravda=np.nan, podiel=np.nan) if x is None \
        else kontrola(x, sim, instance)
    odhad = -f.zvolena_hodnota
    hodnoty = np.array([v for _, _, v in zaznam])
    i = int(np.argmax(hodnoty))
    b = dict(metoda=nazov, rezim=rezim, seed=seed, instance=instance, nastavenie=nastavenie,
             spotrebovano=f.spotrebovano, ucel=f.zvolena_hodnota, x=x, odhad=odhad,
             prubeh=f.prubeh, kontrola=k, hodnota=k["hodnota"], poruseni=k["poruseni"],
             pravda=k["pravda"], podiel=k["podiel"], pomer=odhad / k["pravda"],
             # víťazná jamka: jej nameraná hodnota voči jej skutočnému výťažku
             pomer_jamky=float(hodnoty[i] / sim.pravy_vytezek(zaznam[i][1], instance)),
             chyby=V.audit(zaznam, rezim, rozpocet, sim), zaznam=zaznam,
             krivka=V.najlepsie_doteraz(zaznam, sim, instance, ref))
    if spolocne:  # rovnaké pravidlo pre všetky metódy: model nad ich meraniami
        xs, odhad_s = M.spolocne_pravidlo([r for _, r, _ in zaznam], hodnoty,
                                          [d for d, _, _ in zaznam], sim.MEZE)
        ks = kontrola(xs, sim, instance)
        b.update(x_s=xs, odhad_s=odhad_s, podiel_s=ks["podiel"], pomer_s=odhad_s / ks["pravda"])
    _BEHY[kluc] = b
    return b


# ---------------------------------------------------------------- (c) výber a uloženie

def vyber(behy):
    """Vopred dané pravidlo, ktoré riešenie sa uloží: beh hlavnej metódy
    (bayesovská optimalizácia po dávkach, enzým 0) s mediánovým HLÁSENÝM
    odhadom. Na výsledok kontroly sa nepozerá."""
    hlavni = sorted((b for b in behy if (b["metoda"], b["rezim"]) == HLAVNA and b["instance"] == 0),
                    key=lambda b: np.nan_to_num(b["ucel"], nan=np.inf))
    return hlavni[(len(hlavni) - 1) // 2]


def _do_json(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (list, tuple)):
        return [_do_json(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _do_json(v) for k, v in x.items()}
    return x


def uloz(x, cesta, sim, **info):
    zaznam = dict(reseni=_do_json(x), **{k: _do_json(v) for k, v in info.items()})
    Path(cesta).write_text(json.dumps(zaznam, indent=2, ensure_ascii=False), encoding="utf-8")


def nacti(cesta, sim):
    zaznam = json.loads(Path(cesta).read_text(encoding="utf-8"))
    return zaznam.pop("reseni"), zaznam


# ---------------------------------------------------------------- experimenty

def _med(behy, kluc):
    return V.kvartily([b[kluc] for b in behy])


def _abs_log(behy, kluc="pomer"):
    return V.kvartily([abs(np.log(b[kluc])) for b in behy])


def nalad(sim):
    """Ladenie na enzýmoch 1–3 (dávkový režim, vlastné seedy). Pravidlá sú
    dané vopred:

    * ES: nastavenie s najvyšším mediánom podielu optima.
    * Bayes: z nastavení, ktoré strácajú najviac 2 p. b. mediánu výťažku
      oproti najlepšiemu, to s najmenšou mediánovou chybou hláseného čísla.
    """
    def skus(nazov, nast):
        behy = [spusti_beh(sim, nazov, "davky", s, i, **nast)
                for i in INSTANCIE_LADENIA for s in SEEDY_LADENIA]
        return dict(nast=nast, podiel=_med(behy, "podiel")[0], chyba=_abs_log(behy)[0])

    es = [skus("es", n) for n in MRIEZKA_ES]
    bo = [skus("bayes", n) for n in MRIEZKA_BAYES]
    es_naj = max(es, key=lambda r: r["podiel"])
    prah = max(r["podiel"] for r in bo) - TOLERANCIA_VYTAZKU
    bo_naj = min((r for r in bo if r["podiel"] >= prah), key=lambda r: r["chyba"])
    riadky = [("ES", f"sigma0={r['nast']['sigma0']}, mu={r['nast']['mu']}", 100 * r["podiel"],
               100 * r["chyba"], "áno" if r is es_naj else "") for r in es]
    riadky += [("bayes", f"kappa={r['nast']['kappa']}, repliky={r['nast']['repliky']}", 100 * r["podiel"],
                100 * r["chyba"], "áno" if r is bo_naj else "") for r in bo]
    return dict(es=es_naj["nast"], bayes=bo_naj["nast"]), riadky


def bezsumovy_ofat(sim, poradie, instance=0):
    """OFAT, ktorému namiesto laboratória odpovedá pravda. Nie je to výsledok
    stratégie, len rozbor krajiny (čo by postup dal bez šumu)."""
    pokus = S.Pokus(lambda X: sim.pravy_vytezek(X, instance), "davky", ROZPOCET, sim.VELIKOST_DESTICKY)
    x = S.ofat(pokus, None, sim.MEZE, VYCHODZI, poradie=poradie)["x"]
    return x, kontrola(x, sim, instance)["podiel"]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    VYSTUPY.mkdir(exist_ok=True)
    sim = nacti_simulator()
    t0 = time.time()
    md = ["# Tabuľky úlohy S06 (generuje reseni.py – README sa plní odtiaľto)\n"]

    def sekcia(nadpis, hlavicka, riadky, subor):
        V.uloz_csv(VYSTUPY / subor, hlavicka, riadky)
        md.append(f"## {nadpis}\n\n{V.markdown(hlavicka, riadky)}\n")
        print(f"\n== {nadpis} ({time.time() - t0:.0f} s)\n{V.markdown(hlavicka, riadky)}", flush=True)

    # 0) referenčné optimá a kontrola, že sú naozaj najlepšie
    riadky = []
    for i in range(10):
        r = V.referencia(sim, i)
        riadky.append((i, *np.round(r["x"], 2), r["hodnota"], r["max_vzorky"],
                       f"{r['rozdiel_startov']:.1e}", r["substrat_analyticky"],
                       100 * kontrola(VYCHODZI, sim, i)["podiel"]))
        assert r["max_vzorky"] <= r["hodnota"] * (1 + 1e-9), "vzorka prekonala referenciu"
    sekcia("Referenčné optimum pre každý enzým",
           ["enzým", "pH", "teplota", "substrát", "doba", "optimum µM", "max hustej vzorky µM",
            "rozdiel dvoch štartov", "substrát analyticky √(Km·Ki)", "východiskový recept % optima"],
           riadky, "referencia.csv")

    # 1) ladenie na enzýmoch 1–3
    nast, riadky = nalad(sim)
    NAST = {"ofat": {}, "nahodne": {}, "es": nast["es"], "bayes": nast["bayes"]}
    sekcia("Ladenie na enzýmoch 1–3 (dávky, seedy 100–109)",
           ["metóda", "nastavenie", "medián výťažku % optima", "medián |chyby čísla| %", "zvolené"],
           riadky, "ladenie.csv")
    METODY.clear()
    for m in ("bayes", "es", "nahodne", "ofat"):
        for rezim in ("davky", "postupne"):
            METODY[f"{m}/{rezim}"] = vytvor_metodu(m, rezim, sim, **NAST[m])

    # 2) hlavné porovnanie na enzýme 0: štyri metódy × dva režimy × seedy
    behy = [spusti_beh(sim, m, rezim, s, 0, spolocne=True, **NAST[m])
            for m in METODY_PORADIE for rezim in V.REZIMY for s in SEEDY]

    def skupina(m, rezim):
        return [b for b in behy if b["metoda"] == m and b["rezim"] == rezim]

    riadky = []
    for m in METODY_PORADIE:
        for rezim in V.REZIMY:
            g = skupina(m, rezim)
            a, s_ = _med(g, "podiel"), _med(g, "podiel_s")
            riadky.append((V.MENA[m], rezim, len(g), sum(not b["chyby"] and b["poruseni"] <= TOL for b in g),
                           100 * a[0], 100 * a[1], 100 * a[2], 100 * s_[0], 100 * s_[1], 100 * s_[2]))
    sekcia("Porovnanie metód na enzýme 0 (% najlepšieho možného výťažku)",
           ["metóda", "režim", "behov", "bez porušení", "A: medián", "A: Q1", "A: Q3",
            "B: medián", "B: Q1", "B: Q3"], riadky, "souhrn.csv")
    md.append("A = vlastné pravidlo odporúčania metódy, B = spoločné pravidlo (model nad meraniami metódy).\n")

    riadky = []
    for m in METODY_PORADIE:
        p, d = skupina(m, "postupne"), skupina(m, "davky")
        riadky.append((V.MENA[m], 100 * _med(p, "podiel")[0], 100 * _med(d, "podiel")[0],
                       100 * (_med(d, "podiel")[0] - _med(p, "podiel")[0]),
                       100 * (_med(d, "podiel_s")[0] - _med(p, "podiel_s")[0])))
    sekcia("Cena prechodu na dávky (rozdiel mediánov, percentuálne body)",
           ["metóda", "postupne % optima", "dávky % optima", "dávky − postupne (A)", "dávky − postupne (B)"],
           riadky, "cena_davok.csv")

    riadky, skupiny = [], []
    for m in METODY_PORADIE:
        for rezim in V.REZIMY:
            g = skupina(m, rezim)
            for popis, kluc in (("vlastný odhad metódy", "pomer"), ("víťazná jamka", "pomer_jamky"),
                                ("model (spoločné pravidlo)", "pomer_s")):
                med, q1, q3 = _med(g, kluc)
                riadky.append((V.MENA[m], rezim, popis, 100 * (med - 1), 100 * (q1 - 1), 100 * (q3 - 1),
                               100 * _abs_log(g, kluc)[0]))
            if rezim == "davky":
                skupiny.append((f"{V.MENA[m]}\nvlastný", V.FARBY[m], [b["pomer"] for b in g]))
                skupiny.append((f"{V.MENA[m]}\nvíťazná jamka", "#dddddd", [b["pomer_jamky"] for b in g]))
    sekcia("Hlásené číslo voči skutočnému výťažku (enzým 0)",
           ["metóda", "režim", "odhad", "medián chyby %", "Q1 %", "Q3 %", "medián |chyby| %"],
           riadky, "odhady.csv")
    V.graf_porovnanie(behy, VYSTUPY / "porovnanie.png")
    V.graf_porovnanie(behy, VYSTUPY / "porovnanie_spolocne.png", kluc="podiel_s",
                      nadpis="Skutočný výťažok – spoločné pravidlo odporúčania")
    V.graf_konvergencia(behy, VYSTUPY / "konvergencia.png")
    V.graf_odhady(skupiny, VYSTUPY / "odhady.png")

    # 3) OFAT vo všetkých 24 poradiach (dávky)
    nazvy = sim.NAZVY
    riadky, konce = [], {}
    for poradie in S.VSETKY_PORADIA:
        g = [spusti_beh(sim, "ofat", "davky", s, 0, poradie=poradie) for s in SEEDY]
        med, q1, q3 = _med(g, "podiel")
        riadky.append((" → ".join(nazvy[j] for j in poradie),
                       "áno" if poradie.index(1) < poradie.index(3) else "nie",
                       100 * bezsumovy_ofat(sim, poradie)[1], 100 * med, 100 * q1, 100 * q3))
        konce[poradie] = np.array([b["x"] for b in g])
    riadky.sort(key=lambda r: -r[3])
    g = [spusti_beh(sim, "ofat", "davky", s, 0, zvysok="znova") for s in SEEDY]
    med, q1, q3 = _med(g, "podiel")
    riadky.append(("pH → teplota → substrat → doba, potom znova pH (variant)", "áno", float("nan"),
                   100 * med, 100 * q1, 100 * q3))
    sekcia("OFAT vo všetkých poradiach (enzým 0, dávky)",
           ["poradie", "teplota pred dobou", "bez šumu % optima", "medián % optima", "Q1", "Q3"],
           riadky, "ofat_poradie.csv")
    pred = [r[3] for r in riadky[:24] if r[1] == "áno"]
    po = [r[3] for r in riadky[:24] if r[1] == "nie"]
    sekcia("OFAT: zhrnutie podľa poradia teploty a doby",
           ["skupina", "poradí", "medián mediánov % optima", "min", "max"],
           [("teplota pred dobou", len(pred), float(np.median(pred)), min(pred), max(pred)),
            ("doba pred teplotou", len(po), float(np.median(po)), min(po), max(po))],
           "ofat_zhrnutie.csv")
    V.graf_ofat_mapa(sim, {"OFAT: pH → teplota → substrát → doba": ("#b3522b", konce[(0, 1, 2, 3)]),
                           "OFAT: pH → doba → teplota → substrát": ("#f2c14e", konce[(0, 3, 1, 2)])},
                     VYSTUPY / "ofat_mapa.png")

    # 4) ostatné enzýmy (dávky); 1–3 sú ladiace, 4–9 ladenie nevidelo
    riadky = []
    for i in (*INSTANCIE_LADENIA, *INSTANCIE_OVERENIA):
        meds = [100 * _med([spusti_beh(sim, m, "davky", s, i, **NAST[m]) for s in SEEDY_INSTANCII],
                           "podiel")[0] for m in METODY_PORADIE]
        riadky.append((i, "ladiaci" if i in INSTANCIE_LADENIA else "nevidený",
                       100 * bezsumovy_ofat(sim, (0, 1, 2, 3), i)[1], *meds,
                       V.MENA[METODY_PORADIE[int(np.argmax(meds))]]))
    sekcia("Ostatné enzýmy (dávky, medián % optima cez 10 seedov)",
           ["enzým", "úloha", "OFAT bez šumu", *[V.MENA[m] for m in METODY_PORADIE], "najlepšia"],
           riadky, "instancie.csv")

    # 5) vlastný experiment: koľko jamiek poslednej dosky obetovať na opakovania
    riadky, pre_graf = [], []
    for r in (0, 2, 4, 8):
        g = [spusti_beh(sim, "bayes", "davky", s, 0, **{**NAST["bayes"], "repliky": r}) for s in SEEDY]
        p, c = _med(g, "podiel"), _abs_log(g)
        zaujatost = _med(g, "pomer")[0]
        riadky.append((r, 100 * p[0], 100 * p[1], 100 * p[2], 100 * (zaujatost - 1), 100 * c[0], 100 * c[1], 100 * c[2]))
        pre_graf.append((r, 100 * p[0], 100 * p[1], 100 * p[2], 100 * c[0], 100 * c[1], 100 * c[2]))
    sekcia("Vlastný experiment: opakovania kandidáta na poslednej doske (bayes, dávky, enzým 0)",
           ["opakovaní", "výťažok medián % optima", "Q1", "Q3", "medián chyby čísla %",
            "medián |chyby| %", "Q1", "Q3"], riadky, "repliky.csv")
    V.graf_repliky(pre_graf, VYSTUPY / "repliky.png")

    # 6) iný rozpočet (otázka „čo ak“): 24 a 80 jamiek, rovnaké nastavenia
    riadky = []
    for rozpocet in (24, ROZPOCET, 80):
        meds = [100 * _med([spusti_beh(sim, m, "davky", s, 0, rozpocet=rozpocet, **NAST[m])
                            for s in SEEDY[:20]], "podiel")[0] for m in METODY_PORADIE]
        riadky.append((rozpocet, rozpocet // sim.VELIKOST_DESTICKY, *meds))
    sekcia("Iný rozpočet (dávky, enzým 0, medián % optima cez 20 seedov)",
           ["jamiek", "dosiek", *[V.MENA[m] for m in METODY_PORADIE]], riadky, "rozpocet.csv")

    # uloženie jedného riešenia podľa vopred daného pravidla
    b = vyber(behy)
    uloz(b["x"], RESENI, sim, metoda=f"{b['metoda']}/{b['rezim']}", seed=b["seed"], instance=0,
         rozpocet=ROZPOCET, nastavenie=b["nastavenie"], odhad_vytazku=b["odhad"], kontrola=b["kontrola"])
    md.append(f"## Uložené riešenie\n\nMetóda {b['metoda']}/{b['rezim']}, seed {b['seed']}: recept "
              f"pH {b['x'][0]:.2f}, {b['x'][1]:.1f} °C, {b['x'][2]:.1f} mM, {b['x'][3]:.0f} min; "
              f"hlásený výťažok {b['odhad']:.0f} µM, skutočný {b['pravda']:.0f} µM "
              f"({100 * b['podiel']:.0f} % optima).\n")
    V.zapis_text(VYSTUPY / "tabulky.md", "\n".join(md))
    zle = [b for b in _BEHY.values() if b["chyby"] or not b["poruseni"] <= TOL]
    print(f"\nUložené: {b['metoda']}/{b['rezim']}, seed {b['seed']} -> {RESENI}")
    print(f"Behov spolu {len(_BEHY)}, s porušením pravidiel {len(zle)}, čas {time.time() - t0:.0f} s")
    if zle:
        sys.exit("niektoré behy porušili rozpočet, režim alebo medze")


if __name__ == "__main__":
    main()
