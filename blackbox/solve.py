"""Riešič black-box súťaže (EAL/OMM).

Vyhodnotenie vyučujúceho volá ``solve(f, rng_seed)`` pre každú funkciu
(f2, f20, f2000), niekoľko tajných inštancií a niekoľko seedov algoritmu.

Stratégie (druhá verzia, ``strategie2.py``; podrobne v README.md a docs/experimenty.md):

* ``f2``    – malý prieskum latinskou hyperkockou, Newtonova sonda z troch
              kandidátov a dokončenie Newtonovou metódou; zvyšok rozpočtu je poistka;
* ``f20``   – krátky úvod BFGS, potom BFGS so štartovacou maticou z Hessovej
              matice z konečných diferencií; ďalšie štarty ako poistka;
* ``f2000`` – rozklad na nezávislé časti: slabé premenné uzavretým vzorcom,
              silné premenné po malých blokoch (polynóm 4. stupňa alebo Newton).

Pri rozpočte menšom, než potrebuje prvá fáza, sa použijú stratégie prvej verzie
(``strategie.py``).

Technické pravidlá rieši spoločný ``spolocne.Vyhodnocovac`` (orezanie do
hraníc, neprekročenie rozpočtu). Všetka náhodnosť ide z ``rng_seed``;
o priebehu sa rozhoduje iba podľa počtu vyhodnotení, nikdy podľa času.
Importujú sa len numpy, štandardná knižnica, omm_blackbox a vlastné moduly
z tejto zložky.
"""

import numpy as np

import metody
import strategie
import strategie2
from spolocne import Vyhodnocovac

# Pri vývoji True: chyba v stratégii sa neskryje. Pri odovzdaní False:
# poistka zabráni pádu (pád = neplatný beh = posledné miesto v behu).
LADENIE = False

STRATEGIE = {
    "f2": strategie2.strategia_f2,
    "f20": strategie2.strategia_f20,
    "f2000": strategie2.strategia_f2000,
}


def _vyber_strategiu(f):
    if f.name in STRATEGIE:
        return STRATEGIE[f.name]
    # neznámy názov: rozhodnúť podľa rozmeru
    d = int(f.dim)
    if d <= 5:
        return strategie2.strategia_f2
    return strategie2.strategia_f20 if d <= 200 else strategie2.strategia_f2000


def solve(f, rng_seed: int) -> np.ndarray:
    try:
        rng = np.random.default_rng(rng_seed)
    except (TypeError, ValueError):      # napr. záporné číslo – deterministická náhrada
        rng = np.random.default_rng(abs(int(rng_seed)))
    ev = Vyhodnocovac(f)
    try:
        _vyber_strategiu(f)(ev, rng)
        # ak stratégia skončila skôr, zvyšok rozpočtu použijeme lokálne okolo najlepšieho bodu
        if ev.zostava() > 0 and ev.best_x is not None:
            metody.es_1plus1(ev, rng, x0=ev.best_x, sigma0=0.01 * float(np.mean(ev.sirka)))
        if ev.zostava() > 0:
            metody.nahodne_hladanie(ev, rng)
    except Exception:
        if LADENIE:
            raise
    if f.best_x is None:          # posledná poistka: aspoň jeden vyhodnotený bod
        try:
            ev.hodnot1(ev.stred)
        except Exception:
            if LADENIE:
                raise
    return np.asarray(f.best_x)
