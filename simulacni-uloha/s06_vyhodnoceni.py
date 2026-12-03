"""Vyhodnotenie úlohy S06: referenčné optimum, audit záznamu laboratória,
tabuľky a grafy.

Jediný modul (spolu s ``kontrola`` v reseni.py), ktorý smie použiť pravdu
``pravy_vytezek`` – a len po skončení pokusu.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # beh bez obrazovky
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.stats import qmc

_REFERENCIE = {}


def referencia(sim, instance=0):
    """Najlepší možný recept a jeho skutočný výťažok pre daný enzým.

    Globálne hľadanie (diferenciálna evolúcia, dva nezávislé štarty) na
    bezšumovej funkcii, potom lokálne doladenie. Vracia slovník s receptom,
    hodnotou a kontrolami, že je to naozaj maximum."""
    instance = int(instance)
    if instance in _REFERENCIE:
        return _REFERENCIE[instance]
    M = sim.MEZE

    def zaporny(x):  # vektorizovane: x má tvar (4, S)
        return -sim.pravy_vytezek(np.atleast_2d(x.T), instance)

    def zaporny1(x):
        return -float(sim.pravy_vytezek(np.clip(x, M[:, 0], M[:, 1]), instance))

    behy = []
    for seed in (0, 1):
        vys = differential_evolution(zaporny, M, rng=seed, popsize=20, maxiter=400, tol=1e-12,
                                     atol=0, polish=False, vectorized=True, updating="deferred")
        lok = minimize(zaporny1, vys.x, method="L-BFGS-B", bounds=M)
        x = np.clip(lok.x if lok.fun < vys.fun else vys.x, M[:, 0], M[:, 1])
        behy.append((float(sim.pravy_vytezek(x, instance)), x))
    hodnota, x = max(behy, key=lambda b: b[0])
    # nezávislé kontroly: hustá vzorka ho neprekoná, štarty sa zhodujú
    vzorka = qmc.scale(qmc.Sobol(d=4, rng=123).random_base2(16), M[:, 0], M[:, 1])
    p = sim._parametry(instance)  # len na analytickú kontrolu substrátu, po pokuse
    _REFERENCIE[instance] = dict(
        x=x, hodnota=hodnota,
        max_vzorky=float(np.max(sim.pravy_vytezek(vzorka, instance))),
        rozdiel_startov=float(abs(behy[0][0] - behy[1][0]) / hodnota),
        substrat_analyticky=float(np.sqrt(p["Km"] * p["Ki"])),
    )
    return _REFERENCIE[instance]


def poruseni_mezi(x, sim):
    """Súčet prekročení medzí (0 = recept je prípustný)."""
    x = np.asarray(x, float).ravel()
    if x.shape != (4,) or not np.all(np.isfinite(x)):
        return float("inf")
    M = sim.MEZE
    return float(np.sum(np.maximum(M[:, 0] - x, 0) + np.maximum(x - M[:, 1], 0)))


def audit(zaznam, rezim, rozpocet, sim):
    """Kontrola pravidiel len zo záznamu laboratória. Vracia zoznam porušení
    (prázdny = v poriadku)."""
    chyby = []
    velkost = sim.VELIKOST_DESTICKY
    if len(zaznam) > rozpocet:
        chyby.append(f"použitých {len(zaznam)} jamiek, rozpočet je {rozpocet}")
    na_doske = {}
    for doska, recept, hodnota in zaznam:
        na_doske[doska] = na_doske.get(doska, 0) + 1
        if poruseni_mezi(recept, sim) > 0:
            chyby.append(f"recept mimo medze na doske {doska}: {np.round(recept, 3)}")
        if not np.isfinite(hodnota):
            chyby.append(f"nekonečná hodnota na doske {doska}")
    if rezim == "postupne" and any(n != 1 for n in na_doske.values()):
        chyby.append("v postupnom režime sa meralo viac jamiek naraz")
    if rezim == "davky":
        if any(n > velkost for n in na_doske.values()):
            chyby.append(f"doska s viac než {velkost} jamkami")
        if len(na_doske) > -(-rozpocet // velkost):
            chyby.append(f"použitých {len(na_doske)} dosiek, dovolených {-(-rozpocet // velkost)}")
    return chyby


def kvartily(hodnoty):
    q1, med, q3 = np.percentile(np.asarray(hodnoty, float), [25, 50, 75])
    return float(med), float(q1), float(q3)


def najlepsie_doteraz(zaznam, sim, instance, ref):
    """Najvyšší SKUTOČNÝ výťažok medzi doteraz zmeranými receptami (podiel
    optima) po každej jamke – kde metóda merala, bez vplyvu šťastia."""
    X = np.array([r for _, r, _ in zaznam])
    return np.maximum.accumulate(sim.pravy_vytezek(X, instance)) / ref


# ------------------------------------------------------------------ tabuľky

def uloz_csv(cesta, hlavicka, riadky):
    with open(cesta, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(hlavicka)
        w.writerows(riadky)


def _bunka(v):
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "–"
        return f"{v:.3g}" if abs(v) < 10 else f"{v:.1f}"
    return str(v)


def markdown(hlavicka, riadky):
    """Tabuľka v Markdowne; README sa plní výhradne z týchto výstupov."""
    out = ["| " + " | ".join(hlavicka) + " |", "|" + "---|" * len(hlavicka)]
    out += ["| " + " | ".join(_bunka(v) for v in r) + " |" for r in riadky]
    return "\n".join(out)


# ------------------------------------------------------------------ grafy

FARBY = {"ofat": "#b3522b", "nahodne": "#7a7a7a", "es": "#2b7a4b", "bayes": "#2b5fb3"}
MENA = {"ofat": "OFAT", "nahodne": "náhodné", "es": "ES (μ,8)", "bayes": "bayes. opt."}
REZIMY = {"postupne": "postupne (40 × 1)", "davky": "dávky (5 × 8)"}


def graf_porovnanie(behy, cesta, kluc="podiel", nadpis="Skutočný výťažok odporúčaného receptu"):
    metody = list(dict.fromkeys(b["metoda"] for b in behy))
    fig, osi = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for os_, rezim in zip(osi, REZIMY):
        data = [[100 * b[kluc] for b in behy if b["metoda"] == m and b["rezim"] == rezim]
                for m in metody]
        bp = os_.boxplot(data, patch_artist=True, widths=0.6)
        for box, m in zip(bp["boxes"], metody):
            box.set_facecolor(FARBY[m])
            box.set_alpha(0.7)
        for i, d in enumerate(data, start=1):
            os_.plot(np.full(len(d), i) + np.linspace(-0.15, 0.15, len(d)), d, "k.", ms=3, alpha=0.5)
        os_.set_xticks(range(1, len(metody) + 1), [MENA[m] for m in metody])
        os_.set_title(REZIMY[rezim])
        os_.grid(axis="y", alpha=0.3)
    osi[0].set_ylabel("% najlepšieho možného výťažku")
    fig.suptitle(nadpis)
    fig.tight_layout()
    fig.savefig(cesta, dpi=130)
    plt.close(fig)


def graf_konvergencia(behy, cesta):
    metody = list(dict.fromkeys(b["metoda"] for b in behy))
    fig, osi = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for os_, rezim in zip(osi, REZIMY):
        for m in metody:
            K = np.array([b["krivka"] for b in behy if b["metoda"] == m and b["rezim"] == rezim])
            if not len(K):
                continue
            n = np.arange(1, K.shape[1] + 1)
            os_.plot(n, 100 * np.median(K, axis=0), color=FARBY[m], label=MENA[m])
            os_.fill_between(n, *(100 * np.percentile(K, [25, 75], axis=0)), color=FARBY[m], alpha=0.15)
        os_.set_title(REZIMY[rezim])
        os_.set_xlabel("spotrebované jamky")
        os_.grid(alpha=0.3)
    osi[0].set_ylabel("najlepší zmeraný recept (% optima)")
    fig.suptitle("Najvyšší skutočný výťažok medzi doteraz zmeranými receptami (medián a kvartily)")
    osi[0].legend()
    fig.tight_layout()
    fig.savefig(cesta, dpi=130)
    plt.close(fig)


def graf_odhady(skupiny, cesta):
    """skupiny: [(popis, farba, zoznam pomerov odhad/pravda)]."""
    fig, os_ = plt.subplots(figsize=(10, 4.2))
    bp = os_.boxplot([100 * (np.asarray(s[2]) - 1) for s in skupiny], patch_artist=True, widths=0.6)
    for box, s in zip(bp["boxes"], skupiny):
        box.set_facecolor(s[1])
        box.set_alpha(0.7)
    os_.axhline(0, color="k", lw=0.8)
    os_.set_xticks(range(1, len(skupiny) + 1), [s[0] for s in skupiny], fontsize=8)
    os_.set_ylabel("chyba hláseného čísla (% skutočného výťažku)")
    os_.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(cesta, dpi=130)
    plt.close(fig)


def graf_ofat_mapa(sim, body, cesta, instance=0):
    """Krajina teplota × doba (pH a substrát v optime) a konce OFAT behov.
    body: {popis: (farba, pole receptov)}."""
    ref = referencia(sim, instance)
    M = sim.MEZE
    T, t = np.meshgrid(np.linspace(*M[1], 160), np.linspace(*M[3], 160))
    X = np.column_stack([np.full(T.size, ref["x"][0]), T.ravel(), np.full(T.size, ref["x"][2]), t.ravel()])
    Z = 100 * sim.pravy_vytezek(X, instance).reshape(T.shape) / ref["hodnota"]
    fig, os_ = plt.subplots(figsize=(7, 4.6))
    cs = os_.contourf(T, t, Z, levels=[0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100], cmap="YlGnBu")
    fig.colorbar(cs, label="% optima (pH a substrát v optime)")
    for popis, (farba, R) in body.items():
        R = np.asarray(R)
        os_.scatter(R[:, 1], R[:, 3], s=22, color=farba, edgecolor="k", lw=0.4, label=popis, zorder=3)
    os_.plot(37, 30, "w*", ms=13, mec="k", label="východiskový recept", zorder=4)
    os_.plot(ref["x"][1], ref["x"][3], "r*", ms=13, mec="k", label="optimum", zorder=4)
    os_.set_xlabel("teplota (°C)")
    os_.set_ylabel("doba inkubácie (min)")
    os_.set_xlim(20, 60)
    os_.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(cesta, dpi=130)
    plt.close(fig)


def graf_repliky(riadky, cesta):
    """riadky: [(počet opakovaní, medián výťažku %, q1, q3, medián |chyby| %, q1, q3)]."""
    r = np.array(riadky, float)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.8))
    a.errorbar(r[:, 0], r[:, 1], yerr=[r[:, 1] - r[:, 2], r[:, 3] - r[:, 1]], fmt="o-", color=FARBY["bayes"], capsize=3)
    a.set_ylabel("skutočný výťažok odporúčania (% optima)")
    b.errorbar(r[:, 0], r[:, 4], yerr=[r[:, 4] - r[:, 5], r[:, 6] - r[:, 4]], fmt="o-", color="#b3522b", capsize=3)
    b.set_ylabel("|chyba hláseného čísla| (%)")
    for os_ in (a, b):
        os_.set_xlabel("opakovania kandidáta na poslednej doske")
        os_.set_xticks(r[:, 0])
        os_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cesta, dpi=130)
    plt.close(fig)


def zapis_text(cesta, text):
    Path(cesta).write_text(text, encoding="utf-8")
