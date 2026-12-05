"""Doplnkové experimenty M03 (kroky 10 až 12), ktoré nepotrebujú CVXPY.

 10 Richardsonova–Lucyho iterácia proti Tichonovovi a nezápornému modelu,
 11 kedy nezápornosť pomáha menej (iné pozadie, iná šírka PSF, iná expozícia),
 12 robustnosť pravidiel voľby λ na 20 nových realizáciách šumu.

Nezáporný model tu rieši vlastná aktívna množina (m03/aktivna_mnozina.py), lebo treba
stovky riešení; každé riešenie sa kontroluje cez KKT. Volá sa z reseni.py, samostatne:
    uv run python model-uloha/m03/doplnky.py
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.linalg as la  # noqa: E402

from m03.aktivna_mnozina import kkt_porusenie, ries_nezaporne  # noqa: E402
from m03.data import VYSTUPY_DIR, nacitaj_instanciu  # noqa: E402
from m03.metriky import vyhodnot  # noqa: E402
from m03.model import diferencna_matica, gauss_psf, konvolucna_matica  # noqa: E402
from m03.richardson_lucy import chi2_na_pixel, richardson_lucy  # noqa: E402
from m03.volba_lambda import (  # noqa: E402
    ciel_diskrepancie,
    diskrepancia_z_mriezky,
    gcv,
    l_krivka,
    stopa_nezaporny,
    stopa_tichonov,
)

LAMBDY_NN = np.logspace(-4, 0, 33)        # tá istá mriežka ako LAMBDY_NN v reseni.py
LAMBDY_HRUBE = np.logspace(-4.5, 0, 19)   # štvrť dekády, pre experimenty s mnohými riešeniami
SEED_ROBUSTNOST = 1000                    # krok 12: default_rng(SEED_ROBUSTNOST + k)
SEED_PODMIENKY = 2000                     # krok 11
N_ROBUSTNOST = 20
N_PODMIENKY = 5
RL_MAX_ITER = 3000


@dataclass
class Sustava:
    """Matice úlohy pre danú šírku PSF (všetko potrebné na Tichonov aj nezáporný model)."""

    H: object
    HtH: np.ndarray
    DtD: np.ndarray
    tvar_x: tuple
    tvar_y: tuple

    @classmethod
    def zostav(cls, tvar_x, sigma: float):
        psf = gauss_psf(sigma)
        H = konvolucna_matica(tvar_x, psf)
        D = diferencna_matica(tvar_x)
        tvar_y = (tvar_x[0] + psf.shape[0] - 1, tvar_x[1] + psf.shape[1] - 1)
        return cls(H=H, HtH=(H.T @ H).toarray(), DtD=(D.T @ D).toarray(), tvar_x=tuple(tvar_x), tvar_y=tvar_y)

    def Q(self, lam: float) -> np.ndarray:
        return self.HtH + lam * self.DtD

    def c(self, y: np.ndarray, bg: float) -> np.ndarray:
        return self.H.T @ (y - bg).ravel()

    def tichonov(self, c: np.ndarray, lam: float) -> np.ndarray:
        return la.solve(self.Q(lam), c, assume_a="pos")

    def nezaporny(self, c: np.ndarray, lam: float) -> np.ndarray:
        Q = self.Q(lam)
        r = ries_nezaporne(Q, c)
        k = kkt_porusenie(r["x"], Q, c)
        if not r["konvergoval"] or max(k.values()) > 1e-8:
            raise RuntimeError(f"aktívna množina zlyhala pri lam={lam}: {r['iteracie']} iterácií, KKT {k}")
        return r["x"]

    def fit(self, x: np.ndarray, y: np.ndarray, bg: float) -> float:
        return float(np.sum((self.H @ x - (y - bg).ravel()) ** 2))

    def hladkost(self, x: np.ndarray) -> float:
        return float(x @ self.DtD @ x)

    def simuluj(self, truth: np.ndarray, bg: float, rng) -> np.ndarray:
        return rng.poisson((self.H @ truth.ravel()).reshape(self.tvar_y) + bg).astype(float)


def _tabulka_md(df: pd.DataFrame, formaty: dict) -> list:
    hlav = list(df.columns)
    riadky = ["| " + " | ".join(hlav) + " |", "|" + "---|" * len(hlav)]
    for _, r in df.iterrows():
        bunky = ["–" if isinstance(r[h], float) and np.isnan(r[h]) else formaty.get(h, "{}").format(r[h]) for h in hlav]
        riadky.append("| " + " | ".join(bunky) + " |")
    return riadky


# ---------------------------------------------------------------------------------------
# krok 10: Richardson–Lucy
# ---------------------------------------------------------------------------------------
def krok10_richardson_lucy(vystupy: Path) -> None:
    """Otázka: kam sa medzi Tichonova a nezáporný model zaradí klasická RL iterácia
    a dá sa jej počet iterácií zvoliť bez pravdy (zastavenie pri chi²/pixel = 1)?"""
    merania, pravda = nacitaj_instanciu()
    S = Sustava.zostav(merania.tvar_x, merania.sigma)
    y, bg = merania.y, merania.bg

    zaznam = []
    for k, x, mu in richardson_lucy(S.H, y, bg, RL_MAX_ITER, S.tvar_x):
        if k <= 20 or k % 5 == 0:
            m = vyhodnot(x, pravda.truth, pravda.cells)
            zaznam.append({"iteracia": k, **m, "chi2_na_pixel": chi2_na_pixel(y, mu), "sucet_x": float(x.sum())})
    rl = pd.DataFrame(zaznam)
    rl.to_csv(vystupy / "krok10_rl.csv", index=False)

    # referencie: obe konvexné úlohy pri ich najlepšom λ (vlastný riešič, mriežka LAMBDY_NN)
    c = S.c(y, bg)
    ref = []
    for lam in LAMBDY_NN:
        for meno, x in (("Tichonov", S.tichonov(c, lam)), ("nezáporný", S.nezaporny(c, lam))):
            ref.append({"model": meno, "lam": lam, **vyhodnot(x.reshape(S.tvar_x), pravda.truth, pravda.cells)})
    ref = pd.DataFrame(ref)
    ref.to_csv(vystupy / "krok10_referencia_aktivna_mnozina.csv", index=False)

    i_jas, i_rmse = rl.jas_mape.idxmin(), rl.rmse.idxmin()
    pod = rl[rl.chi2_na_pixel <= 1.0]
    i_chi = pod.index[0] if len(pod) else rl.index[-1]
    riadky_tab = []
    for meno in ("Tichonov", "nezáporný"):
        t = ref[ref.model == meno]
        b = t.loc[t.jas_mape.idxmin()]
        riadky_tab.append({"metóda": f"{meno}, λ najlepšie pre jas", "parameter": f"λ = {b.lam:.1e}",
                           "chyba jasu": b.jas_mape, "bias": b.jas_bias, "RMSE": b.rmse, "RMSE pozadia": b.rmse_pozadie})
    for popis, i in (("RL, najlepšie pre jas (podľa pravdy)", i_jas), ("RL, najlepšie RMSE (podľa pravdy)", i_rmse),
                     ("RL, zastavenie pri χ²/pixel ≤ 1 (bez pravdy)", i_chi), (f"RL, {RL_MAX_ITER} iterácií", rl.index[-1])):
        b = rl.loc[i]
        riadky_tab.append({"metóda": popis, "parameter": f"{int(b.iteracia)} iterácií",
                           "chyba jasu": b.jas_mape, "bias": b.jas_bias, "RMSE": b.rmse, "RMSE pozadia": b.rmse_pozadie})
    tab = pd.DataFrame(riadky_tab)
    fm = {"chyba jasu": "{:.1%}", "bias": "{:+.1%}", "RMSE": "{:.1f}", "RMSE pozadia": "{:.1f}"}
    text = ["# Krok 10: Richardsonova–Lucyho iterácia", "",
            "Otázka: kam sa medzi Tichonova a nezáporný model zaradí klasická RL iterácia a dá sa jej "
            "počet iterácií zvoliť bez pravdy?", ""]
    text += _tabulka_md(tab, fm)
    text += ["", f"RL má minimum chyby jasu pri {int(rl.loc[i_jas].iteracia)} a minimum RMSE pri "
             f"{int(rl.loc[i_rmse].iteracia)} iteráciách; ďalšie iterácie obraz zhoršujú (zosilnenie šumu), "
             "počet iterácií je teda regularizačný parameter.",
             "", "Referenčné hodnoty Tichonova a nezáporného modelu sú z vlastného riešiča (aktívna množina, "
             "KKT skontrolované pri každom λ); majú sa zhodovať s krokmi 4 a 5 (CVXPY)."]
    (vystupy / "krok10_rl.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].semilogx(rl.iteracia, 100 * rl.jas_mape, label="RL")
    ax[1].semilogx(rl.iteracia, rl.rmse, label="RL")
    for meno, farba in (("Tichonov", "C1"), ("nezáporný", "C2")):
        t = ref[ref.model == meno]
        ax[0].axhline(100 * t.jas_mape.min(), color=farba, ls="--", label=f"{meno} (najlepšie λ)")
        ax[1].axhline(t.rmse.min(), color=farba, ls="--", label=f"{meno} (najlepšie λ)")
    ax[2].semilogx(rl.iteracia, rl.chi2_na_pixel)
    ax[2].axhline(1.0, color="k", ls=":")
    for a in ax:
        a.axvline(rl.loc[i_chi].iteracia, color="gray", ls=":")
        a.set_xlabel("iterácia RL")
    ax[0].set_ylabel("chyba jasu jadier [%]"); ax[0].set_ylim(0, 30); ax[0].legend()
    ax[1].set_ylabel("RMSE [fotóny/px]"); ax[1].set_ylim(10, 45); ax[1].legend()
    ax[2].set_ylabel("χ²/pixel"); ax[2].set_ylim(0.95, 1.3)
    ax[2].set_title("zvislá čiara: zastavenie pri χ²/pixel ≤ 1", fontsize=9)
    fig.tight_layout()
    fig.savefig(vystupy / "krok10_rl.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# krok 11: kedy nezápornosť pomáha menej
# ---------------------------------------------------------------------------------------
PODMIENKY = [  # (popis, sigma, pozadie, násobok expozície)
    ("zadanie (σ = 2,5, b = 20)", 2.5, 20.0, 1.0),
    ("b = 0", 2.5, 0.0, 1.0),
    ("b = 100", 2.5, 100.0, 1.0),
    ("b = 500", 2.5, 500.0, 1.0),
    ("σ = 1,5", 1.5, 20.0, 1.0),
    ("σ = 3,5", 3.5, 20.0, 1.0),
    ("expozícia × 0,1", 2.5, 20.0, 0.1),
    ("expozícia × 10", 2.5, 20.0, 10.0),
]


def krok11_podmienky(vystupy: Path) -> None:
    """Otázka: za akých podmienok (pozadie, šírka PSF, počet fotónov) je prínos nezápornosti menší?

    Pre každú podmienku sa z pravdy nasimuluje N_PODMIENKY meraní; oba modely dostanú svoje
    najlepšie λ podľa pravdy (orákulum), aby sa porovnával model, nie voľba parametra."""
    _, pravda = nacitaj_instanciu()
    sustavy = {}
    zaznam = []
    for popis, sigma, bg, expo in PODMIENKY:
        S = sustavy.setdefault(sigma, Sustava.zostav(pravda.truth.shape, sigma))
        for k in range(N_PODMIENKY):
            rng = np.random.default_rng(SEED_PODMIENKY + k)
            y = S.simuluj(expo * pravda.truth, bg, rng)
            c = S.c(y, bg)
            mt, mn = [], []
            for lam in LAMBDY_HRUBE:
                # obraz sa pred vyhodnotením vráti na mierku pravdy (delenie expozíciou)
                mt.append(vyhodnot(S.tichonov(c, lam).reshape(S.tvar_x) / expo, pravda.truth, pravda.cells))
                mn.append(vyhodnot(S.nezaporny(c, lam).reshape(S.tvar_x) / expo, pravda.truth, pravda.cells))
            jt, jn = np.array([m["jas_mape"] for m in mt]), np.array([m["jas_mape"] for m in mn])
            rt, rn = np.array([m["rmse"] for m in mt]), np.array([m["rmse"] for m in mn])
            zaznam.append({"podmienka": popis, "sigma": sigma, "pozadie": bg, "expozicia": expo, "realizacia": k,
                           "jas_tichonov": jt.min(), "jas_nezaporny": jn.min(),
                           "rmse_tichonov": rt.min(), "rmse_nezaporny": rn.min(),
                           "lam_jas_tichonov": LAMBDY_HRUBE[jt.argmin()], "lam_jas_nezaporny": LAMBDY_HRUBE[jn.argmin()]})
        print(f"  {popis}: hotovo", flush=True)
    df = pd.DataFrame(zaznam)
    df.to_csv(vystupy / "krok11_podmienky.csv", index=False)

    g = df.groupby("podmienka", sort=False)
    med = g[["jas_tichonov", "jas_nezaporny", "rmse_tichonov", "rmse_nezaporny", "lam_jas_tichonov", "lam_jas_nezaporny"]].median()
    med["pomer_jas"] = g.apply(lambda t: np.median(t.jas_tichonov / t.jas_nezaporny), include_groups=False)
    med["pomer_rmse"] = g.apply(lambda t: np.median(t.rmse_tichonov / t.rmse_nezaporny), include_groups=False)
    med["lepsi_v"] = g.apply(lambda t: int((t.jas_nezaporny < t.jas_tichonov).sum()), include_groups=False)
    tab = pd.DataFrame({
        "podmienka": med.index,
        "jas Tichonov": med.jas_tichonov.values, "jas nezáporný": med.jas_nezaporny.values,
        "prínos v jase": med.pomer_jas.values, f"nezáporný lepší (z {N_PODMIENKY})": med.lepsi_v.values,
        "RMSE Tichonov": med.rmse_tichonov.values, "RMSE nezáporný": med.rmse_nezaporny.values,
        "prínos v RMSE": med.pomer_rmse.values,
        "λ* Tichonov": med.lam_jas_tichonov.values, "λ* nezáporný": med.lam_jas_nezaporny.values,
    })
    fm = {"jas Tichonov": "{:.1%}", "jas nezáporný": "{:.1%}", "prínos v jase": "{:.2f}×",
          "RMSE Tichonov": "{:.1f}", "RMSE nezáporný": "{:.1f}", "prínos v RMSE": "{:.2f}×",
          "λ* Tichonov": "{:.1e}", "λ* nezáporný": "{:.1e}"}
    text = ["# Krok 11: kedy nezápornosť pomáha menej", "",
            f"Mediány z {N_PODMIENKY} realizácií šumu na podmienku; oba modely pri svojom najlepšom λ pre jas "
            "(pre RMSE pri najlepšom λ pre RMSE). Prínos je medián pomeru chýb Tichonov / nezáporný "
            "(viac ako 1 znamená, že nezáporný model je lepší).", ""]
    text += _tabulka_md(tab, fm)
    (vystupy / "krok11_podmienky.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    poz = np.arange(len(PODMIENKY))
    for a, stl, nazov in ((ax[0], "jas", "prínos v chybe jasu"), (ax[1], "rmse", "prínos v RMSE")):
        pomery = [(t[f"{stl}_tichonov"] / t[f"{stl}_nezaporny"]).values for _, t in g]
        a.boxplot(pomery, positions=poz, widths=0.6)
        a.axhline(1.0, color="k", ls=":")
        a.set_yscale("log")
        a.set_xticks(poz, [p[0] for p in PODMIENKY], rotation=30, ha="right", fontsize=8)
        a.set_ylabel(f"{nazov}: Tichonov / nezáporný")
    fig.tight_layout()
    fig.savefig(vystupy / "krok11_podmienky.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# krok 12: robustnosť pravidiel voľby λ
# ---------------------------------------------------------------------------------------
def _najblizsie(lambdy: np.ndarray, lam: float) -> int:
    return int(np.argmin(np.abs(np.log(lambdy) - np.log(lam))))


def krok12_robustnost(vystupy: Path) -> None:
    """Otázka: ktoré pravidlo voľby λ obstojí na N_ROBUSTNOST nových realizáciách šumu
    (krok 8 ich má kvôli času CVXPY len 6 až 10) a pomôže poistka proti príliš malému λ z GCV?

    Pravidlá vidia len y, b, H, D. Navyše:
      * kombinované pravidlo: geometrický priemer λ z GCV a z diskrepancie (GCV ťahá nadol,
        diskrepancia nahor),
      * RL so zastavením pri chi²/pixel <= 1,
      * pevné λ pre všetky realizácie – zvolené podľa pravdy, teda len horný odhad toho,
        čo by dala jednorazová kalibrácia na simulácii.
    Vybrané λ sa zaokrúhli na najbližší bod mriežky LAMBDY_HRUBE."""
    merania, pravda = nacitaj_instanciu()
    S = Sustava.zostav(merania.tvar_x, merania.sigma)
    bg = merania.bg
    L = LAMBDY_HRUBE
    zaznam, krivky = [], {"Tichonov": [], "nezáporný": []}
    for k in range(N_ROBUSTNOST):
        rng = np.random.default_rng(SEED_ROBUSTNOST + k)
        y = S.simuluj(pravda.truth, bg, rng)
        c = S.c(y, bg)
        m = y.size
        for meno in ("Tichonov", "nezáporný"):
            fit, hlad, stopa, jas, rmse = [], [], [], [], []
            for lam in L:
                if meno == "Tichonov":
                    x = S.tichonov(c, lam)
                    stopa.append(stopa_tichonov(S.HtH, S.DtD, lam))
                else:
                    x = S.nezaporny(c, lam)
                    stopa.append(stopa_nezaporny(x, S.HtH, S.DtD, lam))
                fit.append(S.fit(x, y, bg)); hlad.append(S.hladkost(x))
                mm = vyhodnot(x.reshape(S.tvar_x), pravda.truth, pravda.cells)
                jas.append(mm["jas_mape"]); rmse.append(mm["rmse"])
            fit, hlad, stopa, jas, rmse = map(np.array, (fit, hlad, stopa, jas, rmse))
            krivky[meno].append(jas)
            lam_d = diskrepancia_z_mriezky(L, fit, ciel_diskrepancie(y))
            i_g = int(np.argmin([gcv(f, s, m) for f, s in zip(fit, stopa)]))
            volby = {
                "orákulum (jas)": int(np.argmin(jas)),
                "diskrepancia": _najblizsie(L, lam_d),
                "GCV": i_g,
                "L-krivka": l_krivka(L, fit, hlad)[0],
                "GCV × diskrepancia": _najblizsie(L, float(np.sqrt(L[i_g] * lam_d))),
            }
            for pravidlo, i in volby.items():
                zaznam.append({"model": meno, "pravidlo": pravidlo, "realizacia": k, "lam": L[i], "jas": jas[i],
                               "rmse": rmse[i], "jas_orakulum": jas.min(), "rmse_orakulum": rmse.min()})
        # RL: orákulum cez iterácie a zastavenie podľa chi²
        naj_jas, naj_rmse, posl = np.inf, np.inf, None
        stop = None
        for it, x, mu in richardson_lucy(S.H, y, bg, 1000, S.tvar_x, kazdych=5):
            mm = vyhodnot(x, pravda.truth, pravda.cells)
            naj_jas, naj_rmse = min(naj_jas, mm["jas_mape"]), min(naj_rmse, mm["rmse"])
            if stop is None and chi2_na_pixel(y, mu) <= 1.0:
                stop = (it, mm)
            posl = (it, mm)
        it, mm = stop if stop is not None else posl
        zaznam.append({"model": "RL", "pravidlo": "χ²/pixel ≤ 1", "realizacia": k, "lam": float(it), "jas": mm["jas_mape"],
                       "rmse": mm["rmse"], "jas_orakulum": naj_jas, "rmse_orakulum": naj_rmse})
        print(f"  realizácia {k + 1}/{N_ROBUSTNOST}", flush=True)

    # pevné λ: najlepší medián chyby jasu cez všetky realizácie (používa pravdu)
    for meno in ("Tichonov", "nezáporný"):
        K = np.array(krivky[meno])
        j = int(np.argmin(np.median(K, axis=0)))
        for k in range(N_ROBUSTNOST):
            zaznam.append({"model": meno, "pravidlo": "pevné λ (podľa pravdy)", "realizacia": k, "lam": L[j],
                           "jas": K[k, j], "rmse": np.nan, "jas_orakulum": K[k].min(), "rmse_orakulum": np.nan})
    df = pd.DataFrame(zaznam)
    df.to_csv(vystupy / "krok12_robustnost.csv", index=False)

    df["strata_jas"] = df.jas / df.jas_orakulum - 1
    df["strata_rmse"] = df.rmse / df.rmse_orakulum - 1
    riadky = []
    for (meno, pravidlo), t in df.groupby(["model", "pravidlo"], sort=False):
        riadky.append({"model": meno, "pravidlo": pravidlo,
                       "medián λ": t.lam.median(), "rozptyl log₁₀λ": np.log10(t.lam).std(),
                       "medián chyby jasu": t.jas.median(),
                       "strata jasu, medián": t.strata_jas.median(), "strata jasu, max": t.strata_jas.max(),
                       "strata RMSE, medián": t.strata_rmse.median(), "strata RMSE, max": t.strata_rmse.max()})
    tab = pd.DataFrame(riadky).sort_values(["model", "strata jasu, medián"], kind="stable")
    tab.to_csv(vystupy / "krok12_robustnost_suhrn.csv", index=False)
    fm = {"medián λ": "{:.1e}", "rozptyl log₁₀λ": "{:.2f}", "medián chyby jasu": "{:.1%}",
          "strata jasu, medián": "{:+.0%}", "strata jasu, max": "{:+.0%}",
          "strata RMSE, medián": "{:+.0%}", "strata RMSE, max": "{:+.0%}"}
    text = ["# Krok 12: robustnosť pravidiel voľby λ", "",
            f"{N_ROBUSTNOST} nových realizácií Poissonovho šumu z tej istej pravdy, mriežka {len(L)} hodnôt λ "
            f"od {L[0]:.1e} do {L[-1]:.0e}. Strata je relatívne zhoršenie oproti najlepšiemu λ tej istej realizácie. "
            "Pri RL je v stĺpci λ počet iterácií a strata je oproti najlepšiemu počtu iterácií.", ""]
    text += _tabulka_md(tab, fm)
    text += ["", "Pevné λ je zvolené podľa pravdy (najlepší medián cez realizácie); je to horný odhad toho, "
             "čo dosiahne jedno λ skalibrované vopred pre daný mikroskop, nie pravidlo bez pravdy."]
    (vystupy / "krok12_robustnost.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for a, meno in zip(ax, ("Tichonov", "nezáporný")):
        t = df[df.model == meno]
        pravidla = [p for p in t.pravidlo.unique() if not p.startswith("orákulum")]
        a.boxplot([100 * t[t.pravidlo == p].jas.values for p in pravidla], widths=0.6)
        a.axhline(100 * t[t.pravidlo == "orákulum (jas)"].jas.median(), color="k", ls=":", label="medián orákula")
        a.set_xticks(np.arange(1, len(pravidla) + 1), pravidla, rotation=25, ha="right", fontsize=8)
        a.set_title(meno); a.legend()
    ax[0].set_ylabel("chyba jasu jadier [%]")
    fig.tight_layout()
    fig.savefig(vystupy / "krok12_robustnost.png", dpi=110)
    plt.close(fig)


VYSTUPY_DOPLNKOV = [
    "krok10_rl.md", "krok10_rl.csv", "krok10_referencia_aktivna_mnozina.csv", "krok10_rl.png",
    "krok11_podmienky.md", "krok11_podmienky.csv", "krok11_podmienky.png",
    "krok12_robustnost.md", "krok12_robustnost.csv", "krok12_robustnost_suhrn.csv", "krok12_robustnost.png",
]


def main() -> None:
    import time

    VYSTUPY_DIR.mkdir(parents=True, exist_ok=True)
    for nazov, fn in (("10 Richardson–Lucy", krok10_richardson_lucy), ("11 podmienky", krok11_podmienky),
                      ("12 robustnosť pravidiel", krok12_robustnost)):
        t0 = time.perf_counter()
        print(f"=== {nazov} ===", flush=True)
        fn(VYSTUPY_DIR)
        print(f"--- {nazov}: {time.perf_counter() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
