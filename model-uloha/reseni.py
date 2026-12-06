"""M03 – jeden príkaz, ktorý prepočíta všetky výsledky do model-uloha/vystupy/.

Spustenie z koreňa repozitára:
    uv run python model-uloha/reseni.py              # s cache riešení CVXPY (~50 s)
    uv run python model-uloha/reseni.py --prepocitat # všetko znova (~25 min)

Poradie krokov (každý je samostatná funkcia volaná z main()):
 1 prehľad dát, 2 dopredný model a jeho kontrola,
 3 Tichonov a orez (sweep lambda, záporné fotóny),
 4 metriky proti pravde, orákulové lambda,
 5 nezáporný model v CVXPY (sweep lambda s cache vo vystupy/cache/),
 6 porovnanie Tichonov / orez / nezáporný model,
 7 nezávislá kontrola optimality (KKT, prepočet cieľa, duálna medzera, iné solvery),
 8 voľba lambda bez pravdy (diskrepancia, L-krivka, GCV; robustnosť na nových realizáciách šumu),
 9 vlastný experiment (pozadie odhadnuté o ±5 % a ±10 % vedľa; pozadie ako neznáma),
10 Richardsonova–Lucyho iterácia proti obom modelom,
11 kedy nezápornosť pomáha menej (iné pozadie, šírka PSF, expozícia),
12 robustnosť pravidiel voľby lambda na 20 realizáciách šumu.
Kroky 10 až 12 (m03/doplnky.py) nepoužívajú CVXPY, ale vlastnú aktívnu množinu;
spolu trvajú niekoľko minút a dajú sa pustiť aj samostatne.
Na konci vznikne vystupy/suhrn.md: verzie knižníc, časy krokov, kľúčové čísla
a kontrola, že vznikli všetky očakávané výstupy.

Všetko náhodné má pevný seed (SEED_REALIZACIE), výsledky sú reprodukovateľné.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from m03.data import VYSTUPY_DIR, nacitaj_instanciu  # noqa: E402
from m03.doplnky import (  # noqa: E402
    VYSTUPY_DOPLNKOV,
    krok10_richardson_lucy,
    krok11_podmienky,
    krok12_robustnost,
)
from m03.model import (  # noqa: E402
    diferencna_matica,
    dopredny_model,
    gauss_psf,
    konvolucia_plna,
    konvolucna_matica,
    statistiky_rezidui,
)
from m03.kontroly import dualna_medzera, hodnota_ciela, kkt, ries_lsq_linear  # noqa: E402
from m03.metriky import HLAVNA_METRIKA, POPIS, jasy_jadier, oraklove_lambda, vyhodnot  # noqa: E402
from m03.nezaporny import NezapornyModel, ries_s_cache  # noqa: E402
from m03.volba_lambda import (  # noqa: E402
    ciel_diskrepancie,
    diskrepancia_bisekcia,
    diskrepancia_tichonov,
    diskrepancia_z_mriezky,
    gcv,
    l_krivka,
    stopa_nezaporny,
    stopa_tichonov,
)
from m03.pozadie import nezaporny_b_neznama, posun_tichonova, tichonov_b_neznama  # noqa: E402
from m03.tichonov import TichonovSolver, ciel, orez, zaporne_fotony  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

SEED_REALIZACIE = 1000  # nové realizácie šumu v kroku 8: default_rng(SEED_REALIZACIE + k)
LAMBDY = np.logspace(-5, 2, 57)  # spoločná mriežka lambda pre všetky modely
# nezáporný model: jedno riešenie ~20 s, preto len zaujímavý rozsah 1e-4 .. 1e0
# (33 bodov tej istej mriežky; mimo neho je Tichonov buď zašumený, alebo rozmazaný)
LAMBDY_NN = LAMBDY[(LAMBDY > 0.99e-4) & (LAMBDY < 1.01)]


def prehlad_dat(vystupy: Path) -> None:
    merania, pravda = nacitaj_instanciu()
    r = merania.r
    pocet_jadier = int(pravda.cells.max())

    riadky = [
        "# Prehľad dát M03",
        "",
        f"- meranie y: {merania.y.shape}, súčet = {merania.y.sum():.0f} fotónov",
        f"- pozadie b = {merania.bg}, sigma = {merania.sigma}, r = ceil(3 sigma) = {r}",
        f"- rekonštruovaný obraz x: {merania.tvar_x} = {merania.tvar_x[0] * merania.tvar_x[1]} premenných",
        f"- pravda: súčet = {pravda.truth.sum():.0f} fotónov, podiel nulových px = {(pravda.truth == 0).mean():.1%}",
        f"- počet jadier v maske: {pocet_jadier}",
        f"- súčet (y - b) = {(merania.y - merania.bg).sum():.0f} (≈ súčet pravdy, PSF zachováva fotóny)",
    ]
    (vystupy / "prehlad_dat.md").write_text("\n".join(riadky) + "\n", encoding="utf-8")
    print("\n".join(riadky))

    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for a, img, nazov in zip(
        ax,
        [merania.y, pravda.truth, pravda.cells],
        ["meranie y (64×64)", "pravda truth (48×48)", "maska cells"],
    ):
        im = a.imshow(img, cmap="nipy_spectral" if nazov == "maska cells" else "gray")
        a.set_title(nazov)
        fig.colorbar(im, ax=a, shrink=0.8)
    fig.tight_layout()
    fig.savefig(vystupy / "prehlad_dat.png", dpi=120)
    plt.close(fig)


def kontrola_modelu(vystupy: Path) -> None:
    """Krok 2: postaví PSF, H, D a overí dopredný model na pravde.

    Pravda sa tu používa len na kontrolu modelu (vyhodnotenie), nie v modeli.
    """
    merania, pravda = nacitaj_instanciu()
    psf = gauss_psf(merania.sigma)
    H = konvolucna_matica(merania.tvar_x, psf)
    D = diferencna_matica(merania.tvar_x)

    # H sa zhoduje s nezávislou implementáciou konvolúcie
    rozdiel_H = np.abs(
        (H @ pravda.truth.ravel()).reshape(merania.y.shape)
        - konvolucia_plna(pravda.truth, psf)
    ).max()

    # štatistiky rezíduí pri správnom modeli a pri zámerne chybnom posune / sigme
    riadky_tab = []
    mu_ok = None
    for popis, sig, posun in [
        ("správny model (sigma 2,5; posun 0)", merania.sigma, (0, 0)),
        ("posun o 1 px (zlé indexovanie)", merania.sigma, (1, 0)),
        ("sigma 2,0 (zlá PSF)", 2.0, (0, 0)),
        ("sigma 3,0 (zlá PSF)", 3.0, (0, 0)),
    ]:
        psf_i = gauss_psf(sig, merania.r)  # rovnaké r, aby sedeli rozmery
        x_i = np.roll(pravda.truth, posun, axis=(0, 1))
        mu = dopredny_model(x_i, konvolucna_matica(merania.tvar_x, psf_i), merania.bg, merania.y.shape)
        st = statistiky_rezidui(merania.y, mu)
        if mu_ok is None:
            mu_ok, st_ok = mu, st
        riadky_tab.append(
            f"| {popis} | {st['priemer_reziduí']:+.3f} | {st['rozptyl_z']:.3f} | {st['chi2_na_pixel']:.3f} |"
        )

    sv = np.linalg.svd(H.toarray(), compute_uv=False)
    riadky = [
        "# Krok 2: dopredný model",
        "",
        f"- PSF: {psf.shape[0]}×{psf.shape[1]}, súčet = {psf.sum():.12f}, stred = {psf.max():.4f}",
        f"- H: {H.shape[0]}×{H.shape[1]}, nenulových prvkov {H.nnz} ({H.nnz / (H.shape[0] * H.shape[1]):.2%})",
        f"- súčty stĺpcov H: min {H.sum(axis=0).min():.12f}, max {H.sum(axis=0).max():.12f} (zachovanie fotónov)",
        f"- max |H·truth − convolve2d(truth)| = {rozdiel_H:.2e}",
        f"- D: {D.shape[0]}×{D.shape[1]} (vertikálne + horizontálne diferencie), ||D·truth||² = {np.sum((D @ pravda.truth.ravel())**2):.0f}",
        f"- singulárne čísla H: max {sv.max():.4f}, min {sv.min():.2e}, podmienenosť {sv.max() / sv.min():.2e}",
        "",
        "## Rezíduá y − (H·truth + b), normované z = (y − μ)/√μ",
        "",
        f"Pri správnom modeli má byť priemer ≈ 0, rozptyl z ≈ 1 a χ²/pixel ≈ 1 ± {st_ok['sd_chi2_na_pixel']:.3f}.",
        "",
        "| model | priemer rezíduí | rozptyl z | χ²/pixel |",
        "|---|---|---|---|",
        *riadky_tab,
        "",
        f"Očakávaná veľkosť šumu Σμ = {st_ok['suma_mu']:.0f}, nameraná Σr² = {st_ok['suma_r2']:.0f}, odhad z dát Σy = {merania.y.sum():.0f}.",
    ]
    (vystupy / "krok2_model.md").write_text("\n".join(riadky) + "\n", encoding="utf-8")
    print("\n".join(riadky))

    # obrázky: PSF, H·truth+b vs y, normované rezíduá, singulárne čísla
    z = (merania.y - mu_ok) / np.sqrt(mu_ok)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    im = ax[0].imshow(psf, extent=[-merania.r - 0.5, merania.r + 0.5] * 2, cmap="gray_r")
    ax[0].set_title("PSF (σ = 2,5; r = 8)")
    fig.colorbar(im, ax=ax[0], shrink=0.8)
    im = ax[1].imshow(mu_ok, cmap="gray")
    ax[1].set_title("H·truth + b (bez šumu)")
    fig.colorbar(im, ax=ax[1], shrink=0.8)
    im = ax[2].imshow(z, cmap="RdBu_r", vmin=-4, vmax=4)
    ax[2].set_title("normované rezíduá z")
    fig.colorbar(im, ax=ax[2], shrink=0.8)
    ax[3].semilogy(sv, lw=1.5)
    ax[3].set_title("singulárne čísla H")
    ax[3].set_xlabel("index")
    ax[3].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(vystupy / "krok2_model.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    t = np.linspace(-4, 4, 200)
    ax.hist(z.ravel(), bins=50, density=True, alpha=0.6, label="z")
    ax.plot(t, np.exp(-t**2 / 2) / np.sqrt(2 * np.pi), "k", label="N(0, 1)")
    ax.set_title("histogram normovaných rezíduí")
    ax.legend()
    fig.tight_layout()
    fig.savefig(vystupy / "krok2_rezidua_hist.png", dpi=120)
    plt.close(fig)


def krok3_tichonov(vystupy: Path) -> np.ndarray:
    """Krok 3: Tichonov v uzavretom tvare + orez cez mriežku lambda.

    Model vidí len merania. Pravda (truth, cells) slúži len na vyhodnotenie:
    kde ležia záporné fotóny a predbežné RMSE (poriadne metriky v kroku 4).
    """
    merania, pravda = nacitaj_instanciu()
    H = konvolucna_matica(merania.tvar_x, gauss_psf(merania.sigma))
    D = diferencna_matica(merania.tvar_x)
    solver = TichonovSolver.zostav(H, D, merania.y, merania.bg, merania.tvar_x)

    X = np.stack([solver.ries(lam) for lam in LAMBDY])  # (L, 48, 48)
    np.savez_compressed(vystupy / "krok3_tichonov_sweep.npz", lambdy=LAMBDY, x=X)

    zaznamy = []
    for lam, x in zip(LAMBDY, X):
        c, cc = ciel(x, H, D, merania.y, merania.bg, lam), ciel(orez(x), H, D, merania.y, merania.bg, lam)
        z = zaporne_fotony(x, pravda.cells)
        zaznamy.append({
            "lam": lam, **c, "ciel_orez": cc["ciel"], **z,
            "suma_x": float(x.sum()), "suma_orez": float(orez(x).sum()),
            "rmse": float(np.sqrt(np.mean((x - pravda.truth) ** 2))),
            "rmse_orez": float(np.sqrt(np.mean((orez(x) - pravda.truth) ** 2))),
        })
    import pandas as pd

    tab = pd.DataFrame(zaznamy)
    tab.to_csv(vystupy / "krok3_tichonov_sweep.csv", index=False)

    i_opt = int(tab["rmse"].idxmin())  # len predbežne, poriadne v kroku 4
    lam_opt = LAMBDY[i_opt]
    x_opt = X[i_opt]
    i_m, i_v = int(np.argmin(abs(np.log10(LAMBDY) + 4.5))), int(np.argmin(abs(np.log10(LAMBDY) - 0.5)))

    # kde ležia záporné fotóny: vzdialenosť od najbližšieho jadra (masky)
    vzd = distance_transform_edt(pravda.cells == 0)  # 0 v jadre, inak px k jadru
    neg = -np.minimum(x_opt, 0)
    hranice = [0, 0.5, 1.5, 2.5, 3.5, 5.5, 8.5, 100]
    popisky = ["v maske jadra", "1 px", "2 px", "3 px", "4–5 px", "6–8 px", "> 8 px"]
    hm = [neg[(vzd >= a) & (vzd < b)].sum() for a, b in zip(hranice[:-1], hranice[1:])]
    px = [((vzd >= a) & (vzd < b)).sum() for a, b in zip(hranice[:-1], hranice[1:])]
    okraj = np.zeros_like(vzd, bool)
    okraj[:3, :] = okraj[-3:, :] = okraj[:, :3] = okraj[:, -3:] = True

    def riadok(i):
        r = tab.iloc[i]
        podiel = r["zaporna_hmota_na_pozadi"] / r["zaporna_hmota"] if r["zaporna_hmota"] > 0 else float("nan")
        return (f"| {r['lam']:.2e} | {r['fit']:.0f} | {r['hladkost']:.0f} | {int(r['pocet_zapornych_px'])} | "
                f"{r['zaporna_hmota']:.0f} | {podiel:.0%} | {r['min_hodnota']:.1f} | {r['suma_x']:.0f} | "
                f"{r['suma_orez']:.0f} | {r['rmse']:.2f} | {r['rmse_orez']:.2f} |")

    vyber = sorted(set([0, i_m, int(np.argmin(abs(np.log10(LAMBDY) + 3))), i_opt,
                        int(np.argmin(abs(np.log10(LAMBDY) + 1))), i_v, len(LAMBDY) - 1]))
    riadky = [
        "# Krok 3: Tichonovova dekonvolúcia a orez",
        "",
        f"Mriežka: {len(LAMBDY)} hodnôt λ od {LAMBDY[0]:.0e} do {LAMBDY[-1]:.0e} (logaritmicky).",
        f"Súčet pravdy = {pravda.truth.sum():.0f} fotónov, Σ(y − b) = {(merania.y - merania.bg).sum():.0f}.",
        "",
        "| λ | ‖Hx−(y−b)‖² | ‖Dx‖² | # záp. px | záp. hmota | z toho na pozadí | min x | Σx | Σ orez | RMSE Tich. | RMSE orez |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        *[riadok(i) for i in vyber],
        "",
        f"Predbežne najlepšie λ podľa RMSE (len náhľad, metriky v kroku 4): λ ≈ {lam_opt:.2e}.",
        "",
        f"## Kde ležia záporné fotóny pri λ ≈ {lam_opt:.2e}",
        "",
        f"Záporná hmota {neg.sum():.0f} fotónov v {int((x_opt < 0).sum())} pixeloch "
        f"(z {x_opt.size}); kladná hmota {np.maximum(x_opt, 0).sum():.0f}. "
        f"Pás 3 px pri okraji výrezu nesie {neg[okraj].sum() / neg.sum():.0%} zápornej hmoty pri {okraj.mean():.0%} plochy.",
        "",
        "| vzdialenosť od masky jadra | # pixelov | záporná hmota | podiel | na pixel |",
        "|---|---|---|---|---|",
        *[f"| {l} | {n} | {h:.0f} | {h / neg.sum():.0%} | {h / max(n, 1):.2f} |" for l, n, h in zip(popisky, px, hm)],
        "",
        f"Orez pridá k obrazu {neg.sum():.0f} fotónov: Σ orez = {orez(x_opt).sum():.0f} oproti Σ pravda = {pravda.truth.sum():.0f}.",
        f"Pôvodný cieľ pri λ ≈ {lam_opt:.2e}: Tichonov {tab['ciel'][i_opt]:.0f}, orez {tab['ciel_orez'][i_opt]:.0f} "
        f"(+{(tab['ciel_orez'][i_opt] / tab['ciel'][i_opt] - 1):.1%}).",
    ]
    (vystupy / "krok3_tichonov.md").write_text("\n".join(riadky) + "\n", encoding="utf-8")
    print("\n".join(riadky))

    # --- obrázok 1: obrazy pri rôznych lambda
    r = merania.r
    vmax = pravda.truth.max()
    panely = [
        (pravda.truth, "pravda", "gray", 0, vmax),
        (merania.y[r:-r, r:-r] - merania.bg, "y − b (výrez 48×48)", "gray", 0, vmax),
        (X[i_m], f"Tichonov λ={LAMBDY[i_m]:.0e} (malé)", "gray", 0, vmax),
        (x_opt, f"Tichonov λ={lam_opt:.1e} (≈ najlepšie)", "gray", 0, vmax),
        (X[i_v], f"Tichonov λ={LAMBDY[i_v]:.0e} (veľké)", "gray", 0, vmax),
        (orez(x_opt), f"orez λ={lam_opt:.1e}", "gray", 0, vmax),
        (np.minimum(x_opt, 0), "záporné fotóny (λ ≈ najlepšie)", "Blues_r", None, 0),
        (vzd, "vzdialenosť od jadra [px]", "viridis", 0, None),
    ]
    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    for a, (img, nazov, cm, lo, hi) in zip(ax.ravel(), panely):
        im = a.imshow(img, cmap=cm, vmin=lo, vmax=hi)
        a.set_title(nazov, fontsize=10)
        a.axis("off")
        fig.colorbar(im, ax=a, shrink=0.75)
    ax.ravel()[6].contour(pravda.cells > 0, levels=[0.5], colors="k", linewidths=0.6)
    fig.tight_layout()
    fig.savefig(vystupy / "krok3_obrazy.png", dpi=110)
    plt.close(fig)

    # --- obrázok 2: závislosť na lambda
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    ax[0].loglog(tab["lam"], tab["fit"], label="‖Hx − (y−b)‖²")
    ax[0].axhline(merania.y.sum(), color="gray", ls="--", lw=1, label="Σy (očakávaný šum)")
    ax0b = ax[0].twinx()
    ax0b.loglog(tab["lam"], tab["hladkost"], color="C1", label="‖Dx‖²")
    ax[0].set_xlabel("λ")
    ax[0].set_title("zložky cieľa")
    ax[0].legend(loc="upper left", fontsize=8)
    ax0b.legend(loc="lower right", fontsize=8)
    ax[1].semilogx(tab["lam"], tab["zaporna_hmota"], label="záporná hmota celkom")
    ax[1].semilogx(tab["lam"], tab["zaporna_hmota_na_pozadi"], "--", label="z toho na pozadí")
    ax[1].semilogx(tab["lam"], tab["pocet_zapornych_px"], ":", label="# záporných pixelov")
    ax[1].set_xlabel("λ")
    ax[1].set_title("záporné fotóny")
    ax[1].legend(fontsize=8)
    ax[2].semilogx(tab["lam"], tab["rmse"], label="Tichonov")
    ax[2].semilogx(tab["lam"], tab["rmse_orez"], "--", label="orez")
    ax[2].axvline(lam_opt, color="gray", lw=0.8)
    ax[2].set_ylim(0, 60)
    ax[2].set_xlabel("λ")
    ax[2].set_title("RMSE proti pravde (náhľad)")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(vystupy / "krok3_zavislost_na_lambda.png", dpi=110)
    plt.close(fig)

    # --- obrázok 3: rez cez najjasnejší pixel
    i0 = int(np.unravel_index(pravda.truth.argmax(), pravda.truth.shape)[0])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.step(np.arange(48), pravda.truth[i0], where="mid", color="k", label="pravda")
    ax.plot(X[i_m][i0], color="C3", lw=0.8, alpha=0.7, label=f"Tichonov λ={LAMBDY[i_m]:.0e}")
    ax.plot(x_opt[i0], color="C0", lw=1.8, label=f"Tichonov λ={lam_opt:.1e}")
    ax.plot(orez(x_opt)[i0], "--", color="C2", label="orez")
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("stĺpec q")
    ax.set_ylabel("fotóny / px")
    ax.set_title(f"rez riadkom p = {i0}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(vystupy / "krok3_rez.png", dpi=110)
    plt.close(fig)
    return X


METRIKY = list(POPIS)
METRIKY_ORAKULUM = ["rmse", "rmse_jadra", "rmse_pozadie", "jas_mape", "jas_max"]


def krok4_metriky(vystupy: Path, X_tich: np.ndarray) -> dict:
    """Krok 4: metriky proti pravde pre Tichonov a orez, orákulové lambda.

    Vracia slovník s tabuľkami (použijú ho ďalšie kroky na porovnanie).
    """
    import pandas as pd

    _, pravda = nacitaj_instanciu()
    modely = {"Tichonov": X_tich, "orez": np.maximum(X_tich, 0)}
    tab = pd.DataFrame(
        [
            {"model": meno, "lam": lam, **vyhodnot(x, pravda.truth, pravda.cells)}
            for meno, XX in modely.items()
            for lam, x in zip(LAMBDY, XX)
        ]
    )
    tab.to_csv(vystupy / "krok4_metriky_sweep.csv", index=False)

    # orákulové lambda pre metriky typu „menej = lepšie“; jas_pozadia a jas_bias
    # majú znamienko (kladné a záporné chyby sa môžu vyrušiť), preto sú len popisné
    jas_pozadia_pravda = float(pravda.truth[pravda.cells == 0].sum())
    orakula = []
    for meno in modely:
        t = tab[tab.model == meno].reset_index(drop=True)
        for met in METRIKY_ORAKULUM:
            i, lam = oraklove_lambda(LAMBDY, t[met].to_numpy())
            orakula.append({"model": meno, "metrika": met, "lam_opt": lam, "hodnota": t[met][i]})
    orak = pd.DataFrame(orakula)
    orak.to_csv(vystupy / "krok4_oraklove_lambda.csv", index=False)

    # všetky metriky pri orákulovom lambda podľa hlavnej metriky a podľa RMSE
    def pri(meno, met):
        lam = float(orak[(orak.model == meno) & (orak.metrika == met)].lam_opt.iloc[0])
        i = int(np.argmin(abs(LAMBDY - lam)))
        return i, lam, tab[(tab.model == meno)].iloc[i]

    def fmt(met, v):
        if met.startswith("jas_") and met != "jas_pozadia":
            return f"{v:+.1%}" if met == "jas_bias" else f"{v:.1%}"
        return f"{v:.0f}" if met == "jas_pozadia" else f"{v:.2f}"

    riadky_hl = []
    for meno in modely:
        for met_vyber in ["rmse", HLAVNA_METRIKA]:
            i, lam, r = pri(meno, met_vyber)
            riadky_hl.append(f"| {meno} | podľa {met_vyber} | {lam:.2e} | " + " | ".join(fmt(m, r[m]) for m in METRIKY) + " |")

    riadky = [
        "# Krok 4: metriky kvality proti pravde",
        "",
        "Metriky (menej = lepšie; `jas_pozadia` a `jas_bias` majú znamienko, sú len popisné a λ* sa pre ne nehľadá):",
        "",
        *[f"- `{m}`: {POPIS[m] % jas_pozadia_pravda if '%' in POPIS[m] else POPIS[m]}" for m in METRIKY],
        "",
        f"Hlavná metrika: {HLAVNA_METRIKA} (integrovaný jas jadra je úmerný množstvu DNA).",
        "",
        "## Orákulové λ* pre každú metriku",
        "",
        "| metrika | λ* Tichonov | hodnota | λ* orez | hodnota |",
        "|---|---|---|---|---|",
    ]
    for met in METRIKY_ORAKULUM:
        a = orak[(orak.model == "Tichonov") & (orak.metrika == met)].iloc[0]
        b = orak[(orak.model == "orez") & (orak.metrika == met)].iloc[0]
        riadky.append(f"| {met} | {a.lam_opt:.2e} | {fmt(met, a.hodnota)} | {b.lam_opt:.2e} | {fmt(met, b.hodnota)} |")
    riadky += [
        "",
        "## Všetky metriky pri λ* podľa RMSE a podľa hlavnej metriky",
        "",
        "| model | voľba | λ | " + " | ".join(METRIKY) + " |",
        "|---|---|---|" + "---|" * len(METRIKY),
        *riadky_hl,
    ]

    # jasy jednotlivých jadier pri λ* podľa hlavnej metriky
    jt = jasy_jadier(pravda.truth, pravda.cells)
    stlpce = {}
    for meno, XX in modely.items():
        i, lam, _ = pri(meno, HLAVNA_METRIKA)
        stlpce[meno] = (lam, jasy_jadier(XX[i], pravda.cells))
    riadky += [
        "",
        f"## Jasy jadier pri λ* podľa {HLAVNA_METRIKA}",
        "",
        "| jadro | pravda | # px masky | " + " | ".join(f"{m} (λ={l:.1e})" for m, (l, _) in stlpce.items()) + " |",
        "|---|---|---|" + "---|" * len(stlpce),
    ]
    npx = np.bincount(pravda.cells.ravel())[1:]
    for k in range(len(jt)):
        riadky.append(f"| {k + 1} | {jt[k]:.0f} | {npx[k]} | " + " | ".join(
            f"{v[k]:.0f} ({(v[k] - jt[k]) / jt[k]:+.1%})" for _, v in stlpce.values()) + " |")

    (vystupy / "krok4_metriky.md").write_text("\n".join(riadky) + "\n", encoding="utf-8")
    print("\n".join(riadky))

    # --- graf: metriky vs lambda
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    zobraz = ["rmse", "rmse_jadra", "rmse_pozadie", "jas_pozadia", "jas_mape", "jas_bias"]
    for a, met in zip(ax.ravel(), zobraz):
        for meno, st in [("Tichonov", "-"), ("orez", "--")]:
            t = tab[tab.model == meno]
            hod = t[met] * (100 if met.startswith("jas_") and met != "jas_pozadia" else 1)
            a.semilogx(t.lam, hod, st, label=meno)
            if met in METRIKY_ORAKULUM:
                lam_o = float(orak[(orak.model == meno) & (orak.metrika == met)].lam_opt.iloc[0])
                a.axvline(lam_o, ls=st, color="C0" if meno == "Tichonov" else "C1", lw=0.8)
        if met == "jas_pozadia":
            a.axhline(jas_pozadia_pravda, color="k", lw=0.8, label="pravda")
        if met == "jas_bias":
            a.axhline(0, color="k", lw=0.8)
        a.set_title(POPIS[met].replace(" (pravda: %.0f)", "") + (" [%]" if met.startswith("jas_") and met != "jas_pozadia" else ""), fontsize=10)
        a.set_xlabel("λ")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    ax[0, 0].set_ylim(0, 60)
    ax[0, 1].set_ylim(0, 100)
    ax[0, 2].set_ylim(0, 60)
    ax[1, 1].set_ylim(0, 60)
    ax[1, 2].set_ylim(-60, 60)
    ax[1, 0].set_ylim(-20000, 30000)
    fig.tight_layout()
    fig.savefig(vystupy / "krok4_metriky_vs_lambda.png", dpi=110)
    plt.close(fig)

    # --- graf: jasy jadier
    fig, ax = plt.subplots(figsize=(11, 4))
    k = np.arange(1, len(jt) + 1)
    w = 0.27
    ax.bar(k - w, jt, w, color="k", label="pravda")
    for j, (meno, (lam, v)) in enumerate(stlpce.items()):
        ax.bar(k + j * w, v, w, label=f"{meno} (λ={lam:.1e})")
    ax.set_xticks(k)
    ax.set_xlabel("číslo jadra")
    ax.set_ylabel("integrovaný jas [fotóny]")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(vystupy / "krok4_jasy_jadier.png", dpi=110)
    plt.close(fig)

    return {"tab": tab, "orakula": orak}


def krok5_nezaporny(vystupy: Path, metriky_tich: dict, prepocitat: bool = False) -> dict:
    """Krok 5: nezáporný model (x >= 0) cez mriežku LAMBDY_NN, s cache.

    Riešime od najväčšieho lambda k najmenšiemu; každé riešenie sa uloží do
    vystupy/cache/ a pri ďalšom behu sa len načíta.
    """
    import pandas as pd

    merania, pravda = nacitaj_instanciu()
    H = konvolucna_matica(merania.tvar_x, gauss_psf(merania.sigma))
    D = diferencna_matica(merania.tvar_x)
    model = NezapornyModel.zostav(H, D, merania.y, merania.bg, merania.tvar_x)
    cache = vystupy / "cache"

    vysledky = {}
    for j, lam in enumerate(sorted(LAMBDY_NN, reverse=True)):
        r = ries_s_cache(model, lam, cache, prepocitat=prepocitat)
        vysledky[lam] = r
        zdroj = "z cache" if r["z_cache"] else f"{r['cas_s']:.1f} s"
        print(f"  [{j + 1:2d}/{len(LAMBDY_NN)}] λ={lam:.2e}  {r['status']}  {zdroj}", flush=True)
    X = np.stack([vysledky[lam]["x"] for lam in LAMBDY_NN])
    np.savez_compressed(vystupy / "krok5_nezaporny_sweep.npz", lambdy=LAMBDY_NN, x=X)

    zaznamy = []
    for lam, x in zip(LAMBDY_NN, X):
        r = vysledky[lam]
        c = ciel(x, H, D, merania.y, merania.bg, lam)
        zaznamy.append({
            "lam": lam, "status": r["status"], "cas_s": r["cas_s"], "iteracie": r["iteracie"],
            "ciel_solver": r["ciel_solver"], **c,
            "min_x": float(x.min()), "podiel_nul": float((x < 1e-6 * x.max()).mean()),
            "suma_x": float(x.sum()),
            **vyhodnot(x, pravda.truth, pravda.cells),
        })
    tab = pd.DataFrame(zaznamy)
    tab.to_csv(vystupy / "krok5_nezaporny_sweep.csv", index=False)

    orak = []
    for met in METRIKY_ORAKULUM:
        i = int(tab[met].idxmin())
        orak.append({"model": "nezáporný", "metrika": met, "lam_opt": LAMBDY_NN[i], "hodnota": tab[met][i]})
    orak = pd.DataFrame(orak)
    orak.to_csv(vystupy / "krok5_oraklove_lambda.csv", index=False)

    ot = metriky_tich["orakula"]

    def fmt(met, v):
        return f"{v:.1%}" if met.startswith("jas_") else f"{v:.2f}"

    i_rm, i_jas = int(tab["rmse"].idxmin()), int(tab[HLAVNA_METRIKA].idxmin())
    vyber = sorted(set([0, int(np.argmin(abs(np.log10(LAMBDY_NN) + 3))), i_rm, i_jas,
                        int(np.argmin(abs(np.log10(LAMBDY_NN) + 1))), len(LAMBDY_NN) - 1]))
    riadky = [
        "# Krok 5: nezáporný model (CVXPY, Clarabel)",
        "",
        f"{len(LAMBDY_NN)} hodnôt λ od {LAMBDY_NN[0]:.0e} do {LAMBDY_NN[-1]:.0e}; "
        f"čas riešenia: medián {tab.cas_s.median():.1f} s, spolu {tab.cas_s.sum() / 60:.1f} min "
        f"(časy z behu, ktorý riešenie vypočítal, nie z cache).",
        f"Všetky statusy: {', '.join(sorted(set(tab.status)))}; najmenšia hodnota x: {tab.min_x.min():.1e}.",
        "",
        "| λ | čas [s] | iterácie | cieľ (solver) | cieľ (prepočet) | ‖Hx−(y−b)‖² | podiel nulových px | Σx | RMSE | jas MAPE |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *[f"| {tab.lam[i]:.2e} | {tab.cas_s[i]:.1f} | {tab.iteracie[i]} | {tab.ciel_solver[i]:.1f} | {tab.ciel[i]:.1f} | "
          f"{tab.fit[i]:.0f} | {tab.podiel_nul[i]:.0%} | {tab.suma_x[i]:.0f} | {tab.rmse[i]:.2f} | {tab[HLAVNA_METRIKA][i]:.1%} |"
          for i in vyber],
        "",
        "## Orákulové λ* (predbežné porovnanie s Tichonovom; podrobne v kroku 6)",
        "",
        "| metrika | λ* Tichonov | hodnota | λ* nezáporný | hodnota |",
        "|---|---|---|---|---|",
    ]
    for met in METRIKY_ORAKULUM:
        a = ot[(ot.model == "Tichonov") & (ot.metrika == met)].iloc[0]
        b = orak[orak.metrika == met].iloc[0]
        riadky.append(f"| {met} | {a.lam_opt:.2e} | {fmt(met, a.hodnota)} | {b.lam_opt:.2e} | {fmt(met, b.hodnota)} |")
    (vystupy / "krok5_nezaporny.md").write_text("\n".join(riadky) + "\n", encoding="utf-8")
    print("\n".join(riadky))

    # --- obrázok: rekonštrukcie
    vmax = pravda.truth.max()
    panely = [(pravda.truth, "pravda")] + [
        (X[i], f"nezáporný λ={LAMBDY_NN[i]:.1e}" + (" (λ* RMSE)" if i == i_rm else " (λ* jas)" if i == i_jas else ""))
        for i in sorted(set([int(np.argmin(abs(np.log10(LAMBDY_NN) + 4))), i_rm, i_jas, len(LAMBDY_NN) - 1]))
    ]
    fig, ax = plt.subplots(1, len(panely), figsize=(4 * len(panely), 4))
    for a, (img, nazov) in zip(ax, panely):
        im = a.imshow(img, cmap="gray", vmin=0, vmax=vmax)
        a.set_title(nazov, fontsize=10)
        a.axis("off")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(vystupy / "krok5_obrazy.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # --- obrázok: metriky vs lambda (s Tichonovom pre orientáciu) a podiel nulových px
    tt = metriky_tich["tab"]
    fig, ax = plt.subplots(1, 4, figsize=(19, 4))
    for a, met in zip(ax[:3], ["rmse", "rmse_pozadie", HLAVNA_METRIKA]):
        k = 100 if met.startswith("jas_") else 1
        for meno, st in [("Tichonov", "-"), ("orez", "--")]:
            t = tt[tt.model == meno]
            a.semilogx(t.lam, t[met] * k, st, lw=1, label=meno)
        a.semilogx(tab.lam, tab[met] * k, "o-", ms=3, color="C2", label="nezáporný")
        a.set_title(POPIS[met] + (" [%]" if k == 100 else ""), fontsize=10)
        a.set_xlim(5e-5, 2)
        a.set_ylim(0, 40 if k == 100 else 50)
        a.set_xlabel("λ")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    ax[3].semilogx(tab.lam, tab.podiel_nul * 100, "o-", ms=3, color="C2")
    ax[3].set_title("podiel pixelov na hranici x = 0 [%]", fontsize=10)
    ax[3].set_xlabel("λ")
    ax[3].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(vystupy / "krok5_metriky_vs_lambda.png", dpi=110)
    plt.close(fig)

    return {"X": X, "tab": tab, "orakula": orak}


def krok6_porovnanie(vystupy: Path, X_tich: np.ndarray, metriky_tich: dict, nn: dict) -> None:
    """Krok 6: čo požiadavka x >= 0 stála v pôvodnom cieli a čo priniesla.

    (a) pri rovnakom lambda: cieľ, fit, hladkosť pre Tichonov / orez / nezáporný,
    (b) pri najlepšom lambda každého modelu: obraz, pozadie, jas jadier,
    (c) posun najlepšieho lambda.
    """
    import pandas as pd

    merania, pravda = nacitaj_instanciu()
    H = konvolucna_matica(merania.tvar_x, gauss_psf(merania.sigma))
    D = diferencna_matica(merania.tvar_x)
    idx = [int(np.argmin(abs(LAMBDY - l))) for l in LAMBDY_NN]  # LAMBDY_NN ⊂ LAMBDY
    X_t = X_tich[idx]
    X_o = np.maximum(X_t, 0)
    X_n = nn["X"]

    # (a) cena v pôvodnom cieli pri rovnakom lambda
    zaz = []
    for lam, xt, xo, xn in zip(LAMBDY_NN, X_t, X_o, X_n):
        ct, co, cn = (ciel(x, H, D, merania.y, merania.bg, lam) for x in (xt, xo, xn))
        zaz.append({"lam": lam, "ciel_tich": ct["ciel"], "ciel_orez": co["ciel"], "ciel_nn": cn["ciel"],
                    "fit_tich": ct["fit"], "fit_orez": co["fit"], "fit_nn": cn["fit"],
                    "hlad_tich": ct["hladkost"], "hlad_orez": co["hladkost"], "hlad_nn": cn["hladkost"]})
    cena = pd.DataFrame(zaz)
    cena["cena_nn_%"] = 100 * (cena.ciel_nn / cena.ciel_tich - 1)
    cena["cena_orez_%"] = 100 * (cena.ciel_orez / cena.ciel_tich - 1)
    cena.to_csv(vystupy / "krok6_cena_v_cieli.csv", index=False)

    # (b) najlepšie lambda každého modelu podľa hlavnej metriky a podľa RMSE
    tt, tn = metriky_tich["tab"], nn["tab"]

    def najlepsie(meno, met):
        if meno == "nezáporný":
            i = int(tn[met].idxmin())
            return LAMBDY_NN[i], X_n[i]
        t = tt[tt.model == meno].reset_index(drop=True)
        i = int(t[met].idxmin())
        return LAMBDY[i], (X_tich[i] if meno == "Tichonov" else np.maximum(X_tich[i], 0))

    modely = ["Tichonov", "orez", "nezáporný"]
    vyber = {(m, met): najlepsie(m, met) for m in modely for met in ["rmse", HLAVNA_METRIKA]}

    def fmt(met, v):
        if met == "jas_pozadia":
            return f"{v:.0f}"
        if met.startswith("jas_"):
            return f"{v:+.1%}" if met == "jas_bias" else f"{v:.1%}"
        return f"{v:.2f}"

    riadky_b = []
    for met_v in ["rmse", HLAVNA_METRIKA]:
        for m in modely:
            lam, x = vyber[(m, met_v)]
            v = vyhodnot(x, pravda.truth, pravda.cells)
            c = ciel(x, H, D, merania.y, merania.bg, lam)
            riadky_b.append(f"| {met_v} | {m} | {lam:.2e} | " + " | ".join(fmt(k, v[k]) for k in METRIKY)
                            + f" | {int((x < 0).sum())} | {x.sum():.0f} | {c['fit']:.0f} |")

    # rovnaké lambda: oddelí vplyv obmedzenia od vplyvu inej lambda
    riadky_r = []
    for lam_r in [vyber[("nezáporný", HLAVNA_METRIKA)][0], vyber[("Tichonov", HLAVNA_METRIKA)][0]]:
        i = int(np.argmin(abs(LAMBDY_NN - lam_r)))
        for m, x in zip(modely, (X_t[i], X_o[i], X_n[i])):
            v = vyhodnot(x, pravda.truth, pravda.cells)
            riadky_r.append(f"| {LAMBDY_NN[i]:.2e} | {m} | " + " | ".join(fmt(k, v[k]) for k in METRIKY) + " |")

    # jasy jadier pri najlepšom lambda (hlavná metrika)
    jt = jasy_jadier(pravda.truth, pravda.cells)
    jasy = {m: jasy_jadier(vyber[(m, HLAVNA_METRIKA)][1], pravda.cells) for m in modely}
    tab_j = pd.DataFrame({"jadro": np.arange(1, len(jt) + 1), "pravda": jt,
                          **{f"{m}": jasy[m] for m in modely},
                          **{f"rel_{m}": (jasy[m] - jt) / jt for m in modely}})
    tab_j.to_csv(vystupy / "krok6_jasy_jadier.csv", index=False)
    lepsie = int((np.abs(tab_j["rel_nezáporný"]) < np.abs(tab_j["rel_Tichonov"])).sum())

    # (c) posun najlepšieho lambda
    ot, on = metriky_tich["orakula"], nn["orakula"]
    riadky_c = []
    for met in METRIKY_ORAKULUM:
        a = float(ot[(ot.model == "Tichonov") & (ot.metrika == met)].lam_opt.iloc[0])
        o = float(ot[(ot.model == "orez") & (ot.metrika == met)].lam_opt.iloc[0])
        b = float(on[on.metrika == met].lam_opt.iloc[0])
        riadky_c.append(f"| {met} | {a:.2e} | {o:.2e} | {b:.2e} | {a / b:.1f}× |")

    # robustnosť: rozsah lambda, kde je hlavná metrika do 1,25 × minima daného modelu
    def rozsah(lams, hod):
        ok = hod <= 1.25 * hod.min()
        return lams[ok].min(), lams[ok].max()

    tT = tt[tt.model == "Tichonov"]
    rT = rozsah(tT.lam.to_numpy(), tT[HLAVNA_METRIKA].to_numpy())
    rN = rozsah(tn.lam.to_numpy(), tn[HLAVNA_METRIKA].to_numpy())

    i_nn_lam = int(np.argmin(abs(LAMBDY_NN - vyber[("nezáporný", HLAVNA_METRIKA)][0])))
    cena_pri = cena.iloc[i_nn_lam]
    i_t_lam = int(np.argmin(abs(LAMBDY_NN - vyber[("Tichonov", HLAVNA_METRIKA)][0])))
    cena_pri_t = cena.iloc[i_t_lam]

    hlav = "| voľba λ* | model | λ | " + " | ".join(METRIKY) + " | # x<0 | Σx | ‖Hx−(y−b)‖² |"
    riadky = [
        "# Krok 6: porovnanie Tichonov / orez / nezáporný model",
        "",
        "## (a) Čo požiadavka x ≥ 0 stála v pôvodnom cieli (pri rovnakom λ)",
        "",
        f"Cena nezápornosti = f(nezáporný)/f(Tichonov) − 1; v rozsahu λ {LAMBDY_NN[0]:.0e} až {LAMBDY_NN[-1]:.0e}: "
        f"{cena['cena_nn_%'].min():.1f} % až {cena['cena_nn_%'].max():.1f} %. Orez: {cena['cena_orez_%'].min():.1f} % až {cena['cena_orez_%'].max():.1f} %.",
        "",
        "| λ | f Tichonov | f nezáporný | f orez | cena nezáp. | cena orezu | fit T / N / O | ‖Dx‖² T / N / O |",
        "|---|---|---|---|---|---|---|---|",
        *[f"| {r.lam:.2e} | {r.ciel_tich:.0f} | {r.ciel_nn:.0f} | {r.ciel_orez:.0f} | +{r['cena_nn_%']:.1f} % | +{r['cena_orez_%']:.1f} % | "
          f"{r.fit_tich:.0f} / {r.fit_nn:.0f} / {r.fit_orez:.0f} | {r.hlad_tich:.0f} / {r.hlad_nn:.0f} / {r.hlad_orez:.0f} |"
          for _, r in cena.iloc[::4].iterrows()],
        "",
        "## (b) Čo požiadavka priniesla: každý model pri svojom najlepšom λ",
        "",
        hlav, "|---|---|---|" + "---|" * (len(METRIKY) + 3),
        *riadky_b,
        "",
        "### Rovnaké λ (oddelí vplyv obmedzenia od vplyvu inej voľby λ)",
        "",
        "| λ | model | " + " | ".join(METRIKY) + " |", "|---|---|" + "---|" * len(METRIKY),
        *riadky_r,
        "",
        f"Jasy jadier pri λ* podľa {HLAVNA_METRIKA}: nezáporný model je presnejší ako Tichonov v {lepsie} z {len(jt)} jadier "
        "(tabuľka `krok6_jasy_jadier.csv`, graf `krok6_jasy_jadier.png`).",
        "",
        "## (c) Mení nezápornosť najlepšie λ?",
        "",
        "| metrika | λ* Tichonov | λ* orez | λ* nezáporný | pomer Tichonov / nezáporný |",
        "|---|---|---|---|---|",
        *riadky_c,
        "",
        f"Robustnosť ({HLAVNA_METRIKA} do 1,25 × vlastného minima): Tichonov λ ∈ [{rT[0]:.1e}, {rT[1]:.1e}] "
        f"({np.log10(rT[1] / rT[0]):.2f} dekády), nezáporný λ ∈ [{rN[0]:.1e}, {rN[1]:.1e}] ({np.log10(rN[1] / rN[0]):.2f} dekády).",
        "",
        f"Cena v cieli pri λ* nezáporného modelu ({LAMBDY_NN[i_nn_lam]:.1e}): +{cena_pri['cena_nn_%']:.1f} %; "
        f"pri λ* Tichonova ({LAMBDY_NN[i_t_lam]:.1e}): +{cena_pri_t['cena_nn_%']:.1f} %.",
    ]
    (vystupy / "krok6_porovnanie.md").write_text("\n".join(riadky) + "\n", encoding="utf-8")
    print("\n".join(riadky))

    # --- obrázok 1: cena v cieli vs lambda
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].semilogx(cena.lam, cena["cena_nn_%"], "o-", ms=3, color="C2", label="nezáporný")
    ax[0].semilogx(cena.lam, cena["cena_orez_%"], "--", color="C1", label="orez")
    ax[0].set_title("cena v pôvodnom cieli: f/f_Tichonov − 1 [%]")
    ax[0].set_xlabel("λ")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    ax[1].loglog(cena.fit_tich, cena.hlad_tich, "-", label="Tichonov")
    ax[1].loglog(cena.fit_nn, cena.hlad_nn, "o-", ms=3, color="C2", label="nezáporný")
    ax[1].loglog(cena.fit_orez, cena.hlad_orez, "--", color="C1", label="orez")
    ax[1].axvline(merania.y.sum(), color="gray", ls=":", label="Σy (úroveň šumu)")
    ax[1].set_xlabel("‖Hx − (y−b)‖²")
    ax[1].set_ylabel("‖Dx‖²")
    ax[1].set_title("kompromis fit vs. hladkosť (L-krivky)")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(vystupy / "krok6_cena_v_cieli.png", dpi=110)
    plt.close(fig)

    # --- obrázok 2: obrazy a chyby pri najlepšom lambda (hlavná metrika)
    vmax = pravda.truth.max()
    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    ax[0, 0].imshow(pravda.truth, cmap="gray", vmin=0, vmax=vmax)
    ax[0, 0].set_title("pravda")
    ax[1, 0].imshow(pravda.cells, cmap="nipy_spectral")
    ax[1, 0].set_title("maska jadier")
    for j, m in enumerate(modely, start=1):
        lam, x = vyber[(m, HLAVNA_METRIKA)]
        im0 = ax[0, j].imshow(x, cmap="gray", vmin=0, vmax=vmax)
        ax[0, j].set_title(f"{m}, λ*={lam:.1e}", fontsize=10)
        im1 = ax[1, j].imshow(x - pravda.truth, cmap="RdBu_r", vmin=-100, vmax=100)
        ax[1, j].contour(pravda.cells > 0, levels=[0.5], colors="k", linewidths=0.4)
        ax[1, j].set_title(f"chyba x − pravda ({m})", fontsize=10)
    for a in ax.ravel():
        a.axis("off")
    fig.colorbar(im0, ax=ax[0, :], shrink=0.8)
    fig.colorbar(im1, ax=ax[1, :], shrink=0.8)
    fig.savefig(vystupy / "krok6_obrazy.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # --- obrázok 3: jasy jadier (pravda vs. model) a rez
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    for m, st in zip(modely, ["o", "x", "s"]):
        ax[0].plot(jt, 100 * (jasy[m] - jt) / jt, st, label=f"{m} (λ*={vyber[(m, HLAVNA_METRIKA)][0]:.1e})", alpha=0.8)
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("pravý jas jadra [fotóny]")
    ax[0].set_ylabel("relatívna chyba jasu [%]")
    ax[0].set_title("chyba jasu jednotlivých jadier")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    i0 = int(np.unravel_index(pravda.truth.argmax(), pravda.truth.shape)[0])
    ax[1].step(np.arange(48), pravda.truth[i0], where="mid", color="k", label="pravda")
    for m, st in zip(modely, ["-", "--", "-"]):
        ax[1].plot(vyber[(m, HLAVNA_METRIKA)][1][i0], st, lw=1.6 if m == "nezáporný" else 1, label=m)
    ax[1].axhline(0, color="gray", lw=0.6)
    ax[1].set_title(f"rez riadkom p = {i0} (λ* podľa {HLAVNA_METRIKA})")
    ax[1].set_xlabel("stĺpec q")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(vystupy / "krok6_jasy_jadier.png", dpi=110)
    plt.close(fig)


def _kontrolny_solver(nazov: str, lam: float, adresar: Path, vypocet, prepocitat: bool) -> dict:
    """Cache pre kontrolné solvery (OSQP, lsq_linear): x a čas."""
    p = adresar / f"kontrola_{nazov}_lam_{lam:.6e}.npz"
    if p.exists() and not prepocitat:
        z = np.load(p)
        return {"x": z["x"].ravel(), "cas_s": float(z["cas_s"])}
    r = vypocet()
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, x=np.ravel(r["x"]), cas_s=r["cas_s"])
    return {"x": np.ravel(r["x"]), "cas_s": r["cas_s"]}


def krok7_kontrola_optimality(vystupy: Path, X_tich: np.ndarray, nn: dict, prepocitat: bool = False) -> None:
    """Krok 7: je riešenie nezáporného modelu naozaj optimum? A je ním orez?

    1. KKT a duálna medzera pre všetkých 33 riešení Clarabel (vlastný numpy kód),
    2. prepočet cieľa vs. hodnota zo solvera,
    3. pre 5 hodnôt λ iné solvery: OSQP (ADMM + polish) a scipy lsq_linear (bez CVXPY),
    4. tie isté kontroly pre orezané riešenie a pre Tichonova (bez obmedzení).
    """
    import pandas as pd

    merania, _ = nacitaj_instanciu()  # pravda tu nie je potrebná
    H = konvolucna_matica(merania.tvar_x, gauss_psf(merania.sigma))
    D = diferencna_matica(merania.tvar_x)
    d = (merania.y - merania.bg).ravel()
    S = TichonovSolver.zostav(H, D, merania.y, merania.bg, merania.tvar_x)
    dtd = float(d @ d)
    cache = vystupy / "cache"
    tn = nn["tab"]

    # 1 + 2: všetky riešenia Clarabel
    zaz = []
    for i, (lam, x) in enumerate(zip(LAMBDY_NN, nn["X"])):
        k = kkt(x, H, D, d, lam)
        g = dualna_medzera(x, S.HtH, S.DtD, S.Htd, dtd, lam)
        zaz.append({"lam": lam, **k, "ciel_solver": tn.ciel_solver[i], "ciel_prepocet": hodnota_ciela(x, H, D, d, lam),
                    "dolna_hranica": g["dolna_hranica"], "medzera": g["medzera"], "medzera_rel": g["medzera_rel"]})
    kt = pd.DataFrame(zaz)
    kt["rozdiel_ciela_rel"] = (kt.ciel_solver - kt.ciel_prepocet).abs() / kt.ciel_prepocet
    kt.to_csv(vystupy / "krok7_kkt_clarabel.csv", index=False)

    # 3 + 4: vybrané λ, iné solvery, orez a Tichonov
    model = NezapornyModel.zostav(H, D, merania.y, merania.bg, merania.tvar_x)
    vyber = [1e-4, 1.778279e-3, 5.623413e-3, 1e-1, 1.0]
    riadky_s = []
    zaz2 = []
    for lam_v in vyber:
        i = int(np.argmin(abs(LAMBDY_NN - lam_v)))
        lam = float(LAMBDY_NN[i])
        x_cl = nn["X"][i].ravel()
        x_os = _kontrolny_solver("osqp", lam, cache, lambda: model.ries(
            lam, solver="OSQP", eps_abs=1e-9, eps_rel=1e-9, max_iter=400000, polishing=True), prepocitat)
        x_ls = _kontrolny_solver("lsq_linear", lam, cache, lambda: ries_lsq_linear(H, D, d, lam), prepocitat)
        x_t = X_tich[int(np.argmin(abs(LAMBDY - lam)))].ravel()
        x_o = np.maximum(x_t, 0)
        kandidati = {"Clarabel": (x_cl, tn.cas_s[i]), "OSQP": (x_os["x"], x_os["cas_s"]),
                     "lsq_linear": (x_ls["x"], x_ls["cas_s"]), "orez": (x_o, float("nan")),
                     "Tichonov (bez obmedzení)": (x_t, float("nan"))}
        f_best = min(hodnota_ciela(kandidati[s_][0], H, D, d, lam) for s_ in ["Clarabel", "OSQP", "lsq_linear"])
        for meno, (x, cas) in kandidati.items():
            k = kkt(x, H, D, d, lam)
            f = hodnota_ciela(x, H, D, d, lam)
            g = dualna_medzera(x, S.HtH, S.DtD, S.Htd, dtd, lam) if meno != "Tichonov (bez obmedzení)" else None
            zaz2.append({"lam": lam, "riesenie": meno, "ciel": f, "f_minus_fbest": f - f_best,
                         "max_rozdiel_x_vs_clarabel": float(np.abs(x - x_cl).max()), "cas_s": cas, **k,
                         "medzera_rel": g["medzera_rel"] if g else float("nan")})
            medz = f"{g['medzera_rel']:.1e}" if g else "–"
            riadky_s.append(
                f"| {lam:.2e} | {meno} | {f:.4f} | {f - f_best:+.2e} | {np.abs(x - x_cl).max():.1e} | "
                f"{k['primarna']:.1e} | {k['stacionarita']:.1e} | {k['dualna']:.1e} | {k['komplementarita']:.1e} | "
                f"{k['proj_grad']:.1e} | {medz} | "
                f"{'' if np.isnan(cas) else f'{cas:.1f}'} |")
    sv = pd.DataFrame(zaz2)
    sv.to_csv(vystupy / "krok7_solvery_a_orez.csv", index=False)

    o = sv[sv.riesenie == "orez"]
    riadky = [
        "# Krok 7: nezávislá kontrola optimality",
        "",
        "Všetky porušenia KKT sú relatívne: k mierke gradientu s = ‖2Hᵀ(y−b)‖∞ (prípustnosť k max x).",
        "Aktívny pixel: x ≤ 10⁻⁶·max x. proj_grad = ‖x − max(x − ∇f/L, 0)‖∞·L/s nezávisí od tejto hranice.",
        "",
        f"## 1. Všetkých {len(kt)} riešení Clarabel",
        "",
        f"- prípustnosť (x ≥ 0): max porušenie {kt.primarna.max():.1e}",
        f"- stacionarita na voľných pixeloch: max {kt.stacionarita.max():.1e}",
        f"- duálna prípustnosť na aktívnych pixeloch: max porušenie {kt.dualna.max():.1e}",
        f"- komplementarita: max {kt.komplementarita.max():.1e}",
        f"- projektovaný gradient: max {kt.proj_grad.max():.1e}",
        f"- cieľ solvera vs. vlastný prepočet: max relatívny rozdiel {kt.rozdiel_ciela_rel.max():.1e}",
        f"- duálna medzera f(x̂) − q(μ): max relatívna {kt.medzera_rel.max():.1e} (absolútne max {kt.medzera.max():.1e})",
        "",
        "## 2. Iné solvery, orez a Tichonov pri vybraných λ",
        "",
        "f_best = najmenší cieľ z troch solverov. Duálna medzera je certifikát: f(x) − p* ≤ medzera.",
        "",
        "| λ | riešenie | cieľ f | f − f_best | max\|x − x_Clarabel\| | prípustnosť | stacionarita | duálna | komplementarita | proj_grad | duálna medzera (rel) | čas [s] |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        *riadky_s,
        "",
        "## 3. Je optimom aj orezané riešenie?",
        "",
        f"Nie. Pri vybraných λ je cieľ orezu vyšší o {(o.f_minus_fbest / (o.ciel - o.f_minus_fbest)).min():.1%} až "
        f"{(o.f_minus_fbest / (o.ciel - o.f_minus_fbest)).max():.0%} než optimum, stacionarita je porušená až o "
        f"{o.stacionarita.max():.1%} mierky gradientu (Clarabel ≤ {kt.stacionarita.max():.0e}, OSQP ≈ 1e−12) "
        f"a relatívna duálna medzera je {o.medzera_rel.min():.2f} až {o.medzera_rel.max():.1f} (optimum ≤ 1e−8).",
    ]
    (vystupy / "krok7_kontrola_optimality.md").write_text("\n".join(riadky) + "\n", encoding="utf-8")
    print("\n".join(riadky))

    # --- obrázok: gradient pri optime vs. pri oreze
    i = int(np.argmin(abs(LAMBDY_NN - 5.623413e-3)))
    lam = float(LAMBDY_NN[i])
    x_n = nn["X"][i]
    x_o = np.maximum(X_tich[int(np.argmin(abs(LAMBDY - lam)))], 0)
    s_ = float(np.abs(2 * (H.T @ d)).max())
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for a, x, nazov in [(ax[0], x_n, "nezáporný (Clarabel)"), (ax[1], x_o, "orez")]:
        g = (2 * ((S.HtH + lam * S.DtD) @ x.ravel() - S.Htd)).reshape(x.shape) / s_
        im = a.imshow(g, cmap="RdBu_r", vmin=-0.05, vmax=0.05)
        a.contour(x > 1e-6 * x.max(), levels=[0.5], colors="k", linewidths=0.5)
        a.set_title(f"∇f / s, {nazov}, λ={lam:.1e}", fontsize=10)
        a.axis("off")
        fig.colorbar(im, ax=a, shrink=0.8)
    ax[2].semilogx(kt.lam, kt.proj_grad, "o-", ms=3, label="projektovaný gradient")
    ax[2].semilogx(kt.lam, kt.medzera_rel, "s-", ms=3, label="relatívna duálna medzera")
    ax[2].semilogx(o.lam, o.proj_grad, "x--", color="C3", label="orez: projektovaný gradient")
    ax[2].set_yscale("log")
    ax[2].set_xlabel("λ")
    ax[2].set_title("kontroly optimality cez λ (Clarabel)", fontsize=10)
    ax[2].legend(fontsize=8)
    ax[2].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(vystupy / "krok7_kontrola_optimality.png", dpi=110)
    plt.close(fig)


def _pravidla_na_sweepe(lambdy, fit, hladkost, stopy, ciel_d, m):
    """Indexy/λ zvolené pravidlami bez pravdy na danom sweepe."""
    i_l, _ = l_krivka(lambdy, fit, hladkost)
    g = np.array([gcv(f, t, m) for f, t in zip(fit, stopy)])
    return {
        "diskrepancia": diskrepancia_z_mriezky(lambdy, fit, ciel_d),
        "L-krivka": float(lambdy[i_l]),
        "GCV": float(lambdy[int(np.argmin(g))]),
    }, g


def krok8_volba_lambda(vystupy: Path, X_tich: np.ndarray, metriky_tich: dict, nn: dict,
                       prepocitat: bool = False) -> None:
    """Krok 8: voľba λ bez pravdy a koľko stojí oproti orákulu (pre oba modely).

    Pravidlá vidia len y, b, σ. Pravda sa používa až pri vyhodnotení
    a pri simulácii nových realizácií šumu (test robustnosti pravidla).
    """
    import pandas as pd

    merania, pravda = nacitaj_instanciu()
    H = konvolucna_matica(merania.tvar_x, gauss_psf(merania.sigma))
    D = diferencna_matica(merania.tvar_x)
    d = (merania.y - merania.bg).ravel()
    m = merania.y.size
    S = TichonovSolver.zostav(H, D, merania.y, merania.bg, merania.tvar_x)
    model = NezapornyModel.zostav(H, D, merania.y, merania.bg, merania.tvar_x)
    cache = vystupy / "cache"
    ciel_d = ciel_diskrepancie(merania.y)
    tt = metriky_tich["tab"]
    tT = tt[tt.model == "Tichonov"].reset_index(drop=True)
    tN = nn["tab"]
    c3 = pd.read_csv(vystupy / "krok3_tichonov_sweep.csv")  # fit a hladkosť Tichonova

    # stopy (efektívny počet parametrov) – nezávisia od y pri Tichonovovi
    p_stopy = cache / "krok8_stopy_tichonov.npz"
    if p_stopy.exists() and not prepocitat:
        stopy_T = np.load(p_stopy)["stopy"]
    else:
        stopy_T = np.array([stopa_tichonov(S.HtH, S.DtD, l) for l in LAMBDY])
        p_stopy.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p_stopy, stopy=stopy_T)
    stopy_N = np.array([stopa_nezaporny(x, S.HtH, S.DtD, l) for l, x in zip(LAMBDY_NN, nn["X"])])

    volby_T, gcv_T = _pravidla_na_sweepe(LAMBDY, c3.fit.to_numpy(), c3.hladkost.to_numpy(), stopy_T, ciel_d, m)
    volby_N, gcv_N = _pravidla_na_sweepe(LAMBDY_NN, tN.fit.to_numpy(), tN.hladkost.to_numpy(), stopy_N, ciel_d, m)

    # presná diskrepancia: Tichonov Brentom, nezáporný bisekciou (každé riešenie v cache)
    volby_T["diskrepancia"] = diskrepancia_tichonov(S, H, d, ciel_d)

    def fit_nn(lam):
        x = ries_s_cache(model, lam, cache, prepocitat=prepocitat)["x"].ravel()
        return float(np.sum((H @ x - d) ** 2))

    lam_dN, hist_N = diskrepancia_bisekcia(fit_nn, ciel_d, 1e-4, 1e-1, iteracie=7)
    volby_N["diskrepancia"] = lam_dN

    def x_pri(model_meno, lam):
        if model_meno == "Tichonov":
            return S.ries(lam)
        return ries_s_cache(model, lam, cache, prepocitat=prepocitat)["x"]

    # vyhodnotenie: metriky pri zvolenom λ a strata oproti orákulu
    ot, on = metriky_tich["orakula"], nn["orakula"]
    zaz = []
    for model_meno, volby, orak in [("Tichonov", volby_T, ot[ot.model == "Tichonov"]), ("nezáporný", volby_N, on)]:
        for met_o in ["rmse", HLAVNA_METRIKA]:
            r = orak[orak.metrika == met_o].iloc[0]
            zaz.append({"model": model_meno, "pravidlo": f"orákulum ({met_o})", "lam": r.lam_opt,
                        **vyhodnot(x_pri(model_meno, r.lam_opt), pravda.truth, pravda.cells)})
        for pr, lam in volby.items():
            zaz.append({"model": model_meno, "pravidlo": pr, "lam": lam,
                        **vyhodnot(x_pri(model_meno, lam), pravda.truth, pravda.cells)})
    ev = pd.DataFrame(zaz)
    for model_meno in ["Tichonov", "nezáporný"]:
        sel = ev.model == model_meno
        for met in ["rmse", HLAVNA_METRIKA]:
            best = float(ev[sel & (ev.pravidlo == f"orákulum ({met})")][met].iloc[0])
            ev.loc[sel, f"strata_{met}_%"] = 100 * (ev.loc[sel, met] / best - 1)
    ev.to_csv(vystupy / "krok8_volba_lambda.csv", index=False)

    # robustnosť: nové realizácie šumu (simulácia z pravdy, pravidlo pravdu nevidí)
    mu = (H @ pravda.truth.ravel()).reshape(merania.y.shape) + merania.bg
    R_T, R_N = 10, 6
    lam_nn_hrube = np.logspace(-4, -1, 13)
    p_rob = cache / "krok8_robustnost.npz"
    if p_rob.exists() and not prepocitat:
        z = np.load(p_rob, allow_pickle=True)
        rob = list(z["rob"])
    else:
        rob = []
        for k in range(R_T):
            yk = np.random.default_rng(SEED_REALIZACIE + k).poisson(mu).astype(float)
            Sk = TichonovSolver.zostav(H, D, yk, merania.bg, merania.tvar_x)
            Xk = np.stack([Sk.ries(l) for l in LAMBDY])
            dk = (yk - merania.bg).ravel()
            fit_k = np.array([np.sum((H @ x.ravel() - dk) ** 2) for x in Xk])
            hl_k = np.array([np.sum((D @ x.ravel()) ** 2) for x in Xk])
            vk, _ = _pravidla_na_sweepe(LAMBDY, fit_k, hl_k, stopy_T, ciel_diskrepancie(yk), m)
            met_k = np.array([vyhodnot(x, pravda.truth, pravda.cells)[HLAVNA_METRIKA] for x in Xk])
            rm_k = np.array([vyhodnot(x, pravda.truth, pravda.cells)["rmse"] for x in Xk])
            for pr, lam in vk.items():
                xk = Sk.ries(lam)
                v = vyhodnot(xk, pravda.truth, pravda.cells)
                rob.append({"model": "Tichonov", "realizacia": k, "pravidlo": pr, "lam": lam,
                            "lam_orakulum": LAMBDY[int(np.argmin(met_k))], "jas": v[HLAVNA_METRIKA],
                            "jas_orakulum": met_k.min(), "rmse": v["rmse"], "rmse_orakulum": rm_k.min()})
            print(f"  robustnosť Tichonov: realizácia {k + 1}/{R_T}", flush=True)
        mk = NezapornyModel  # nezáporný model: hrubá mriežka, OSQP (rýchly, presnosť overená v kroku 7)
        for k in range(R_N):
            yk = np.random.default_rng(SEED_REALIZACIE + k).poisson(mu).astype(float)
            Mk = mk.zostav(H, D, yk, merania.bg, merania.tvar_x)
            dk = (yk - merania.bg).ravel()
            Xk = np.stack([Mk.ries(l, solver="OSQP", eps_abs=1e-7, eps_rel=1e-7, max_iter=200000,
                                   polishing=True)["x"] for l in lam_nn_hrube])
            fit_k = np.array([np.sum((H @ x.ravel() - dk) ** 2) for x in Xk])
            hl_k = np.array([np.sum((D @ x.ravel()) ** 2) for x in Xk])
            st_k = np.array([stopa_nezaporny(x, S.HtH, S.DtD, l) for l, x in zip(lam_nn_hrube, Xk)])
            vk, _ = _pravidla_na_sweepe(lam_nn_hrube, fit_k, hl_k, st_k, ciel_diskrepancie(yk), m)
            mets = [vyhodnot(x, pravda.truth, pravda.cells) for x in Xk]
            met_k = np.array([v[HLAVNA_METRIKA] for v in mets])
            rm_k = np.array([v["rmse"] for v in mets])
            for pr, lam in vk.items():
                # metrika pri zvolenom λ: interpolácia na hrubej mriežke v log λ
                jas = float(np.interp(np.log(lam), np.log(lam_nn_hrube), met_k))
                rmse = float(np.interp(np.log(lam), np.log(lam_nn_hrube), rm_k))
                rob.append({"model": "nezáporný", "realizacia": k, "pravidlo": pr, "lam": lam,
                            "lam_orakulum": lam_nn_hrube[int(np.argmin(met_k))], "jas": jas,
                            "jas_orakulum": met_k.min(), "rmse": rmse, "rmse_orakulum": rm_k.min()})
            print(f"  robustnosť nezáporný: realizácia {k + 1}/{R_N}", flush=True)
        p_rob.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p_rob, rob=np.array(rob, dtype=object))
    rob = pd.DataFrame(rob)
    rob["strata_jas_%"] = 100 * (rob.jas / rob.jas_orakulum - 1)
    rob["strata_rmse_%"] = 100 * (rob.rmse / rob.rmse_orakulum - 1)
    rob.to_csv(vystupy / "krok8_robustnost.csv", index=False)
    souhrn = rob.groupby(["model", "pravidlo"]).agg(
        n=("lam", "size"), lam_median=("lam", "median"), lam_min=("lam", "min"), lam_max=("lam", "max"),
        strata_jas_median=("strata_jas_%", "median"), strata_jas_max=("strata_jas_%", "max"),
        strata_rmse_median=("strata_rmse_%", "median"), strata_rmse_max=("strata_rmse_%", "max")).reset_index()

    def f_ev(r):
        return (f"| {r.model} | {r.pravidlo} | {r.lam:.2e} | {r.rmse:.2f} | {r[f'strata_rmse_%']:+.0f} % | "
                f"{r.rmse_pozadie:.2f} | {r[HLAVNA_METRIKA]:.1%} | {r[f'strata_{HLAVNA_METRIKA}_%']:+.0f} % | {r.jas_max:.1%} |")

    riadky = [
        "# Krok 8: voľba λ bez pravdy",
        "",
        f"Cieľ diskrepancie (očakávaná veľkosť Poissonovho šumu) = Σy = {ciel_d:.0f}; "
        f"pri pravde je ‖H·truth − (y−b)‖² = {np.sum((H @ pravda.truth.ravel() - d) ** 2):.0f} "
        f"(smerodajná odchýlka tejto veličiny ≈ {np.sqrt(np.sum(2 * mu**2 + mu)):.0f}).",
        "",
        "## Zvolené λ a strata oproti orákulu (táto inštancia)",
        "",
        "Strata = o koľko % je metrika horšia než pri najlepšom λ podľa tej istej metriky (orákulum).",
        "",
        "| model | pravidlo | λ | RMSE | strata RMSE | RMSE pozadia | jas MAPE | strata jas | jas max |",
        "|---|---|---|---|---|---|---|---|---|",
        *[f_ev(r) for _, r in ev.iterrows()],
        "",
        f"Bisekcia diskrepancie pre nezáporný model ({len(hist_N)} riešení CVXPY): "
        + ", ".join(f"λ={l:.2e}→{f:.0f}" for l, f in hist_N),
        "",
        f"Efektívny počet parametrov tr A: Tichonov pri λ_d = {np.interp(np.log(volby_T['diskrepancia']), np.log(LAMBDY), stopy_T):.0f}, "
        f"nezáporný pri λ_d ≈ {np.interp(np.log(lam_dN), np.log(LAMBDY_NN), stopy_N):.0f} (z {merania.y.size} meraní, {pravda.truth.size} neznámych).",
        "",
        f"## Robustnosť: {R_T} nových realizácií šumu (Tichonov), {R_N} (nezáporný, hrubá mriežka 13 λ, OSQP)",
        "",
        "| model | pravidlo | n | λ medián [min, max] | strata jas medián / max | strata RMSE medián / max |",
        "|---|---|---|---|---|---|",
        *[f"| {r.model} | {r.pravidlo} | {r.n} | {r.lam_median:.1e} [{r.lam_min:.1e}, {r.lam_max:.1e}] | "
          f"{r.strata_jas_median:+.0f} % / {r.strata_jas_max:+.0f} % | {r.strata_rmse_median:+.0f} % / {r.strata_rmse_max:+.0f} % |"
          for _, r in souhrn.iterrows()],
    ]
    (vystupy / "krok8_volba_lambda.md").write_text("\n".join(riadky) + "\n", encoding="utf-8")
    print("\n".join(riadky))

    # --- graf 1: pravidlá na krivkách
    fig, ax = plt.subplots(2, 3, figsize=(17, 8.5))
    for r_, (meno, lams, fit, hl, gv, volby, tab_m) in enumerate([
        ("Tichonov", LAMBDY, c3.fit.to_numpy(), c3.hladkost.to_numpy(), gcv_T, volby_T, tT),
        ("nezáporný", LAMBDY_NN, tN.fit.to_numpy(), tN.hladkost.to_numpy(), gcv_N, volby_N, tN),
    ]):
        farby = {"diskrepancia": "C3", "L-krivka": "C4", "GCV": "C1"}
        a = ax[r_, 0]
        a.loglog(lams, fit, "o-", ms=2.5, color="C0" if r_ == 0 else "C2")
        a.axhline(ciel_d, color="C3", ls="--", lw=1, label="Σy (cieľ diskrepancie)")
        a.set_title(f"{meno}: ‖Hx − (y−b)‖² vs λ", fontsize=10)
        a.set_ylim(1.2e5, 2.5e5)
        a = ax[r_, 1]
        a.loglog(fit, hl, "o-", ms=2.5, color="C0" if r_ == 0 else "C2")
        a.set_xlabel("‖Hx − (y−b)‖²")
        a.set_ylabel("‖Dx‖²")
        a.set_title(f"{meno}: L-krivka", fontsize=10)
        a.set_xlim(1.2e5, 4e5)
        for pr, lam in volby.items():
            j = int(np.argmin(abs(np.log(lams / lam))))
            a.plot(fit[j], hl[j], "*", ms=12, color=farby[pr], label=pr)
        a.legend(fontsize=8)
        ax[r_, 0].semilogx(lams, gv / gv.min() * ciel_d, ":", color="C1", label="GCV (škálované)")
        ax[r_, 0].legend(fontsize=8)
        a = ax[r_, 2]
        a.semilogx(tab_m.lam, tab_m[HLAVNA_METRIKA] * 100, "-", color="k", label="jas MAPE [%] (pravda)")
        a.semilogx(tab_m.lam, tab_m["rmse"], "--", color="gray", label="RMSE (pravda)")
        for pr, lam in volby.items():
            a.axvline(lam, color=farby[pr], lw=1.5, label=f"{pr}: {lam:.1e}")
        a.set_ylim(0, 40)
        a.set_xlim(LAMBDY_NN[0] / 2, 2)
        a.set_title(f"{meno}: zvolené λ vs. metriky proti pravde", fontsize=10)
        a.legend(fontsize=7)
        for a in ax[r_]:
            a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(vystupy / "krok8_volba_lambda.png", dpi=110)
    plt.close(fig)

    # --- graf 2: robustnosť
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for j, mm in enumerate(["Tichonov", "nezáporný"]):
        r = rob[rob.model == mm]
        prav = ["diskrepancia", "GCV", "L-krivka"]
        ax[j].boxplot([r[r.pravidlo == p_]["strata_jas_%"] for p_ in prav], tick_labels=prav)
        for i_, p_ in enumerate(prav, start=1):
            ax[j].plot(np.full((r.pravidlo == p_).sum(), i_), r[r.pravidlo == p_]["strata_jas_%"], "o", alpha=0.5)
        ax[j].set_title(f"{mm}: strata v jase jadier oproti orákulu [%]", fontsize=10)
        ax[j].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(vystupy / "krok8_robustnost.png", dpi=110)
    plt.close(fig)


def krok9_experiment_pozadie(vystupy: Path, metriky_tich: dict, nn: dict, prepocitat: bool = False) -> None:
    """Krok 9 – vlastný experiment.

    Otázka: ako sa zmení jas jadier, keď je pozadie odhadnuté o ±5 % / ±10 % vedľa
    (b̂ = 18, 19, 21, 22 namiesto 20)? Je nezáporný model citlivejší alebo odolnejší
    než Tichonov? A pomôže, keď b urobíme neznámou modelu?
    λ je pevné: najlepšie λ podľa jasu jadier pre každý model (z kroku 4 a 5).
    """
    import pandas as pd

    merania, pravda = nacitaj_instanciu()
    H = konvolucna_matica(merania.tvar_x, gauss_psf(merania.sigma))
    D = diferencna_matica(merania.tvar_x)
    S = TichonovSolver.zostav(H, D, merania.y, merania.bg, merania.tvar_x)
    ot, on = metriky_tich["orakula"], nn["orakula"]
    lam_T = float(ot[(ot.model == "Tichonov") & (ot.metrika == HLAVNA_METRIKA)].lam_opt.iloc[0])
    lam_N = float(on[on.metrika == HLAVNA_METRIKA].lam_opt.iloc[0])
    b_hodnoty = [18.0, 19.0, 20.0, 21.0, 22.0]
    jt = jasy_jadier(pravda.truth, pravda.cells)

    zaz, jasy_tab, obrazy = [], [], {}
    for bh in b_hodnoty:
        St = TichonovSolver.zostav(H, D, merania.y, bh, merania.tvar_x)
        x_t = St.ries(lam_T)
        mod = NezapornyModel.zostav(H, D, merania.y, bh, merania.tvar_x)
        adr = vystupy / "cache" if bh == merania.bg else vystupy / "cache" / f"pozadie_b{bh:g}"
        x_n = ries_s_cache(mod, lam_N, adr, prepocitat=prepocitat)["x"]
        for meno, x, lam in [("Tichonov", x_t, lam_T), ("orez", np.maximum(x_t, 0), lam_T), ("nezáporný", x_n, lam_N)]:
            zaz.append({"model": meno, "b_hat": bh, "chyba_b_%": 100 * (bh / merania.bg - 1), "lam": lam,
                        "b_odhad": float("nan"), "suma_x": float(x.sum()),
                        **vyhodnot(x, pravda.truth, pravda.cells)})
            jasy_tab.append({"model": meno, "b_hat": bh, **{f"j{k + 1}": v for k, v in enumerate(jasy_jadier(x, pravda.cells))}})
            obrazy[(meno, bh)] = x
        print(f"  b̂ = {bh:g}: hotovo", flush=True)

    # rozšírenie: b ako neznáma (jedno riešenie, nezávisí od b̂)
    x_tb, b_tb = tichonov_b_neznama(S.HtH, S.DtD, H, merania.y, lam_T, merania.tvar_x)
    p_nb = vystupy / "cache" / f"pozadie_b_neznama_lam_{lam_N:.6e}.npz"
    if p_nb.exists() and not prepocitat:
        z = np.load(p_nb)
        x_nb, b_nb = z["x"], float(z["b"])
    else:
        r = nezaporny_b_neznama(H, D, merania.y, lam_N, merania.tvar_x)
        x_nb, b_nb = r["x"], r["b"]
        np.savez_compressed(p_nb, x=x_nb, b=b_nb)
    for meno, x, lam, bo in [("Tichonov, b neznáma", x_tb, lam_T, b_tb), ("nezáporný, b neznáma", x_nb, lam_N, b_nb)]:
        zaz.append({"model": meno, "b_hat": float("nan"), "chyba_b_%": float("nan"), "lam": lam, "b_odhad": bo,
                    "suma_x": float(x.sum()), **vyhodnot(x, pravda.truth, pravda.cells)})
        obrazy[(meno, None)] = x
    tab = pd.DataFrame(zaz)
    tab.to_csv(vystupy / "krok9_pozadie.csv", index=False)
    pd.DataFrame(jasy_tab).to_csv(vystupy / "krok9_jasy_jadier.csv", index=False)

    # teoretická predikcia pre Tichonova (lineárny): Δx = −(b̂ − b)·u
    u = posun_tichonova(S.HtH, S.DtD, H, lam_T, merania.tvar_x)
    du_jadra = jasy_jadier(u, pravda.cells)
    pred_bias = -np.mean(du_jadra / jt)  # zmena biasu jasu na +1 foton/px chyby b
    plocha_jadier = int((pravda.cells > 0).sum())

    def f(v, met):
        return f"{v:+.1%}" if met == "jas_bias" else (f"{v:.1%}" if met.startswith("jas_") else f"{v:.2f}")

    riadky = [
        "# Krok 9: vlastný experiment – pozadie odhadnuté vedľa",
        "",
        "Otázka: ako sa zmení integrovaný jas jadier, keď je pozadie odhadnuté o ±5 % alebo ±10 % vedľa "
        "(b̂ = 18, 19, 21, 22 namiesto 20)? Je nezáporný model citlivejší alebo odolnejší ako Tichonov? "
        "Pomôže, keď pozadie urobíme neznámou modelu?",
        "",
        f"λ pevné, najlepšie podľa jasu jadier: Tichonov {lam_T:.2e}, nezáporný {lam_N:.2e}. "
        f"Chyba b o 1 foton/px znamená {merania.y.size} fotónov v celom meraní, čo je {merania.y.size / pravda.truth.sum():.1%} celkového signálu.",
        "",
        "| model | b̂ | chyba b | Σx | RMSE | RMSE pozadia | Σx na pozadí | jas MAPE | jas bias | jas max |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in tab.iterrows():
        bh = "odhad " + f"{r.b_odhad:.2f}" if np.isnan(r.b_hat) else f"{r.b_hat:g}"
        ch = "–" if np.isnan(r["chyba_b_%"]) else f"{r['chyba_b_%']:+.0f} %"
        riadky.append(f"| {r.model} | {bh} | {ch} | {r.suma_x:.0f} | {r.rmse:.2f} | {r.rmse_pozadie:.2f} | "
                      f"{r.jas_pozadia:.0f} | {r.jas_mape:.1%} | {r.jas_bias:+.1%} | {r.jas_max:.1%} |")
    tT = tab[tab.model == "Tichonov"].set_index("b_hat")
    tN = tab[tab.model == "nezáporný"].set_index("b_hat")
    riadky += [
        "",
        "## Linearita Tichonova (teória vs. výpočet)",
        "",
        f"Tichonov je lineárny v dátach: x(b̂) = x(b) − (b̂ − b)·u, u = (HᵀH + λDᵀD)⁻¹Hᵀ1. "
        f"Priemer u v jadrách = {u[pravda.cells > 0].mean():.3f}, na pozadí = {u[pravda.cells == 0].mean():.3f}, Σu = {u.sum():.0f}.",
        f"Predikovaná zmena biasu jasu: {pred_bias:+.2%} na +1 foton/px chyby b; "
        f"vypočítaná: b̂ = 22 → {tT.jas_bias[22.0] - tT.jas_bias[20.0]:+.2%}, b̂ = 18 → {tT.jas_bias[18.0] - tT.jas_bias[20.0]:+.2%} "
        f"(predikcia ±{2 * abs(pred_bias):.2%}).",
        "",
        "## Asymetria nezáporného modelu",
        "",
        f"Zmena biasu jasu oproti b̂ = 20: nezáporný b̂ = 18 → {tN.jas_bias[18.0] - tN.jas_bias[20.0]:+.1%}, "
        f"b̂ = 22 → {tN.jas_bias[22.0] - tN.jas_bias[20.0]:+.1%}; Tichonov ±{abs(tT.jas_bias[18.0] - tT.jas_bias[20.0]):.1%}.",
        f"Plocha masiek jadier: {plocha_jadier} px z {pravda.truth.size}.",
    ]
    (vystupy / "krok9_pozadie.md").write_text("\n".join(riadky) + "\n", encoding="utf-8")
    print("\n".join(riadky))

    # --- graf 1: metriky vs b̂
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for meno, st in [("Tichonov", "o-"), ("orez", "x--"), ("nezáporný", "s-")]:
        t = tab[tab.model == meno]
        ax[0].plot(t.b_hat, t.jas_bias * 100, st, label=meno)
        ax[1].plot(t.b_hat, t.jas_mape * 100, st, label=meno)
        ax[2].plot(t.b_hat, t.jas_pozadia, st, label=meno)
    for meno, farba in [("Tichonov, b neznáma", "C0"), ("nezáporný, b neznáma", "C2")]:
        r = tab[tab.model == meno].iloc[0]
        for a, v in zip(ax, [r.jas_bias * 100, r.jas_mape * 100, r.jas_pozadia]):
            a.axhline(v, color=farba, ls=":", lw=1.2, label=f"{meno} (b̂={r.b_odhad:.2f})")
    ax[0].plot(b_hodnoty, (tT.jas_bias[20.0] + pred_bias * (np.array(b_hodnoty) - 20)) * 100, "k:", lw=0.8,
               label="Tichonov – teória (lineárne)")
    ax[0].set_title("jas jadier: bias [%]")
    ax[1].set_title("jas jadier: priemer |rel. chyby| [%]")
    ax[2].set_title("Σx na pozadí [fotóny] (pravda 76)")
    for a in ax:
        a.axvline(20, color="gray", lw=0.6)
        a.set_xlabel("použité pozadie b̂ (pravé b = 20)")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(vystupy / "krok9_pozadie.png", dpi=110)
    plt.close(fig)

    # --- graf 2: obrazy pri b̂ = 18 a 22
    vmax = pravda.truth.max()
    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    for i, bh in enumerate([18.0, 22.0]):
        for j, meno in enumerate(["Tichonov", "orez", "nezáporný"]):
            x = obrazy[(meno, bh)]
            ax[i, j].imshow(x, cmap="gray", vmin=0, vmax=vmax)
            ax[i, j].set_title(f"{meno}, b̂ = {bh:g}", fontsize=10)
        im = ax[i, 3].imshow(obrazy[("nezáporný", bh)] - obrazy[("nezáporný", 20.0)], cmap="RdBu_r", vmin=-20, vmax=20)
        ax[i, 3].contour(pravda.cells > 0, levels=[0.5], colors="k", linewidths=0.4)
        ax[i, 3].set_title(f"nezáporný: x(b̂={bh:g}) − x(b̂=20)", fontsize=10)
        fig.colorbar(im, ax=ax[i, 3], shrink=0.8)
    for a in ax.ravel():
        a.axis("off")
    fig.tight_layout()
    fig.savefig(vystupy / "krok9_obrazy.png", dpi=110)
    plt.close(fig)


OCAKAVANE_VYSTUPY = [
    "prehlad_dat.md", "prehlad_dat.png",
    "krok2_model.md", "krok2_model.png", "krok2_rezidua_hist.png",
    "krok3_tichonov.md", "krok3_tichonov_sweep.csv", "krok3_obrazy.png", "krok3_rez.png",
    "krok3_zavislost_na_lambda.png",
    "krok4_metriky.md", "krok4_metriky_sweep.csv", "krok4_oraklove_lambda.csv",
    "krok4_metriky_vs_lambda.png", "krok4_jasy_jadier.png",
    "krok5_nezaporny.md", "krok5_nezaporny_sweep.csv", "krok5_oraklove_lambda.csv",
    "krok5_metriky_vs_lambda.png", "krok5_obrazy.png",
    "krok6_porovnanie.md", "krok6_cena_v_cieli.csv", "krok6_jasy_jadier.csv",
    "krok6_cena_v_cieli.png", "krok6_jasy_jadier.png", "krok6_obrazy.png",
    "krok7_kontrola_optimality.md", "krok7_kkt_clarabel.csv", "krok7_solvery_a_orez.csv",
    "krok7_kontrola_optimality.png",
    "krok8_volba_lambda.md", "krok8_volba_lambda.csv", "krok8_robustnost.csv",
    "krok8_volba_lambda.png", "krok8_robustnost.png",
    "krok9_pozadie.md", "krok9_pozadie.csv", "krok9_jasy_jadier.csv", "krok9_pozadie.png", "krok9_obrazy.png",
    *VYSTUPY_DOPLNKOV,
]


def _verzie() -> dict:
    import platform
    from importlib.metadata import version

    v = {"python": platform.python_version()}
    for bal in ["numpy", "scipy", "cvxpy", "clarabel", "osqp", "pandas", "matplotlib"]:
        try:
            v[bal] = version(bal)
        except Exception:  # pragma: no cover
            v[bal] = "?"
    return v


def suhrn(vystupy: Path, casy: list, prepocitat: bool) -> list:
    """Zapíše vystupy/suhrn.md; vráti zoznam chýbajúcich výstupov."""
    import pandas as pd

    chybaju = [f for f in OCAKAVANE_VYSTUPY if not (vystupy / f).exists()]
    o4 = pd.read_csv(vystupy / "krok4_oraklove_lambda.csv")
    o5 = pd.read_csv(vystupy / "krok5_oraklove_lambda.csv")
    vl = pd.read_csv(vystupy / "krok8_volba_lambda.csv")
    rob = pd.read_csv(vystupy / "krok8_robustnost.csv")
    poz = pd.read_csv(vystupy / "krok9_pozadie.csv")
    kk = pd.read_csv(vystupy / "krok7_solvery_a_orez.csv")

    def orak(t, metrika):
        r = t[t.metrika == metrika].iloc[0]
        return r.lam_opt, r.hodnota

    riadky = ["# M03: súhrn behu `reseni.py`", ""]
    riadky += [f"Režim: {'--prepocitat (všetko znova)' if prepocitat else 's cache riešení CVXPY'}; "
               f"celkový čas {sum(c for _, c in casy):.0f} s.", ""]
    riadky += ["## Prostredie", "", "| balík | verzia |", "|---|---|"]
    riadky += [f"| {k} | {v} |" for k, v in _verzie().items()]
    riadky += ["", "## Časy krokov", "", "| krok | čas [s] |", "|---|---|"]
    riadky += [f"| {n} | {c:.1f} |" for n, c in casy]
    riadky += ["", "## Kľúčové čísla", "", "| model | λ* (jas) | chyba jasu jadier pri λ* | λ* (RMSE) | RMSE pri λ* |",
               "|---|---|---|---|---|"]
    for meno, t in [("Tichonov", o4[o4.model == "Tichonov"]), ("nezáporný", o5)]:
        lj, hj = orak(t, "jas_mape")
        lr, hr = orak(t, "rmse")
        riadky.append(f"| {meno} | {lj:.2e} | {100 * hj:.1f} % | {lr:.2e} | {hr:.2f} |")
    med = kk[kk.riesenie.isin(["Clarabel", "OSQP", "lsq_linear"])].groupby("riesenie").medzera_rel.max()
    o = kk[kk.riesenie == "orez"]
    oz = 100 * o.f_minus_fbest / (o.ciel - o.f_minus_fbest)  # relatívne k optimu
    riadky += ["", "- Kontrola optimality (krok 7): najväčšia relatívna duálna medzera "
               + ", ".join(f"{k} {v:.0e}" for k, v in med.items())
               + f"; orez má cieľ vyšší o {oz.min():.1f} % až {oz.max():.0f} % (nie je optimum)."]
    g = vl[(vl.model == "nezáporný") & (vl.pravidlo == "GCV")]
    if len(g):
        riadky.append(f"- Voľba λ bez pravdy (krok 8): nezáporný model + GCV → λ = {g.lam.iloc[0]:.2e}, "
                      f"chyba jasu {100 * g.jas_mape.iloc[0]:.1f} %.")
    rg = rob[(rob.model == "nezáporný") & (rob.pravidlo == "GCV")]
    if len(rg):
        riadky.append(f"- Robustnosť (krok 8, {rg.realizacia.nunique()} realizácií): medián chyby jasu "
                      f"{100 * rg.jas.median():.1f} % (orákulum {100 * rg.jas_orakulum.median():.1f} %).")
    bn = poz[poz.b_odhad.notna() & (poz.model.str.contains("nezáporný"))]
    if len(bn):
        riadky.append(f"- Pozadie ako neznáma (krok 9): b̂ = {bn.b_odhad.iloc[0]:.2f} (pravé 20), "
                      f"chyba jasu {100 * bn.jas_mape.iloc[0]:.1f} %.")
    riadky += ["", "## Kontrola výstupov", ""]
    riadky.append(f"Všetkých {len(OCAKAVANE_VYSTUPY)} očakávaných výstupov existuje." if not chybaju
                  else "Chýbajú: " + ", ".join(chybaju))
    (vystupy / "suhrn.md").write_text("\n".join(riadky) + "\n", encoding="utf-8")
    return chybaju


def main() -> None:
    import argparse
    import time

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prepocitat", action="store_true", help="ignorovať cache riešení CVXPY")
    args = ap.parse_args()
    VYSTUPY_DIR.mkdir(parents=True, exist_ok=True)
    casy = []

    def krok(nazov, fn, *a, **kw):
        print(f"\n=== {nazov} ===", flush=True)
        t0 = time.perf_counter()
        r = fn(*a, **kw)
        casy.append((nazov, time.perf_counter() - t0))
        print(f"--- {nazov}: {casy[-1][1]:.1f} s", flush=True)
        return r

    p = args.prepocitat
    krok("1 prehľad dát", prehlad_dat, VYSTUPY_DIR)
    krok("2 dopredný model", kontrola_modelu, VYSTUPY_DIR)
    X_tich = krok("3 Tichonov a orez", krok3_tichonov, VYSTUPY_DIR)
    metriky_tich = krok("4 metriky", krok4_metriky, VYSTUPY_DIR, X_tich)
    nn = krok("5 nezáporný model", krok5_nezaporny, VYSTUPY_DIR, metriky_tich, prepocitat=p)
    krok("6 porovnanie", krok6_porovnanie, VYSTUPY_DIR, X_tich, metriky_tich, nn)
    krok("7 kontrola optimality", krok7_kontrola_optimality, VYSTUPY_DIR, X_tich, nn, prepocitat=p)
    krok("8 voľba λ", krok8_volba_lambda, VYSTUPY_DIR, X_tich, metriky_tich, nn, prepocitat=p)
    krok("9 experiment s pozadím", krok9_experiment_pozadie, VYSTUPY_DIR, metriky_tich, nn, prepocitat=p)
    krok("10 Richardson–Lucy", krok10_richardson_lucy, VYSTUPY_DIR)
    krok("11 podmienky", krok11_podmienky, VYSTUPY_DIR)
    krok("12 robustnosť pravidiel", krok12_robustnost, VYSTUPY_DIR)
    chybaju = suhrn(VYSTUPY_DIR, casy, p)
    print(f"\nVýstupy uložené do {VYSTUPY_DIR} (súhrn: suhrn.md), spolu {sum(c for _, c in casy):.0f} s.")
    if chybaju:
        print("CHÝBAJÚ výstupy: " + ", ".join(chybaju))
        sys.exit(1)


if __name__ == "__main__":
    main()
