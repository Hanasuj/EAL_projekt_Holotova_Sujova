"""Stratégie hľadania receptu pre úlohu S06.

Modul zámerne neimportuje simulátor. Stratégia dostane objekt ``Pokus``
(jediná cesta k meraniu), medze a východiskový recept a vráti slovník
``{"x": odporúčaný recept, "odhad": odhad jeho výťažku, ...}``.

Režimy: ``"postupne"`` = jedna jamka na meranie (každé meranie je vlastná
doska), ``"davky"`` = dosky po ``velkost`` jamkách, výsledky až po celej doske.
"""

import itertools

import numpy as np
from scipy.stats import qmc

from s06_model import GP, log_vytazok, na_jednotky, najlepsi_merany, z_jednotiek


class Pokus:
    """Jeden pokus v laboratóriu z pohľadu stratégie: meria po doskách podľa
    režimu a pamätá si všetko, čo stratégia videla."""

    def __init__(self, meraj, rezim, rozpocet, velkost=8):
        if rezim not in ("postupne", "davky"):
            raise ValueError(f"neznámy režim {rezim!r}")
        self.meraj, self.rezim, self.rozpocet, self.velkost = meraj, rezim, int(rozpocet), int(velkost)
        self.X, self.y, self.dosky = [], [], []
        self._doska = 0

    @property
    def zostava(self):
        return self.rozpocet - len(self.y)

    @property
    def krok(self):
        """Koľko receptov sa navrhuje naraz bez znalosti výsledkov."""
        return 1 if self.rezim == "postupne" else self.velkost

    def zmeraj(self, X):
        """Zmeria recepty (n, 4); viac než jednu dosku rozdelí na dosky."""
        X = np.atleast_2d(np.asarray(X, float))
        vysledky = []
        for i in range(0, len(X), self.krok):
            cast = X[i:i + self.krok]
            y = np.asarray(self.meraj(cast), float).ravel()
            self._doska += 1
            self.X.extend(r.copy() for r in cast)
            self.y.extend(float(v) for v in y)
            self.dosky.extend([self._doska] * len(cast))
            vysledky.append(y)
        return np.concatenate(vysledky)


def _geometricky_priemer(y):
    """Priemer v logaritme: mieri na skutočný výťažok (medián budúcich jamiek)."""
    return float(np.exp(np.mean(np.log(np.maximum(y, 1e-300)))))


# ------------------------------------------------------------------ OFAT

def ofat(pokus, rng, meze, vychodzi, poradie=(0, 1, 2, 3), zvysok="repliky"):
    """Postup laborantky: faktor po faktore, osem rovnomerne rozložených
    hodnôt, najlepšia sa ponechá. Zvyšné jamky: ``"repliky"`` = opakovania
    výsledného receptu, ``"znova"`` = druhý prechod prvého faktora."""
    meze = np.asarray(meze, float)
    x = np.asarray(vychodzi, float).copy()
    if pokus.rezim == "davky":
        # jeden prechod = jedna doska; pri menšom rozpočte (napr. 24 jamiek =
        # 3 dosky) sa na posledné faktory nedostane a ostanú na východiskovej hodnote
        n = min(pokus.velkost, pokus.rozpocet)
        poradie = tuple(poradie)[:max(1, pokus.rozpocet // n)]
    else:
        n = max(2, min(pokus.velkost, pokus.rozpocet // len(poradie)))
    naivny = np.nan

    def prechod(j):
        nonlocal naivny
        mriezka = np.linspace(meze[j, 0], meze[j, 1], n)
        X = np.tile(x, (n, 1))
        X[:, j] = mriezka
        y = pokus.zmeraj(X)
        x[j] = mriezka[int(np.argmax(y))]
        naivny = float(np.max(y))  # hodnota víťaznej jamky posledného prechodu

    for j in poradie:
        prechod(j)
    odhad = naivny
    if zvysok == "znova" and pokus.zostava >= n:
        prechod(poradie[0])
        odhad = naivny
    if pokus.zostava > 0:  # opakovania výsledného receptu
        odhad = _geometricky_priemer(pokus.zmeraj(np.tile(x, (pokus.zostava, 1))))
    return dict(x=x, odhad=odhad, naivny=naivny)


# ------------------------------------------------------------------ náhodné hľadanie

def nahodne(pokus, rng, meze, vychodzi):
    """Rovnomerne náhodné recepty; odporúča sa jamka s najvyššou hodnotou."""
    meze = np.asarray(meze, float)
    U = rng.uniform(size=(pokus.rozpocet, len(meze)))
    X = z_jednotiek(U, meze)
    y = pokus.zmeraj(X)
    i = int(np.argmax(y))
    return dict(x=X[i].copy(), odhad=float(y[i]), naivny=float(y[i]))


# ------------------------------------------------------------------ evolučná stratégia

def evolucna(pokus, rng, meze, vychodzi, sigma0=0.25, mu=3, zmensenie=0.8):
    """(μ, λ)-ES, λ = veľkosť dosky. Jedna generácia = jedna doska, takže
    poradie potomkov nie je ovplyvnené spoločnou chybou dosky; rodičia sa po
    každej generácii zahodia (žiadny recept neprežíva vďaka šťastnému meraniu).
    Posledná doska sú opakovania výsledného stredu."""
    meze = np.asarray(meze, float)
    lam = pokus.velkost
    stred = na_jednotky(vychodzi, meze)
    sigma = float(sigma0)
    generacii = max(1, (pokus.rozpocet - lam) // lam)
    for _ in range(generacii):
        U = np.clip(stred + sigma * rng.standard_normal((lam, len(meze))), 0.0, 1.0)
        y = pokus.zmeraj(z_jednotiek(U, meze))
        vybrani = np.argsort(y)[::-1][:mu]
        stred = U[vybrani].mean(axis=0)
        sigma *= zmensenie
        naivny = float(np.max(y))
    x = z_jednotiek(stred, meze)
    odhad = naivny
    if pokus.zostava > 0:
        odhad = _geometricky_priemer(pokus.zmeraj(np.tile(x, (pokus.zostava, 1))))
    return dict(x=x, odhad=odhad, naivny=naivny)


# ------------------------------------------------------------------ bayesovská optimalizácia

def _kandidati(gp, sobol, rng, pocet_stredov=5, na_stred=40):
    """Kandidátske body: pevná rovnomerná množina a okolie najlepších
    zmeraných receptov (akvizícia je v mŕtvych zónach plochá, gradientové
    hľadanie by tam stálo)."""
    mu, _ = gp.predpoved(gp.U)
    stredy = gp.U[np.argsort(mu)[::-1][:pocet_stredov]]
    okolie = [np.clip(s + sd * rng.standard_normal((na_stred // 2, gp.U.shape[1])), 0, 1)
              for s in stredy for sd in (0.05, 0.12)]
    return np.vstack([sobol] + okolie)


def bayes(pokus, rng, meze, vychodzi, kappa=1.0, repliky=4, n_init=8, preladit=4,
          min_vzdialenost=0.03):
    """Bayesovská optimalizácia: gaussovský proces na logaritme výťažku
    a akvizícia UCB (predpoveď + kappa × neistota). Dávka sa skladá postupne:
    po výbere bodu model predstiera, že vyšla jeho predpoveď.

    Posledných ``repliky`` jamiek sú opakovania kandidáta, ktorý sa určí
    PRED ich zmeraním. Odporúča sa zmeraný recept s najvyššou predpoveďou
    a hlási sa predpoveď modelu pre tento recept."""
    meze = np.asarray(meze, float)
    d, B = len(meze), pokus.rozpocet
    repliky = int(min(repliky, B))
    # prvá dávka: východiskový recept + latinská hyperkocka
    U0 = np.vstack([na_jednotky(vychodzi, meze),
                    qmc.LatinHypercube(d=d, rng=rng).random(max(n_init - 1, 1))])
    pokus.zmeraj(z_jednotiek(U0[:max(1, min(n_init, B - repliky))], meze))
    sobol = qmc.Sobol(d=d, rng=rng).random_base2(11)

    hyper, kandidat, od_ladenia = None, None, 10**9
    while pokus.zostava > 0:
        k = min(pokus.krok, pokus.zostava)
        hotovo = B - pokus.zostava
        n_rep = int(np.clip(hotovo + k - (B - repliky), 0, k))  # opakovania v tomto kole
        ladit = pokus.rezim == "davky" or od_ladenia >= preladit
        U = na_jednotky(np.array(pokus.X), meze)
        gp = GP(U, log_vytazok(pokus.y), pokus.dosky, hyper=hyper, ladit=ladit)
        hyper = gp.hyper
        od_ladenia = k if ladit else od_ladenia + k
        if n_rep > 0 and kandidat is None:
            kandidat = U[najlepsi_merany(gp)[0]].copy()  # určený pred meraním opakovaní
        nova_doska = pokus._doska + 1
        nove, gpf = [], gp
        for _ in range(n_rep):
            nove.append(kandidat)
            gpf = gpf.s_fantaziou(kandidat, nova_doska)
        if k > n_rep:
            C = _kandidati(gp, sobol, rng)
        for _ in range(k - n_rep):
            mu, var = gpf.predpoved(C)
            ucb = mu + kappa * np.sqrt(var)
            for u in nove:  # nie dvakrát takmer ten istý bod v jednej dávke
                ucb[np.linalg.norm(C - u, axis=1) < min_vzdialenost] = -np.inf
            u = C[int(np.argmax(ucb))]
            nove.append(u)
            gpf = gpf.s_fantaziou(u, nova_doska)
        pokus.zmeraj(z_jednotiek(np.array(nove), meze))

    U = na_jednotky(np.array(pokus.X), meze)
    gp = GP(U, log_vytazok(pokus.y), pokus.dosky, hyper=hyper, ladit=True)
    i, mu = najlepsi_merany(gp)
    return dict(x=np.array(pokus.X[i]).copy(), odhad=float(np.exp(mu)), naivny=float(np.max(pokus.y)))


STRATEGIE = {"ofat": ofat, "nahodne": nahodne, "es": evolucna, "bayes": bayes}
VSETKY_PORADIA = list(itertools.permutations(range(4)))
