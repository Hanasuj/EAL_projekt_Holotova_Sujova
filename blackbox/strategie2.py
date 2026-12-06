"""Stratégie druhej verzie (po priebežnej kontrole).

Vychádzajú z diagnostiky štruktúry funkcií (docs/experimenty.md, D10–D13):

* ``f2``    – malý prieskum (LHS), krátka Newtonova sonda z niekoľkých
              kandidátov a dokončenie Newtonovou metódou s modelom z konečných
              diferencií; zvyšok rozpočtu je poistka (ďalšie kandidáty, prieskum);
* ``f20``   – BFGS, ktorej počiatočná matica je inverzia Hessovej matice
              z konečných diferencií; na konci spresnenie centrálnymi diferenciami;
* ``f2000`` – funkcia je súčet nezávislých častí: slabé premenné sú separabilné
              a majú tvar alfa*exp(gama*x) + beta*x (uzavretý vzorec minima zo
              štyroch hodnôt), silné premenné sa delia na malé nezávislé bloky,
              ktoré sa optimalizujú každý zvlášť.

Pri rozpočte, ktorý na prvú fázu nestačí (testy), sa použijú stratégie prvej
verzie zo ``strategie.py``.
"""

from __future__ import annotations

import math

import numpy as np

import metody
import strategie as v1
from spolocne import Vyhodnocovac, latinska_hyperkocka


LADENIE_ZAZNAM = None      # zoznam, do ktorého sa pri ladení zapisujú míľniky (inak None)


def _zaznam(ev, co, **kw):
    if LADENIE_ZAZNAM is not None:
        LADENIE_ZAZNAM.append(dict(co=co, vyhodnotenia=ev.pouzite, best=ev.best_y, **kw))


class _Koniec(Exception):
    """Rozpočet je vyčerpaný – stratégia sa má ukončiť."""


def _davka(ev: Vyhodnocovac):
    """Funkcia X -> (X_vyhodnotene, y); pri nedostatku rozpočtu vyhodí _Koniec."""
    def fun(X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if ev.zostava() < X.shape[0]:
            ev.hodnot(X)                 # vyhodnotí, čo sa zmestí (počíta sa do f.best_x)
            raise _Koniec
        Xe, y = ev.hodnot(X)
        if y.size < X.shape[0]:
            raise _Koniec
        return Xe, y
    return fun


# ---------------------------------------------------------------------------
# Newtonova metóda s úplným modelom z konečných diferencií (malý rozmer d <= 6)
#   gradient a diagonála Hessovej matice z f(x ± h e_i), mimodiagonálne prvky
#   z f(x + h e_i + h e_j); jeden model stojí 2d + d(d-1)/2 vyhodnotení.
#   Záporné vlastné čísla sa nahradia absolútnou hodnotou (krok je vždy smer
#   klesania modelu), dĺžka kroku je obmedzená a krok sa skracuje.
# ---------------------------------------------------------------------------
class Newton:
    def __init__(self, fun, x, fx, lower, upper, h0, strop, h_min=1e-5):
        self.fun = fun
        self.x = np.asarray(x, dtype=float).copy()
        self.fx = float(fx)
        self.lower, self.upper = lower, upper
        self.h = float(h0)
        self.h_min = h_min
        self.strop = float(strop)
        self.hotovo = False
        self.predpoved = -math.inf
        self.bez_zlepsenia = 0
        self.pouzite = 0

    def _eval(self, X):
        Xe, y = self.fun(X)
        self.pouzite += len(y)
        return Xe, y

    def krok(self):
        """Jedna iterácia. Vráti True, ak sa bod zlepšil."""
        if self.hotovo:
            return False
        d = len(self.x)
        h = self.h
        # stred šablóny posunúť tak, aby sa celá zmestila do hraníc
        c = np.clip(self.x, self.lower + h, self.upper - h)
        if np.any(c != self.x):
            Xe, y = self._eval(c[None, :])
            if y[0] < self.fx:
                self.x, self.fx = Xe[0], float(y[0])
            c, fc = Xe[0], float(y[0])
        else:
            fc = self.fx
        E = np.eye(d) * h
        iu = np.triu_indices(d, 1)
        P = np.vstack([c + E, c - E, c + E[iu[0]] + E[iu[1]]])
        Pe, y = self._eval(P)
        fp, fm, fpp = y[:d], y[d:2 * d], y[2 * d:]
        with np.errstate(all="ignore"):       # nekonečné hodnoty funkcie -> model sa nepoužije
            g = (fp - fm) / (2 * h)
            H = np.zeros((d, d))
            H[iu] = (fpp - fp[iu[0]] - fp[iu[1]] + fc) / h ** 2
            H = H + H.T
            H[np.arange(d), np.arange(d)] = (fp - 2 * fc + fm) / h ** 2
        f_start = self.fx
        zlepsene = False
        self.predpoved = -math.inf            # odhad hodnoty minima z modelu (ak je konvexný)
        if np.all(np.isfinite(H)) and np.all(np.isfinite(g)):
            w, Q = np.linalg.eigh(H)
            if w[0] > 1e-9 * max(float(w[-1]), 1e-300):
                self.predpoved = fc - 0.5 * float(np.sum((Q.T @ g) ** 2 / w))
            w = np.maximum(np.abs(w), max(1e-6 * float(np.max(np.abs(w))), 1e-12))
            krok = -Q @ ((Q.T @ g) / w)
            dlzka = float(np.linalg.norm(krok))
            if dlzka > self.strop:
                krok *= self.strop / dlzka
                dlzka = self.strop
            t = 1.0
            for _ in range(5):
                Xe, yn = self._eval((c + t * krok)[None, :])
                if yn[0] < self.fx:
                    self.x, self.fx = Xe[0], float(yn[0])
                    zlepsene = True
                    break
                t *= 0.3
            posun = t * dlzka if zlepsene else 0.0
        else:
            posun = 0.0
        # aj bod šablóny môže byť lepší
        i = int(np.argmin(y))
        if y[i] < self.fx:
            self.x, self.fx = Pe[i], float(y[i])
            zlepsene = True
            posun = max(posun, h)
        if zlepsene:
            self.h = min(self.h, max(0.5 * posun, self.h_min))
        else:
            self.h *= 0.25
        prah = 4e-15 * abs(self.fx) + 1e-14
        if f_start - self.fx <= prah:
            self.bez_zlepsenia += 1
        else:
            self.bez_zlepsenia = 0
        if self.h < self.h_min:
            self.h = self.h_min
            if self.bez_zlepsenia >= 1:
                self.hotovo = True
        if self.bez_zlepsenia >= 2:
            self.hotovo = True
        return zlepsene

    def bez(self, max_vyhodnoteni=None, max_iter=60):
        zac = self.pouzite
        for _ in range(max_iter):
            if self.hotovo:
                break
            if max_vyhodnoteni is not None and self.pouzite - zac >= max_vyhodnoteni:
                break
            self.krok()
        return self.x, self.fx


# ---------------------------------------------------------------------------
# f2
# ---------------------------------------------------------------------------
def strategia_f2(ev: Vyhodnocovac, rng, n0: int = 45, m: int = 3, h0: float = 0.15,
                 strop: float = 0.7, n_dalsie: int = 20):
    if ev.zostava() < n0 + 40 or ev.dim > 6:
        return v1.strategia_f2(ev, rng)
    try:
        _f2(ev, rng, n0, m, h0, strop, n_dalsie)
    except _Koniec:
        pass


def _f2(ev, rng, n0, m, h0, strop, n_dalsie, rezerva=0.5):
    """Prieskum -> sonda m kandidátov -> dokončenie najlepšieho. Kandidát sa opustí,
    keď jeho konvexný model predpovedá minimum horšie než doteraz najlepšia hodnota
    (leží v povodí horšieho lokálneho minima). Zvyšok rozpočtu: ďalšie body prieskumu
    a ďalší kandidáti zo všetkých doteraz vyhodnotených bodov."""
    fun = _davka(ev)
    n = ev.dim
    sirka = float(np.mean(ev.sirka))
    PX = np.empty((0, n))                 # všetky body prieskumu
    Py = np.empty(0)
    pouzite: list[np.ndarray] = []        # štarty a konce lokálnych hľadaní

    def pridaj(pocet):
        nonlocal PX, Py
        X, y = fun(latinska_hyperkocka(rng, pocet, ev.lower, ev.upper))
        PX, Py = np.vstack([PX, X]), np.concatenate([Py, y])

    def kandidati(m_kand):
        d_min = sirka / max(1.0, len(Py) ** (1.0 / n))
        vyb = []
        for i in np.argsort(Py, kind="stable"):
            if all(np.linalg.norm(PX[i] - PX[j]) >= d_min for j in vyb) and \
                    all(np.linalg.norm(PX[i] - z) >= d_min for z in pouzite):
                vyb.append(int(i))
                if len(vyb) >= m_kand:
                    break
        return vyb

    def beznadejny(s):
        return s.predpoved > ev.best_y + rezerva

    def spracuj(indexy):
        stavy = [Newton(fun, PX[i], Py[i], ev.lower, ev.upper, h0, strop) for i in indexy]
        for i in indexy:
            pouzite.append(PX[i].copy())
        for s in stavy:                   # krátka sonda každého kandidáta
            s.krok()
        while True:                       # dokončovať od najlepšieho
            aktivne = [s for s in stavy if not s.hotovo and not beznadejny(s)]
            if not aktivne:
                break
            s = min(aktivne, key=lambda t: t.fx)
            zac = s.pouzite
            while not s.hotovo and s.pouzite - zac < 80:
                s.krok()
                if beznadejny(s):
                    break
            s.hotovo = True
            pouzite.append(s.x.copy())

    pridaj(n0)
    spracuj(kandidati(m))
    while ev.zostava() > 0:               # poistka zvyškom rozpočtu
        pridaj(min(n_dalsie, max(ev.zostava() // 2, 1)))
        spracuj(kandidati(3))


# ---------------------------------------------------------------------------
# f20
# ---------------------------------------------------------------------------
def strategia_f20(ev: Vyhodnocovac, rng, n_init: int = 50, h_hess: float = 0.1,
                  dno: float = 1e-3, h: float = 1e-7, hess_pokusy: int = 1,
                  predbeh: int = 400):
    """Prvý pokus: BFGS so štartovacou maticou z Hessovej matice (rýchla konvergencia).
    Ďalšie pokusy (poistka proti lokálnemu minimu): obyčajná BFGS z nového štartu –
    má inú, väčšiu oblasť príťažlivosti globálneho minima (experiment E52).
    Každé nové najlepšie minimum sa spresní centrálnymi diferenciami."""
    n = ev.dim
    cena_h = 2 * n + n * (n - 1) // 2
    if ev.zostava() < n_init + cena_h + 20 * (n + 3):
        return v1.strategia_f20(ev, rng)

    def bfgs(x0, f0, V0, hh=h, centralny=False, rozpocet=None):
        stav: dict = {}
        dovod = metody.bfgs_fd(ev, x0, f0=f0, h=hh, centralny=centralny, expanzia=not centralny,
                               parabola=True, V0=V0, stav=stav, rozpocet=rozpocet)
        return dovod, stav

    def pokus(s_hess):
        k = min(n_init, max(ev.zostava() // 10, 1))
        X, y = ev.hodnot(latinska_hyperkocka(rng, k, ev.lower, ev.upper))
        if y.size == 0:
            return None
        i = int(np.argmin(y))
        x0, f0 = X[i], float(y[i])
        V0 = None
        if s_hess and predbeh > 0:            # krátky úvod obyčajnou BFGS, až potom Hessova matica
            dovod, stav = bfgs(x0, f0, None, rozpocet=predbeh)
            if "x" not in stav or ev.zostava() <= 0:
                return None
            x0, f0 = stav["x"], stav["fx"]
        if s_hess and ev.zostava() >= cena_h + 10 * (n + 3):
            H = metody.hess_fd(ev, x0, f0, h_hess)
            if H is None:
                return None
            if np.all(np.isfinite(H)):
                w, Q = np.linalg.eigh(H)
                w = np.maximum(np.abs(w), max(dno * float(np.max(np.abs(w))), 1e-12))
                V0 = (Q / w) @ Q.T
        dovod, stav = bfgs(x0, f0, V0)
        _zaznam(ev, "bfgs", dovod=dovod, hess=V0 is not None)
        if dovod == "line_search" and V0 is not None and "x" in stav:
            # štartovacia matica nevyhovela – pokračovať obyčajnou BFGS z dosiahnutého bodu
            dovod, stav = bfgs(stav["x"], stav["fx"], None)
            _zaznam(ev, "bfgs_bez_H", dovod=dovod)
        return dovod, stav

    def spresni(stav):
        """Centrálne diferencie: odstráni chybu dopredných diferencií (rádu h * lambda_max)."""
        if "x" not in stav or ev.zostava() <= 2 * n + 2:
            return stav
        dovod, s2 = bfgs(stav["x"], stav["fx"], stav.get("V"), hh=1e-5, centralny=True,
                         rozpocet=2 * (2 * n + 3))
        _zaznam(ev, "spresnenie", dovod=dovod)
        return s2 if "x" in s2 else stav

    naj_f = math.inf
    cislo = 0
    while ev.zostava() > n + 2:
        cislo += 1
        vys = pokus(cislo <= hess_pokusy)
        if vys is None:
            return
        dovod, stav = vys
        if dovod == "rozpocet" or "x" not in stav:
            return
        if stav["fx"] < naj_f - 1e-9 * (1 + abs(stav["fx"])):
            stav = spresni(stav)              # spresňuje sa iba nové najlepšie minimum
            naj_f = stav["fx"]


# ---------------------------------------------------------------------------
# Polynóm v malom rozmere: preloženie metódou najmenších štvorcov a hľadanie
# jeho globálneho minima (bez vyhodnocovania účelovej funkcie).
# ---------------------------------------------------------------------------
def _exponenty(d: int, stupen: int) -> np.ndarray:
    """Všetky exponenty monómov v d premenných do daného stupňa (riadok = monóm)."""
    vys = []

    def rek(i, zvysok, akt):
        if i == d:
            vys.append(tuple(akt))
            return
        for e in range(zvysok + 1):
            rek(i + 1, zvysok - e, akt + [e])

    rek(0, stupen, [])
    return np.array(vys, dtype=int)


def _monomy(U, ex):
    """Matica hodnôt monómov: U (m, d), ex (p, d) -> (m, p)."""
    return np.prod(U[:, None, :] ** ex[None, :, :], axis=2)


class Polynom:
    """Polynóm v škálovaných súradniciach u = (x - stred) / polomer."""

    def __init__(self, ex, koef):
        self.ex, self.koef = ex, koef
        d = ex.shape[1]
        self.g_ex, self.g_k = [], []          # derivácie podľa u_j
        for j in range(d):
            e = ex.copy()
            k = koef * e[:, j]
            e[:, j] = np.maximum(e[:, j] - 1, 0)
            self.g_ex.append(e)
            self.g_k.append(k)

    def hodnota(self, U):
        return _monomy(np.atleast_2d(U), self.ex) @ self.koef

    def gradient(self, u):
        U = u[None, :]
        return np.array([(_monomy(U, e) @ k)[0] for e, k in zip(self.g_ex, self.g_k)])

    def hess(self, u):
        d = len(u)
        H = np.zeros((d, d))
        U = u[None, :]
        for j in range(d):
            for i in range(j, d):
                e = self.g_ex[j].copy()
                k = self.g_k[j] * e[:, i]
                e[:, i] = np.maximum(e[:, i] - 1, 0)
                H[i, j] = H[j, i] = (_monomy(U, e) @ k)[0]
        return H

    def minimum(self, rng, n_vzorka=4000, n_startov=24, max_iter=300):
        """Globálne minimum na kocke [-1, 1]^d: hustá vzorka + tlmený Newton z najlepších."""
        d = self.ex.shape[1]
        U = rng.uniform(-1, 1, size=(n_vzorka, d))
        y = self.hodnota(U)
        starty = []
        for i in np.argsort(y, kind="stable"):
            if all(np.linalg.norm(U[i] - s) > 0.05 for s in starty):
                starty.append(U[i])
                if len(starty) >= n_startov:
                    break
        naj_u, naj_f = None, math.inf
        for u in starty:
            u = u.copy()
            fu = float(self.hodnota(u)[0])
            for _ in range(max_iter):
                g = self.gradient(u)
                H = self.hess(u)
                w, Q = np.linalg.eigh(H)
                w = np.maximum(np.abs(w), max(1e-8 * float(np.max(np.abs(w))), 1e-300))
                krok = -Q @ ((Q.T @ g) / w)
                t, ok = 1.0, False
                for _ in range(40):
                    un = np.clip(u + t * krok, -1, 1)
                    fn = float(self.hodnota(un)[0])
                    if fn < fu:
                        ok = True
                        break
                    t *= 0.5
                if not ok:
                    break
                posun = float(np.linalg.norm(un - u))
                u, fu = un, fn
                if posun < 1e-14:
                    break
            if fu < naj_f:
                naj_u, naj_f = u, fu
        return naj_u, naj_f


def _preloz(U, y, ex):
    A = _monomy(U, ex)
    koef = np.linalg.lstsq(A, y, rcond=None)[0]
    return koef


# ---------------------------------------------------------------------------
# f2000
# ---------------------------------------------------------------------------
def _utes(E, k_min=2, k_max=80, pomer_min=3.0):
    """Počet silných premenných. Efekty slabých premenných tvoria po zoradení hladkú
    postupnosť (susedné pomery 1,0–1,2), silné sú oddelené skokom. Hranica je
    posledné miesto (medzi k_max najväčšími), kde pomer susedných efektov presiahne
    ``pomer_min``. Vráti (k, poradie) alebo (None, poradie), ak taký skok nie je."""
    poradie = np.argsort(-E, kind="stable")
    top = np.maximum(E[poradie[:k_max + 1]], 1e-300)
    pomer = top[:-1] / top[1:]
    kde = np.nonzero(pomer[k_min - 1:] >= pomer_min)[0]
    if kde.size == 0:
        return None, poradie
    return int(kde[-1]) + k_min, poradie


def _slabe_minimum(f0, fp, fm, f2p, h):
    """Minimum jednorozmerných funkcií phi(t) = alfa*exp(gama*t) + beta*t + c
    z hodnôt v t = -h, 0, h, 2h (všetko vektorovo). Vráti (t_min, zisk, ok);
    kde model nesedí, použije sa parabola cez -h, 0, h."""
    S0 = fp - 2 * f0 + fm
    S1 = f2p - 2 * fp + f0
    g = (fp - fm) / (2 * h)
    c = S0 / h ** 2
    t_par = np.where(c > 0, -g / np.where(c > 0, c, 1.0), 0.0)
    zisk_par = np.where(c > 0, 0.5 * g * g / np.where(c > 0, c, 1.0), 0.0)
    with np.errstate(all="ignore"):
        q = S1 / S0                              # = exp(gama*h)
        ok = (S0 > 0) & (S1 > 0) & np.isfinite(q) & (q > 0)
        lnq = np.log(np.where(ok, q, 1.0))
        ok &= np.abs(lnq) > 1e-4                 # gama -> 0: parabola je presnejšia
        gama = np.where(ok, lnq / h, 1.0)
        alfa = np.where(ok, S1 / np.where(ok, (q - 1) ** 2, 1.0), 1.0)
        beta = (fp - f0 - alfa * (q - 1)) / h
        arg = -beta / (alfa * gama)
        ok &= np.isfinite(arg) & (arg > 0)
        t = np.log(np.where(ok, arg, 1.0)) / gama
        zisk = alfa * (1 - np.exp(gama * t)) - beta * t      # phi(0) - phi(t)
        ok &= np.isfinite(t) & np.isfinite(zisk) & (zisk >= 0)
    return np.where(ok, t, t_par), np.where(ok, zisk, zisk_par), ok


def _zlozky(A):
    """Súvislé komponenty grafu s maticou susednosti A (bool)."""
    k = A.shape[0]
    comp = -np.ones(k, dtype=int)
    c = 0
    for s in range(k):
        if comp[s] >= 0:
            continue
        zasobnik = [s]
        comp[s] = c
        while zasobnik:
            u = zasobnik.pop()
            for v in np.nonzero(A[u] | A[:, u])[0]:
                if comp[v] < 0:
                    comp[v] = c
                    zasobnik.append(int(v))
        c += 1
    return [np.nonzero(comp == j)[0] for j in range(c)]


def strategia_f2000(ev: Vyhodnocovac, rng, h: float = 2.0, max_blok: int = 6,
                    n_lhs_na_rozmer: int = 8, strop: float = 1.0, h0: float = 0.2):
    n = ev.dim
    if ev.zostava() < 3 * n + 40 * 25 or n < 50:
        return v1.strategia_f2000(ev, rng)
    try:
        _f2000(ev, rng, h, max_blok, n_lhs_na_rozmer, strop, h0)
    except _Koniec:
        pass


def _f2000(ev, rng, h, max_blok, n_lhs_na_rozmer, strop, h0):
    fun = _davka(ev)
    n = ev.dim
    x0 = ev.stred.copy()
    vsetky = np.arange(n)

    def posun(idx, krok, zaklad):
        """Riadok i: zaklad s premennou idx[i] posunutou o krok[i]."""
        X = np.repeat(zaklad[None, :], len(idx), axis=0)
        X[np.arange(len(idx)), idx] += krok
        return X

    # 1) skríning: f(x0), f(x0 ± h e_i)
    _, y = fun(x0[None, :])
    f0 = float(y[0])
    _, fp = fun(posun(vsetky, h, x0))
    _, fm = fun(posun(vsetky, -h, x0))
    E = np.maximum(np.abs(fp - f0), np.abs(fm - f0))
    k, poradie = _utes(E)
    if k is None:                            # bez jasného útesu: prah ako v prvej verzii
        k = int(np.clip(np.sum(E > 1e-3 * E[poradie[0]]), 10, 40))
        jasne = False
    else:
        jasne = True
    S = np.sort(poradie[:k])
    slabe = np.setdiff1d(vsetky, S)

    # 2) slabé premenné: štvrtý bod a uzavretý vzorec
    _, f2p = fun(posun(slabe, 2 * h, x0))
    t, zisk, ok = _slabe_minimum(f0, fp[slabe], fm[slabe], f2p, h)
    if float(np.mean(ok)) < 0.5:
        # funkcia nemá očakávanú štruktúru (model nesedí na väčšinu premenných):
        # bezpečný návrat k jednoduchému lokálnemu hľadaniu z najlepšieho bodu
        _zaznam(ev, "bez_struktury", ok=float(np.mean(ok)))
        metody.es_1plus1(ev, rng, x0=ev.best_x, sigma0=0.05 * float(np.mean(ev.sirka)))
        return
    # premenná, na ktorú model slabých premenných nesedí, je podozrivá: môže to byť
    # silná premenná s malým efektom v strede oblasti -> preradiť medzi silné
    if 0 < int(np.sum(~ok)) <= 20:
        S = np.sort(np.concatenate([S, slabe[~ok]]))
        k = len(S)
        t, zisk, slabe = t[ok], zisk[ok], slabe[ok]
        ok = ok[ok]
    x1 = x0.copy()
    x1[slabe] = np.clip(x0[slabe] + t, ev.lower[slabe], ev.upper[slabe])
    xs, y = fun(x1[None, :])
    f1 = float(y[0])
    zaklad, fz = (xs[0], f1) if f1 <= f0 else (x0.copy(), f0)
    # (kontrola modelu: skutočný zisk f0 - f1 sa má rovnať súčtu predpovedaných ziskov;
    #  ak nesedí, na konci sa slabé premenné ešte spresnia – pozri krok 5)
    odchylka = abs((f0 - f1) - float(np.sum(zisk)))
    model_sedi = odchylka <= 1e-6 + 1e-4 * abs(float(np.sum(zisk)))
    _zaznam(ev, "slabe", k=int(k), jasne=jasne, odchylka=odchylka, ok=float(np.mean(ok)))

    # 3) bloky silných premenných: test interakcií dvojíc
    if jasne and k >= 2:
        iu = np.triu_indices(k, 1)
        X = np.repeat(x0[None, :], len(iu[0]), axis=0)
        X[np.arange(len(iu[0])), S[iu[0]]] += h
        X[np.arange(len(iu[0])), S[iu[1]]] += h
        _, fpp = fun(X)
        I = np.abs(fpp - fp[S[iu[0]]] - fp[S[iu[1]]] + f0)
        A = np.zeros((k, k), dtype=bool)
        A[iu] = I > max(1e-6 * float(I.max()), 1e-8 * (1.0 + abs(f0)))
        bloky = [S[c] for c in _zlozky(A)]
    else:
        bloky = [S]

    # 4) optimalizácia blokov
    stav = {"x": zaklad.copy(), "f": fz}

    def blok_fun(B):
        def fb(Xb):
            Xb = np.atleast_2d(Xb)
            P = np.repeat(stav["x"][None, :], Xb.shape[0], axis=0)
            P[:, B] = Xb
            Pe, yy = fun(P)
            return Pe[:, B], yy
        return fb

    def prijmi(B, xb, fb_):
        if fb_ < stav["f"]:
            stav["x"][B] = xb
            stav["f"] = float(fb_)

    def lokalne(B, start, f_start, max_vyh):
        """Lokálne hľadanie v bloku B zo štartu; ostatné premenné sú na stav['x']."""
        d = len(B)
        if d <= max_blok:
            nt = Newton(blok_fun(B), start, f_start, ev.lower[B], ev.upper[B], h0, strop)
            return nt.bez(max_vyhodnoteni=max_vyh)
        pod = _Pod(ev, B, stav["x"])
        dov = metody.bfgs_fd(pod, start, f0=f_start, rozpocet=max_vyh, h=1e-7,
                             centralny=False, expanzia=True, parabola=True)
        if ev.zostava() <= 0:
            raise _Koniec
        return pod.best_x if pod.best_x is not None else start, pod.best_y

    info = [{"B": B, "pokusy": 0, "isty": False, "xq": None} for B in bloky]

    def prvy_pokus(z):
        """Vzorka v bloku -> test, či je blok presný polynóm 4. stupňa.
        Polynóm: globálne minimum modelu (bez ďalších vyhodnotení) a krátke doladenie.
        Inak: kvadratický model (vyhladí zvlnenie) a lokálne hľadanie z jeho minima."""
        B = z["B"]
        d = len(B)
        fb = blok_fun(B)
        lo, hi = ev.lower[B], ev.upper[B]
        stred, polomer = 0.5 * (lo + hi), 0.5 * (hi - lo)
        z["pokusy"] += 1
        if d > max_blok:
            Xb, yb = fb(latinska_hyperkocka(rng, n_lhs_na_rozmer * d, lo, hi))
            i = int(np.argmin(yb))
            prijmi(B, *lokalne(B, Xb[i], float(yb[i]), 60 * d))
            return
        ex4 = _exponenty(d, 4)
        n_test = 8
        m = int(math.ceil(1.25 * len(ex4))) + n_test
        Xb, yb = fb(latinska_hyperkocka(rng, m, lo, hi))
        U = (Xb - stred) / polomer
        koef = _preloz(U[n_test:], yb[n_test:], ex4)
        chyba = float(np.max(np.abs(_monomy(U[:n_test], ex4) @ koef - yb[:n_test])))
        rozsah = float(np.ptp(yb))
        i = int(np.argmin(yb))
        prijmi(B, Xb[i], float(yb[i]))
        if chyba <= 1e-7 * max(rozsah, 1e-12):
            koef = _preloz(U, yb, ex4)                       # všetky body
            u, _ = Polynom(ex4, koef).minimum(rng)
            xe, ye = fb((stred + polomer * u)[None, :])
            prijmi(B, xe[0], float(ye[0]))
            z["isty"] = True
            nt = Newton(fb, stav["x"][B], stav["f"], lo, hi, 1e-3, 0.05)
            nt.bez(max_vyhodnoteni=3 * (2 * d + d * (d - 1) // 2 + 2), max_iter=3)
            prijmi(B, nt.x, nt.fx)
            return
        # zvlnená miska: minimum kvadratického modelu
        ex2 = _exponenty(d, 2)
        u, _ = Polynom(ex2, _preloz(U, yb, ex2)).minimum(rng, n_vzorka=500, n_startov=3)
        z["xq"] = stred + polomer * u
        xe, ye = fb(z["xq"][None, :])
        xb, fbv = lokalne(B, xe[0], float(ye[0]), 60 * d)
        prijmi(B, xb, fbv)

    def dalsi_pokus(z):
        B = z["B"]
        d = len(B)
        fb = blok_fun(B)
        lo, hi = ev.lower[B], ev.upper[B]
        z["pokusy"] += 1
        if z["xq"] is not None and z["pokusy"] % 2 == 0:
            # okolie minima kvadratického modelu (vzdialenosť rádu periódy zvlnenia)
            start = np.clip(z["xq"] + rng.normal(0.0, 1.0, d), lo, hi)
        else:
            start = np.clip(stav["x"][B] + rng.normal(0.0, 1.5, d), lo, hi)
        xe, ye = fb(start[None, :])
        xb, fbv = lokalne(B, xe[0], float(ye[0]), 60 * d)
        prijmi(B, xb, fbv)

    _zaznam(ev, "bloky", velkosti=[len(B) for B in bloky])
    for z in info:                            # prvé kolo: každý blok raz
        prvy_pokus(z)
    _zaznam(ev, "prve_kolo", polynomy=[bool(z["isty"]) for z in info])

    # spoločné doladenie všetkých silných premenných (poistka proti prehliadnutej väzbe)
    if len(bloky) > 1 and k <= 60:
        pod = _Pod(ev, S, stav["x"])
        metody.bfgs_fd(pod, stav["x"][S], f0=stav["f"], rozpocet=6 * (k + 4), h=1e-7,
                       centralny=False, expanzia=True, parabola=True)
        if pod.best_x is not None:
            prijmi(S, pod.best_x, pod.best_y)
        if ev.zostava() <= 0:
            raise _Koniec

    _zaznam(ev, "doladenie")
    # 5) ak uzavretý vzorec nesedel, spresniť slabé premenné parabolou okolo nového bodu
    if not model_sedi:
        _spresni_slabe(ev, fun, stav, slabe, 0.5)

    # 6) poistka: ďalšie pokusy v blokoch, kým je rozpočet
    neiste = [z for z in info if not z["isty"]] or info
    while True:
        for z in sorted(neiste, key=lambda q: q["pokusy"]):
            dalsi_pokus(z)


def _spresni_slabe(ev, fun, stav, slabe, h):
    x, fx = stav["x"].copy(), stav["f"]
    Xp = np.repeat(x[None, :], len(slabe), axis=0)
    Xp[np.arange(len(slabe)), slabe] += h
    Xm = np.repeat(x[None, :], len(slabe), axis=0)
    Xm[np.arange(len(slabe)), slabe] -= h
    Xpe, fp = fun(Xp)
    Xme, fm = fun(Xm)
    dp = Xpe[np.arange(len(slabe)), slabe] - x[slabe]
    dm = Xme[np.arange(len(slabe)), slabe] - x[slabe]
    ok = (dp > 0) & (dm < 0)
    with np.errstate(all="ignore"):
        # parabola cez (dm, fm), (0, fx), (dp, fp)
        a = ((fp - fx) / dp - (fm - fx) / dm) / (dp - dm)
        b = (fp - fx) / dp - a * dp
        t = np.where(ok & (a > 0), -b / (2 * a), 0.0)
    t = np.where(np.isfinite(t), t, 0.0)
    x2 = x.copy()
    x2[slabe] = np.clip(x[slabe] + t, ev.lower[slabe], ev.upper[slabe])
    xe, y = fun(x2[None, :])
    if y[0] < stav["f"]:
        stav["x"], stav["f"] = xe[0].copy(), float(y[0])


class _Pod:
    """Podpriestor premenných S okolo pevného bodu (rozhranie ako Vyhodnocovac)."""

    def __init__(self, ev, S, zaklad):
        self.ev = ev
        self.S = np.asarray(S, dtype=int)
        self.zaklad = np.asarray(zaklad, dtype=float).copy()
        self.dim = len(self.S)
        self.lower = ev.lower[self.S]
        self.upper = ev.upper[self.S]
        self.sirka = self.upper - self.lower
        self.stred = 0.5 * (self.lower + self.upper)
        self.best_x = None
        self.best_y = math.inf

    def zostava(self):
        return self.ev.zostava()

    @property
    def pouzite(self):
        return self.ev.pouzite

    def orez(self, X):
        return np.clip(np.array(X, dtype=float), self.lower, self.upper)

    def hodnot(self, X):
        X = self.orez(np.atleast_2d(X))
        P = np.repeat(self.zaklad[None, :], X.shape[0], axis=0)
        P[:, self.S] = X
        Pe, y = self.ev.hodnot(P)
        Xs = Pe[:, self.S]
        if y.size:
            i = int(np.argmin(y))
            if y[i] < self.best_y:
                self.best_y, self.best_x = float(y[i]), Xs[i].copy()
        return Xs, y

    def hodnot1(self, x):
        X, y = self.hodnot(np.asarray(x, dtype=float).reshape(1, -1))
        if y.size == 0:
            return None, None
        return X[0], float(y[0])
