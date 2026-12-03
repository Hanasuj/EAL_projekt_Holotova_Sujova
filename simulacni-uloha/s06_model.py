"""Náhradný model (gaussovský proces) pre úlohu S06.

Modul nepozná simulátor: pracuje len s nameranými hodnotami. Modeluje sa
logaritmus výťažku, lebo šum merania je multiplikatívny (v logaritme je
aditívny a má stálu veľkosť). Spoločná chyba dosky je v kovariancii ako
člen, ktorý majú spoločný jamky tej istej dosky.
"""

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.optimize import minimize

# Veľkosť šumu podľa textu zadania („rádovo 10 %“ jamka, „rádovo 8 %“ doska).
# Presné hodnoty pre jednotlivé enzýmy sú v simulátore a stratégia ich nepozná.
SUM_JAMKA = 0.10
SUM_DOSKA = 0.08
# Mŕtve zóny dávajú výťažok až 1e-47 µM; logaritmus by fit úplne ovládol.
# Namerané hodnoty sa preto zdola orežú na tento podiel doterajšieho maxima.
PODLAHA = 0.02
ELL_PRIOR = 0.4          # typická dĺžka korelácie v jednotkovej kocke
ELL_MEZE = (0.1, 3.0)
SF_MEZE = (0.2, 5.0)
MIN_BODOV_NA_LADENIE = 12


def na_jednotky(X, meze):
    """Recepty vo fyzikálnych jednotkách -> jednotková kocka [0, 1]^4."""
    meze = np.asarray(meze, float)
    return (np.asarray(X, float) - meze[:, 0]) / (meze[:, 1] - meze[:, 0])


def z_jednotiek(U, meze):
    """Jednotková kocka -> fyzikálne jednotky; orezané, aby zaokrúhľovanie
    nikdy nevyviedlo recept mimo medze."""
    meze = np.asarray(meze, float)
    X = meze[:, 0] + np.asarray(U, float) * (meze[:, 1] - meze[:, 0])
    return np.clip(X, meze[:, 0], meze[:, 1])


def log_vytazok(y):
    """Logaritmus nameraných hodnôt s podlahou (pozri PODLAHA)."""
    y = np.asarray(y, float)
    strop = max(float(np.max(y)), 1e-300)
    return np.log(np.maximum(y, PODLAHA * strop))


def _matern52(A, B, ell):
    d = (A[:, None, :] - B[None, :, :]) / ell
    s = np.sqrt(5.0 * np.sum(d * d, axis=-1))
    return (1.0 + s + s * s / 3.0) * np.exp(-s)


class GP:
    """Gaussovský proces s jadrom Matérn 5/2 (vlastná dĺžka pre každý faktor),
    konštantnou strednou hodnotou, šumom jamky a spoločným šumom dosky."""

    def __init__(self, U, z, dosky, hyper=None, ladit=True, stred=None):
        self.U = np.atleast_2d(np.asarray(U, float))
        self.z = np.asarray(z, float)
        self.dosky = np.asarray(dosky)
        n, d = self.U.shape
        self._sum = (SUM_JAMKA**2 * np.eye(n)
                     + SUM_DOSKA**2 * (self.dosky[:, None] == self.dosky[None, :]))
        if hyper is None:
            hyper = (np.full(d, ELL_PRIOR), float(np.clip(np.std(self.z), 0.3, 3.0)))
        self.ell, self.sf = np.asarray(hyper[0], float), float(hyper[1])
        if ladit and n >= MIN_BODOV_NA_LADENIE:
            self._nalad()
        self._faktorizuj(stred)

    @property
    def hyper(self):
        return self.ell.copy(), self.sf

    def _cholesky(self, ell, sf):
        K = sf**2 * _matern52(self.U, self.U, ell) + self._sum
        pridavok = 0.0
        for _ in range(6):
            try:
                return cho_factor(K + pridavok * np.eye(len(K)), lower=True)
            except LinAlgError:
                pridavok = 1e-8 if pridavok == 0.0 else pridavok * 100
        raise LinAlgError("kovariančná matica nie je kladne definitná")

    def _zaporna_verohodnost(self, theta):
        d = self.U.shape[1]
        ell, sf = np.exp(theta[:d]), np.exp(theta[d])
        try:
            L = self._cholesky(ell, sf)
        except LinAlgError:
            return 1e10
        jedn = np.ones(len(self.z))
        a1 = cho_solve(L, jedn)
        stred = (a1 @ self.z) / (a1 @ jedn)
        r = self.z - stred
        nll = 0.5 * r @ cho_solve(L, r) + np.sum(np.log(np.diag(L[0])))
        # slabý prior na dĺžky: pri 12–40 bodoch inak utekajú do krajností
        return nll + 0.5 * np.sum((theta[:d] - np.log(ELL_PRIOR)) ** 2)

    def _nalad(self):
        d = self.U.shape[1]
        meze = [tuple(np.log(ELL_MEZE))] * d + [tuple(np.log(SF_MEZE))]
        starty = [np.r_[np.log(self.ell), np.log(self.sf)],
                  np.r_[np.full(d, np.log(ELL_PRIOR)), np.log(max(np.std(self.z), 0.3))]]
        najlepsi = None
        for t0 in starty:
            t0 = np.clip(t0, [m[0] for m in meze], [m[1] for m in meze])
            vys = minimize(self._zaporna_verohodnost, t0, method="L-BFGS-B", bounds=meze,
                           options=dict(maxiter=40))
            if najlepsi is None or vys.fun < najlepsi.fun:
                najlepsi = vys
        self.ell, self.sf = np.exp(najlepsi.x[:d]), float(np.exp(najlepsi.x[d]))

    def _faktorizuj(self, stred=None):
        self._L = self._cholesky(self.ell, self.sf)
        if stred is None:
            jedn = np.ones(len(self.z))
            a1 = cho_solve(self._L, jedn)
            stred = (a1 @ self.z) / (a1 @ jedn)
        self.stred = float(stred)
        self._alfa = cho_solve(self._L, self.z - self.stred)

    def predpoved(self, Us):
        """Stredná hodnota a rozptyl hladkej časti (bez šumu jamky a dosky)."""
        Us = np.atleast_2d(np.asarray(Us, float))
        Ks = self.sf**2 * _matern52(Us, self.U, self.ell)
        mu = self.stred + Ks @ self._alfa
        var = self.sf**2 - np.sum(Ks * cho_solve(self._L, Ks.T).T, axis=1)
        return mu, np.maximum(var, 1e-12)

    def s_fantaziou(self, u, doska):
        """Model, ktorý predstiera, že bod ``u`` už bol zmeraný na doske
        ``doska`` a vyšla presne predpoveď. Stredná hodnota sa nemení, klesne
        len neistota v okolí – tak sa vyberá viac bodov do jednej dávky."""
        u = np.asarray(u, float)
        mu, _ = self.predpoved(u[None, :])
        return GP(np.vstack([self.U, u]), np.r_[self.z, mu[0]], np.r_[self.dosky, doska],
                  hyper=self.hyper, ladit=False, stred=self.stred)


def najlepsi_merany(gp):
    """Index zmeraného receptu s najvyššou predpoveďou hladkej časti
    (nie najvyššia nameraná hodnota: tá je sčasti len šťastie)."""
    mu, _ = gp.predpoved(gp.U)
    i = int(np.argmax(mu))
    return i, float(mu[i])


def spolocne_pravidlo(X, y, dosky, meze):
    """Spoločné pravidlo odporúčania pre ľubovoľnú metódu: model preložený
    všetkými jej meraniami vyberie recept a odhadne jeho výťažok."""
    X = np.atleast_2d(np.asarray(X, float))
    gp = GP(na_jednotky(X, meze), log_vytazok(y), dosky)
    i, mu = najlepsi_merany(gp)
    return X[i].copy(), float(np.exp(mu))
