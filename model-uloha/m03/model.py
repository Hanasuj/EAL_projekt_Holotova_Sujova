"""Dopredný model M03: PSF, konvolučná matica H a diferenčná matica D.

Konvencie
---------
* Obraz x má tvar (n1, n2) = (48, 48), vektorizujeme ho po riadkoch
  (x.ravel(), C-poradie): index k = p * n2 + q.
* Meranie y má tvar (n1 + 2r, n2 + 2r) = (64, 64), rovnako po riadkoch.
* H je plná 2D konvolúcia s PSF: (H x)[i, j] = sum_{p,q} h[i - p, j - q] x[p, q],
  kde h je indexované od 0 do 2r. Pixel x[p, q] leží pod y[p + r, q + r].
"""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
from scipy.signal import convolve2d


def polomer_psf(sigma: float) -> int:
    """r = ceil(3 sigma)."""
    return math.ceil(3 * sigma)


def gauss_psf(sigma: float, r: int | None = None) -> np.ndarray:
    """Gaussovská PSF orezaná na (2r+1) x (2r+1) a normovaná na súčet 1."""
    if r is None:
        r = polomer_psf(sigma)
    u = np.arange(-r, r + 1)
    g = np.exp(-(u**2) / (2 * sigma**2))
    h = np.outer(g, g)  # gauss je separovateľný: h(u, v) = g(u) g(v)
    return h / h.sum()


def konvolucia_plna(x: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """Referenčná (maticovo nezávislá) plná konvolúcia, slúži na kontrolu H."""
    return convolve2d(x, psf, mode="full")


def konvolucna_matica(tvar_x: tuple[int, int], psf: np.ndarray) -> sp.csr_matrix:
    """Riedka matica H (m x n), ktorá robí plnú 2D konvolúciu s psf.

    Stĺpec k = p*n2 + q obsahuje PSF posunutú tak, aby jej stred ležal
    na y[p + r, q + r]; teda obraz jedného svietiaceho pixelu.
    """
    n1, n2 = tvar_x
    k1, k2 = psf.shape
    m1, m2 = n1 + k1 - 1, n2 + k2 - 1

    p, q = np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")
    u, v = np.meshgrid(np.arange(k1), np.arange(k2), indexing="ij")
    # pre každú dvojicu (pixel x, prvok PSF) jeden nenulový prvok matice
    riadky = (p.ravel()[:, None] + u.ravel()[None, :]) * m2 + (
        q.ravel()[:, None] + v.ravel()[None, :]
    )
    stlpce = np.repeat(np.arange(n1 * n2), k1 * k2).reshape(n1 * n2, k1 * k2)
    hodnoty = np.broadcast_to(psf.ravel()[None, :], riadky.shape)
    H = sp.coo_matrix(
        (hodnoty.ravel(), (riadky.ravel(), stlpce.ravel())), shape=(m1 * m2, n1 * n2)
    )
    return H.tocsr()


def diferencna_matica(tvar_x: tuple[int, int]) -> sp.csr_matrix:
    """D = [Dv; Dh]: prvé diferencie medzi susednými pixelmi vo vnútri obrazu.

    Dv: x[p+1, q] - x[p, q]   ((n1-1)*n2 riadkov)
    Dh: x[p, q+1] - x[p, q]   (n1*(n2-1) riadkov)
    Na okraji obrazu sa diferencie nepočítajú (žiadne predpoklady o okolí);
    ||D x||^2 je potom súčet štvorcov všetkých skokov medzi susedmi.
    """
    n1, n2 = tvar_x

    def d1(n: int) -> sp.csr_matrix:
        return sp.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))

    Dv = sp.kron(d1(n1), sp.identity(n2))
    Dh = sp.kron(sp.identity(n1), d1(n2))
    return sp.vstack([Dv, Dh]).tocsr()


def dopredny_model(x: np.ndarray, H: sp.spmatrix, bg: float, tvar_y: tuple[int, int]) -> np.ndarray:
    """Stredná hodnota merania: mu = H x + b (tvar y)."""
    return (H @ x.ravel()).reshape(tvar_y) + bg


def statistiky_rezidui(y: np.ndarray, mu: np.ndarray) -> dict[str, float]:
    """Porovnanie merania so strednou hodnotou mu pri Poissonovom šume.

    Ak model sedí, normované rezíduá z = (y - mu)/sqrt(mu) majú priemer ≈ 0
    a rozptyl ≈ 1; chi2/m ≈ 1.
    """
    r = y - mu
    z = r / np.sqrt(mu)
    m = y.size
    return {
        "priemer_reziduí": float(r.mean()),
        "priemer_z": float(z.mean()),
        "rozptyl_z": float(z.var()),
        "chi2_na_pixel": float((z**2).sum() / m),
        "sd_chi2_na_pixel": float(math.sqrt(2 / m)),
        "suma_r2": float((r**2).sum()),
        "suma_mu": float(mu.sum()),
    }
