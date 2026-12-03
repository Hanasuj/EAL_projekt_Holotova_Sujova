# M03: súhrn behu `reseni.py`

Režim: s cache riešení CVXPY; celkový čas 49 s.

## Prostredie

| balík | verzia |
|---|---|
| python | 3.10.20 |
| numpy | 2.2.6 |
| scipy | 1.15.3 |
| cvxpy | 1.7.5 |
| clarabel | 0.11.1 |
| osqp | 1.1.3 |
| pandas | 2.3.3 |
| matplotlib | 3.10.9 |

## Časy krokov

| krok | čas [s] |
|---|---|
| 1 prehľad dát | 0.7 |
| 2 dopredný model | 5.1 |
| 3 Tichonov a orez | 10.8 |
| 4 metriky | 2.4 |
| 5 nezáporný model | 1.5 |
| 6 porovnanie | 1.7 |
| 7 kontrola optimality | 13.8 |
| 8 voľba λ | 9.8 |
| 9 experiment s pozadím | 3.3 |

## Kľúčové čísla

| model | λ* (jas) | chyba jasu jadier pri λ* | λ* (RMSE) | RMSE pri λ* |
|---|---|---|---|---|
| Tichonov | 2.37e-02 | 6.5 % | 4.22e-03 | 20.67 |
| nezáporný | 5.62e-03 | 4.3 % | 1.78e-03 | 15.21 |

- Kontrola optimality (krok 7): najväčšia relatívna duálna medzera Clarabel 6e-09, OSQP 3e-12, lsq_linear 5e-07; orez má cieľ vyšší o 0.1 % až 526 % (nie je optimum).
- Voľba λ bez pravdy (krok 8): nezáporný model + GCV → λ = 1.00e-03, chyba jasu 4.4 %.
- Robustnosť (krok 8, 6 realizácií): medián chyby jasu 5.0 % (orákulum 4.5 %).
- Pozadie ako neznáma (krok 9): b̂ = 19.74 (pravé 20), chyba jasu 4.8 %.

## Kontrola výstupov

Všetkých 40 očakávaných výstupov existuje.
