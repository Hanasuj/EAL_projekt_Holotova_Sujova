# Krok 5: nezáporný model (CVXPY, Clarabel)

33 hodnôt λ od 1e-04 do 1e+00; čas riešenia: medián 21.5 s, spolu 11.8 min (časy z behu, ktorý riešenie vypočítal, nie z cache).
Všetky statusy: optimal; najmenšia hodnota x: 3.3e-09.

| λ | čas [s] | iterácie | cieľ (solver) | cieľ (prepočet) | ‖Hx−(y−b)‖² | podiel nulových px | Σx | RMSE | jas MAPE |
|---|---|---|---|---|---|---|---|---|---|
| 1.00e-04 | 25.9 | 15 | 126430.4 | 126430.4 | 125826 | 76% | 45298 | 27.87 | 6.2% |
| 1.00e-03 | 22.3 | 13 | 128979.3 | 128979.3 | 127034 | 65% | 45299 | 15.51 | 4.4% |
| 1.78e-03 | 23.1 | 13 | 130324.3 | 130324.3 | 127536 | 63% | 45307 | 15.21 | 4.4% |
| 5.62e-03 | 22.5 | 13 | 135138.5 | 135138.5 | 129147 | 58% | 45334 | 16.69 | 4.3% |
| 1.00e-01 | 19.3 | 11 | 184039.6 | 184039.6 | 148855 | 39% | 45463 | 25.38 | 14.4% |
| 1.00e+00 | 16.8 | 10 | 329919.2 | 329919.2 | 234409 | 13% | 44821 | 32.74 | 35.4% |

## Orákulové λ* (predbežné porovnanie s Tichonovom; podrobne v kroku 6)

| metrika | λ* Tichonov | hodnota | λ* nezáporný | hodnota |
|---|---|---|---|---|
| rmse | 4.22e-03 | 20.67 | 1.78e-03 | 15.21 |
| rmse_jadra | 2.37e-03 | 29.07 | 1.78e-03 | 23.84 |
| rmse_pozadie | 3.16e-02 | 8.52 | 4.22e-03 | 2.62 |
| jas_mape | 2.37e-02 | 6.5% | 5.62e-03 | 4.3% |
| jas_max | 1.78e-02 | 23.2% | 4.22e-03 | 19.9% |
