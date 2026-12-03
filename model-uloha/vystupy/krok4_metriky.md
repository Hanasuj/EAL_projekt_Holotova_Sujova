# Krok 4: metriky kvality proti pravde

Metriky (menej = lepšie; `jas_pozadia` a `jas_bias` majú znamienko, sú len popisné a λ* sa pre ne nehľadá):

- `rmse`: RMSE celého obrazu [fotóny/px]
- `rmse_jadra`: RMSE v maskách jadier [fotóny/px]
- `rmse_pozadie`: RMSE na pozadí [fotóny/px]
- `jas_pozadia`: Σx na pozadí [fotóny] (pravda: 76)
- `jas_mape`: jas jadier: priemer |rel. chyby|
- `jas_max`: jas jadier: max |rel. chyby|
- `jas_bias`: jas jadier: priemerná rel. chyba (bias)

Hlavná metrika: jas_mape (integrovaný jas jadra je úmerný množstvu DNA).

## Orákulové λ* pre každú metriku

| metrika | λ* Tichonov | hodnota | λ* orez | hodnota |
|---|---|---|---|---|
| rmse | 4.22e-03 | 20.67 | 3.16e-03 | 19.33 |
| rmse_jadra | 2.37e-03 | 29.07 | 2.37e-03 | 28.95 |
| rmse_pozadie | 3.16e-02 | 8.52 | 1.33e-02 | 6.05 |
| jas_mape | 2.37e-02 | 6.5% | 2.37e-02 | 6.5% |
| jas_max | 1.78e-02 | 23.2% | 1.78e-02 | 23.2% |

## Všetky metriky pri λ* podľa RMSE a podľa hlavnej metriky

| model | voľba | λ | rmse | rmse_jadra | rmse_pozadie | jas_pozadia | jas_mape | jas_max | jas_bias |
|---|---|---|---|---|---|---|---|---|---|
| Tichonov | podľa rmse | 4.22e-03 | 20.67 | 29.56 | 11.52 | -2468 | 10.0% | 34.2% | +5.8% |
| Tichonov | podľa jas_mape | 2.37e-02 | 22.76 | 34.52 | 8.59 | -830 | 6.5% | 25.0% | -0.8% |
| orez | podľa rmse | 3.16e-03 | 19.33 | 29.12 | 7.79 | 5647 | 10.5% | 35.5% | +7.3% |
| orez | podľa jas_mape | 2.37e-02 | 22.30 | 34.52 | 6.28 | 4119 | 6.5% | 25.0% | -0.8% |

## Jasy jadier pri λ* podľa jas_mape

| jadro | pravda | # px masky | Tichonov (λ=2.4e-02) | orez (λ=2.4e-02) |
|---|---|---|---|---|
| 1 | 1526 | 26 | 1358 (-11.0%) | 1358 (-11.0%) |
| 2 | 3142 | 42 | 3197 (+1.7%) | 3197 (+1.7%) |
| 3 | 2039 | 57 | 2150 (+5.5%) | 2150 (+5.5%) |
| 4 | 6867 | 94 | 7079 (+3.1%) | 7082 (+3.1%) |
| 5 | 1065 | 26 | 1083 (+1.7%) | 1083 (+1.7%) |
| 6 | 2096 | 46 | 1857 (-11.4%) | 1857 (-11.4%) |
| 7 | 2006 | 45 | 2137 (+6.5%) | 2137 (+6.5%) |
| 8 | 726 | 24 | 726 (+0.0%) | 726 (+0.0%) |
| 9 | 2105 | 46 | 2114 (+0.4%) | 2114 (+0.4%) |
| 10 | 2216 | 55 | 2318 (+4.6%) | 2318 (+4.6%) |
| 11 | 2360 | 54 | 2310 (-2.2%) | 2310 (-2.2%) |
| 12 | 4018 | 84 | 4133 (+2.9%) | 4133 (+2.9%) |
| 13 | 1956 | 57 | 2106 (+7.7%) | 2106 (+7.7%) |
| 14 | 6558 | 128 | 6764 (+3.1%) | 6764 (+3.1%) |
| 15 | 855 | 24 | 689 (-19.4%) | 693 (-19.0%) |
| 16 | 3902 | 66 | 3962 (+1.5%) | 3962 (+1.5%) |
| 17 | 552 | 12 | 550 (-0.4%) | 550 (-0.4%) |
| 18 | 402 | 16 | 465 (+15.7%) | 465 (+15.7%) |
| 19 | 479 | 14 | 359 (-25.0%) | 359 (-25.0%) |
