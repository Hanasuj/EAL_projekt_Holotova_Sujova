# Krok 8: voľba λ bez pravdy

Cieľ diskrepancie (očakávaná veľkosť Poissonovho šumu) = Σy = 126837; pri pravde je ‖H·truth − (y−b)‖² = 131367 (smerodajná odchýlka tejto veličiny ≈ 3144).

## Zvolené λ a strata oproti orákulu (táto inštancia)

Strata = o koľko % je metrika horšia než pri najlepšom λ podľa tej istej metriky (orákulum).

| model | pravidlo | λ | RMSE | strata RMSE | RMSE pozadia | jas MAPE | strata jas | jas max |
|---|---|---|---|---|---|---|---|---|
| Tichonov | orákulum (rmse) | 4.22e-03 | 20.67 | +0 % | 11.52 | 10.0% | +53 % | 34.2% |
| Tichonov | orákulum (jas_mape) | 2.37e-02 | 22.76 | +10 % | 8.59 | 6.5% | +0 % | 25.0% |
| Tichonov | diskrepancia | 6.49e-03 | 20.79 | +1 % | 10.29 | 9.5% | +46 % | 31.7% |
| Tichonov | L-krivka | 7.50e-02 | 25.52 | +23 % | 8.80 | 10.0% | +53 % | 35.0% |
| Tichonov | GCV | 5.62e-03 | 20.71 | +0 % | 10.65 | 9.7% | +49 % | 32.6% |
| nezáporný | orákulum (rmse) | 1.78e-03 | 15.21 | +0 % | 3.00 | 4.4% | +2 % | 20.7% |
| nezáporný | orákulum (jas_mape) | 5.62e-03 | 16.69 | +10 % | 2.63 | 4.3% | +0 % | 20.0% |
| nezáporný | diskrepancia | 7.57e-04 | 16.03 | +5 % | 3.83 | 4.6% | +7 % | 21.9% |
| nezáporný | L-krivka | 7.50e-02 | 24.42 | +61 % | 6.15 | 12.1% | +182 % | 35.6% |
| nezáporný | GCV | 1.00e-03 | 15.51 | +2 % | 3.53 | 4.4% | +4 % | 21.5% |

Bisekcia diskrepancie pre nezáporný model (7 riešení CVXPY): λ=3.16e-03→128198, λ=5.62e-04→126637, λ=1.33e-03→127271, λ=8.66e-04→126926, λ=6.98e-04→126775, λ=7.77e-04→126849, λ=7.37e-04→126812

Efektívny počet parametrov tr A: Tichonov pri λ_d = 173, nezáporný pri λ_d ≈ 127 (z 4096 meraní, 2304 neznámych).

## Robustnosť: 10 nových realizácií šumu (Tichonov), 6 (nezáporný, hrubá mriežka 13 λ, OSQP)

| model | pravidlo | n | λ medián [min, max] | strata jas medián / max | strata RMSE medián / max |
|---|---|---|---|---|---|
| Tichonov | GCV | 10 | 3.7e-03 [2.4e-03, 5.6e-03] | +43 % / +112 % | +2 % / +10 % |
| Tichonov | L-krivka | 10 | 6.6e-02 [5.6e-02, 7.5e-02] | +56 % / +105 % | +16 % / +20 % |
| Tichonov | diskrepancia | 10 | 4.1e-02 [1.4e-02, 7.0e-02] | +8 % / +77 % | +11 % / +18 % |
| nezáporný | GCV | 6 | 4.4e-04 [3.2e-04, 1.8e-03] | +24 % / +46 % | +27 % / +48 % |
| nezáporný | L-krivka | 6 | 3.2e-02 [3.2e-02, 3.2e-02] | +69 % / +112 % | +29 % / +31 % |
| nezáporný | diskrepancia | 6 | 2.6e-02 [8.6e-03, 4.4e-02] | +54 % / +97 % | +21 % / +36 % |
