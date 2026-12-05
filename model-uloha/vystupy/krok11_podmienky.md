# Krok 11: kedy nezápornosť pomáha menej

Mediány z 5 realizácií šumu na podmienku; oba modely pri svojom najlepšom λ pre jas (pre RMSE pri najlepšom λ pre RMSE). Prínos je medián pomeru chýb Tichonov / nezáporný (viac ako 1 znamená, že nezáporný model je lepší).

| podmienka | jas Tichonov | jas nezáporný | prínos v jase | nezáporný lepší (z 5) | RMSE Tichonov | RMSE nezáporný | prínos v RMSE | λ* Tichonov | λ* nezáporný |
|---|---|---|---|---|---|---|---|---|---|
| zadanie (σ = 2,5, b = 20) | 6.4% | 4.6% | 1.51× | 5 | 21.9 | 17.5 | 1.25× | 1.8e-02 | 3.2e-03 |
| b = 0 | 5.4% | 3.0% | 1.78× | 5 | 20.0 | 16.3 | 1.23× | 1.8e-02 | 1.8e-03 |
| b = 100 | 8.9% | 7.1% | 1.26× | 4 | 24.2 | 19.7 | 1.23× | 3.2e-02 | 1.8e-03 |
| b = 500 | 14.1% | 16.0% | 0.97× | 1 | 28.4 | 24.5 | 1.16× | 3.2e-02 | 1.8e-02 |
| σ = 1,5 | 4.2% | 3.1% | 1.44× | 5 | 14.6 | 12.0 | 1.20× | 5.6e-02 | 1.8e-03 |
| σ = 3,5 | 9.0% | 9.7% | 0.97× | 2 | 27.9 | 22.3 | 1.24× | 3.2e-03 | 1.0e-03 |
| expozícia × 0,1 | 31.2% | 26.3% | 0.93× | 2 | 33.7 | 32.1 | 1.05× | 1.8e-01 | 1.8e-02 |
| expozícia × 10 | 4.7% | 1.2% | 4.06× | 5 | 17.1 | 12.6 | 1.35× | 1.8e-02 | 5.6e-04 |
