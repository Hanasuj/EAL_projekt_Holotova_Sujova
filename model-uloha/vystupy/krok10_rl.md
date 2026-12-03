# Krok 10: Richardsonova–Lucyho iterácia

Otázka: kam sa medzi Tichonova a nezáporný model zaradí klasická RL iterácia a dá sa jej počet iterácií zvoliť bez pravdy?

| metóda | parameter | chyba jasu | bias | RMSE | RMSE pozadia |
|---|---|---|---|---|---|
| Tichonov, λ najlepšie pre jas | λ = 2.4e-02 | 6.5% | -0.8% | 22.8 | 8.6 |
| nezáporný, λ najlepšie pre jas | λ = 5.6e-03 | 4.3% | -1.8% | 16.7 | 2.6 |
| RL, najlepšie pre jas (podľa pravdy) | 155 iterácií | 5.3% | -3.4% | 17.8 | 2.7 |
| RL, najlepšie RMSE (podľa pravdy) | 125 iterácií | 5.3% | -3.7% | 17.7 | 2.8 |
| RL, zastavenie pri χ²/pixel ≤ 1 (bez pravdy) | 195 iterácií | 5.3% | -3.2% | 17.9 | 2.7 |
| RL, 3000 iterácií | 3000 iterácií | 7.3% | -3.7% | 41.8 | 6.7 |

RL má minimum chyby jasu pri 155 a minimum RMSE pri 125 iteráciách; ďalšie iterácie obraz zhoršujú (zosilnenie šumu), počet iterácií je teda regularizačný parameter.

Referenčné hodnoty Tichonova a nezáporného modelu sú z vlastného riešiča (aktívna množina, KKT skontrolované pri každom λ); majú sa zhodovať s krokmi 4 a 5 (CVXPY).
