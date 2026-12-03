# Tabuľky úlohy S06 (generuje reseni.py – README sa plní odtiaľto)

## Referenčné optimum pre každý enzým

| enzým | pH | teplota | substrát | doba | optimum µM | max hustej vzorky µM | rozdiel dvoch štartov | substrát analyticky √(Km·Ki) | východiskový recept % optima |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 6.49 | 32.7 | 8.94 | 120.0 | 393.7 | 377.4 | 2.5e-14 | 8.94 | 39.1 |
| 1 | 6.44 | 34.7 | 8.54 | 120.0 | 329.8 | 324.6 | 3.8e-13 | 8.54 | 33.3 |
| 2 | 6.43 | 31.6 | 7.4 | 120.0 | 373.1 | 361.6 | 1.6e-14 | 7.4 | 37.1 |
| 3 | 6.32 | 32.7 | 11.9 | 120.0 | 417.9 | 410.6 | 6.1e-14 | 11.9 | 34.3 |
| 4 | 6.21 | 34.0 | 8.95 | 120.0 | 477.0 | 466.1 | 8.6e-14 | 8.95 | 30.5 |
| 5 | 6.33 | 33.0 | 12.4 | 120.0 | 459.8 | 453.0 | 1.1e-13 | 12.4 | 38.7 |
| 6 | 6.45 | 33.8 | 9.18 | 120.0 | 498.7 | 487.3 | 9.0e-14 | 9.18 | 37.5 |
| 7 | 6.34 | 32.0 | 7.71 | 120.0 | 435.3 | 423.9 | 1.7e-13 | 7.71 | 39.7 |
| 8 | 6.35 | 33.8 | 17.5 | 120.0 | 438.7 | 431.4 | 9.2e-14 | 17.5 | 37.2 |
| 9 | 6.27 | 34.9 | 9.63 | 120.0 | 527.6 | 516.9 | 2.1e-14 | 9.63 | 32.7 |

## Ladenie na enzýmoch 1–3 (dávky, seedy 100–109)

| metóda | nastavenie | medián výťažku % optima | medián |chyby čísla| % | zvolené |
|---|---|---|---|---|
| ES | sigma0=0.15, mu=2 | 63.3 | 4.2 |  |
| ES | sigma0=0.15, mu=3 | 61.5 | 4.2 |  |
| ES | sigma0=0.25, mu=2 | 68.7 | 4.2 | áno |
| ES | sigma0=0.25, mu=3 | 59.3 | 4.2 |  |
| ES | sigma0=0.35, mu=2 | 60.7 | 4.2 |  |
| ES | sigma0=0.35, mu=3 | 55.2 | 4.2 |  |
| bayes | kappa=0.5, repliky=0 | 73.9 | 5.92 |  |
| bayes | kappa=0.5, repliky=2 | 73.9 | 4.23 |  |
| bayes | kappa=0.5, repliky=4 | 74.2 | 4.86 |  |
| bayes | kappa=0.5, repliky=8 | 67.4 | 3.65 |  |
| bayes | kappa=1.0, repliky=0 | 85.7 | 6.25 |  |
| bayes | kappa=1.0, repliky=2 | 81.4 | 5.15 |  |
| bayes | kappa=1.0, repliky=4 | 83.4 | 5.48 |  |
| bayes | kappa=1.0, repliky=8 | 78.2 | 4.95 |  |
| bayes | kappa=2.0, repliky=0 | 88.7 | 6.47 | áno |
| bayes | kappa=2.0, repliky=2 | 88.1 | 7.71 |  |
| bayes | kappa=2.0, repliky=4 | 86.2 | 10.3 |  |
| bayes | kappa=2.0, repliky=8 | 82.0 | 5.57 |  |

## Porovnanie metód na enzýme 0 (% najlepšieho možného výťažku)

| metóda | režim | behov | bez porušení | A: medián | A: Q1 | A: Q3 | B: medián | B: Q1 | B: Q3 |
|---|---|---|---|---|---|---|---|---|---|
| OFAT | postupne | 50 | 50 | 52.7 | 50.5 | 53.8 | 53.5 | 47.8 | 53.8 |
| OFAT | davky | 50 | 50 | 52.0 | 49.9 | 53.8 | 52.0 | 49.0 | 53.8 |
| náhodné | postupne | 50 | 50 | 59.1 | 53.3 | 74.5 | 59.6 | 53.3 | 74.5 |
| náhodné | davky | 50 | 50 | 62.4 | 52.9 | 74.5 | 62.4 | 53.4 | 74.5 |
| ES (μ,8) | postupne | 50 | 50 | 57.9 | 52.3 | 66.5 | 64.8 | 56.2 | 71.7 |
| ES (μ,8) | davky | 50 | 50 | 61.4 | 52.0 | 71.1 | 64.7 | 56.3 | 73.2 |
| bayes. opt. | postupne | 50 | 50 | 94.2 | 90.8 | 96.2 | 94.2 | 90.8 | 96.2 |
| bayes. opt. | davky | 50 | 50 | 89.6 | 82.7 | 94.1 | 89.6 | 82.7 | 94.1 |

A = vlastné pravidlo odporúčania metódy, B = spoločné pravidlo (model nad meraniami metódy).

## Cena prechodu na dávky (rozdiel mediánov, percentuálne body)

| metóda | postupne % optima | dávky % optima | dávky − postupne (A) | dávky − postupne (B) |
|---|---|---|---|---|
| OFAT | 52.7 | 52.0 | -0.728 | -1.47 |
| náhodné | 59.1 | 62.4 | 3.26 | 2.75 |
| ES (μ,8) | 57.9 | 61.4 | 3.44 | -0.112 |
| bayes. opt. | 94.2 | 89.6 | -4.57 | -4.57 |

## Hlásené číslo voči skutočnému výťažku (enzým 0)

| metóda | režim | odhad | medián chyby % | Q1 % | Q3 % | medián |chyby| % |
|---|---|---|---|---|---|---|
| OFAT | postupne | vlastný odhad metódy | 0.253 | -3 | 3.25 | 3.24 |
| OFAT | postupne | víťazná jamka | 24.6 | 17.7 | 34.0 | 22.0 |
| OFAT | postupne | model (spoločné pravidlo) | 5.44 | 0.862 | 11.2 | 5.52 |
| OFAT | davky | vlastný odhad metódy | -0.449 | -5.44 | 6.98 | 6.65 |
| OFAT | davky | víťazná jamka | 19.0 | 13.0 | 25.6 | 17.4 |
| OFAT | davky | model (spoločné pravidlo) | 4.02 | -1.2 | 9.31 | 5.82 |
| náhodné | postupne | vlastný odhad metódy | 3.33 | -3.39 | 14.4 | 7.02 |
| náhodné | postupne | víťazná jamka | 3.33 | -3.39 | 14.4 | 7.02 |
| náhodné | postupne | model (spoločné pravidlo) | 1.28 | -5.3 | 10.6 | 8.02 |
| náhodné | davky | vlastný odhad metódy | -0.00715 | -5.17 | 9.27 | 7.26 |
| náhodné | davky | víťazná jamka | -0.00715 | -5.17 | 9.27 | 7.26 |
| náhodné | davky | model (spoločné pravidlo) | -2.73 | -8.13 | 5.39 | 7.33 |
| ES (μ,8) | postupne | vlastný odhad metódy | 0.253 | -3 | 3.25 | 3.24 |
| ES (μ,8) | postupne | víťazná jamka | 20.1 | 12.5 | 28.0 | 18.5 |
| ES (μ,8) | postupne | model (spoločné pravidlo) | 4.1 | 0.912 | 10.4 | 5.31 |
| ES (μ,8) | davky | vlastný odhad metódy | -0.449 | -5.44 | 6.98 | 6.65 |
| ES (μ,8) | davky | víťazná jamka | 17.3 | 8.51 | 23.8 | 16.2 |
| ES (μ,8) | davky | model (spoločné pravidlo) | 0.976 | -4.1 | 9.28 | 6.31 |
| bayes. opt. | postupne | vlastný odhad metódy | 2.88 | 0.146 | 6.57 | 2.91 |
| bayes. opt. | postupne | víťazná jamka | 24.3 | 17.8 | 31.8 | 21.8 |
| bayes. opt. | postupne | model (spoločné pravidlo) | 2.88 | 0.146 | 6.57 | 2.91 |
| bayes. opt. | davky | vlastný odhad metódy | 4.19 | -0.343 | 11.3 | 5.34 |
| bayes. opt. | davky | víťazná jamka | 17.4 | 11.1 | 26.4 | 16.0 |
| bayes. opt. | davky | model (spoločné pravidlo) | 4.19 | -0.343 | 11.3 | 5.34 |

## OFAT vo všetkých poradiach (enzým 0, dávky)

| poradie | teplota pred dobou | bez šumu % optima | medián % optima | Q1 | Q3 |
|---|---|---|---|---|---|
| pH → doba → teplota → substrat | nie | 92.9 | 85.2 | 78.8 | 90.0 |
| pH → substrat → doba → teplota | nie | 92.9 | 82.7 | 78.4 | 88.1 |
| pH → doba → substrat → teplota | nie | 92.9 | 82.0 | 78.8 | 88.1 |
| substrat → pH → doba → teplota | nie | 92.9 | 81.4 | 78.3 | 88.1 |
| substrat → doba → pH → teplota | nie | 88.1 | 81.4 | 75.2 | 87.1 |
| substrat → doba → teplota → pH | nie | 88.1 | 81.4 | 72.9 | 88.1 |
| doba → pH → teplota → substrat | nie | 88.1 | 81.4 | 74.4 | 85.2 |
| doba → teplota → pH → substrat | nie | 88.1 | 81.4 | 70.8 | 86.7 |
| doba → substrat → teplota → pH | nie | 88.1 | 81.4 | 72.6 | 85.2 |
| doba → teplota → substrat → pH | nie | 88.1 | 79.5 | 72.6 | 85.2 |
| doba → substrat → pH → teplota | nie | 88.1 | 78.5 | 73.2 | 83.4 |
| doba → pH → substrat → teplota | nie | 88.1 | 77.3 | 72.4 | 85.2 |
| teplota → pH → substrat → doba | áno | 53.8 | 53.7 | 51.7 | 77.6 |
| teplota → substrat → doba → pH | áno | 53.8 | 53.5 | 51.7 | 81.1 |
| teplota → doba → pH → substrat | áno | 53.8 | 53.5 | 50.4 | 78.7 |
| teplota → doba → substrat → pH | áno | 53.8 | 53.5 | 51.2 | 79.8 |
| teplota → pH → doba → substrat | áno | 53.8 | 53.5 | 50.7 | 78.7 |
| teplota → substrat → pH → doba | áno | 53.8 | 53.5 | 51.7 | 67.9 |
| pH → teplota → doba → substrat | áno | 53.8 | 52.8 | 49.0 | 53.5 |
| pH → substrat → teplota → doba | áno | 53.8 | 52.4 | 51.7 | 53.8 |
| substrat → teplota → pH → doba | áno | 53.8 | 52.0 | 50.5 | 53.7 |
| pH → teplota → substrat → doba | áno | 53.8 | 52.0 | 49.9 | 53.8 |
| substrat → pH → teplota → doba | áno | 53.8 | 52.0 | 50.5 | 53.5 |
| substrat → teplota → doba → pH | áno | 53.8 | 52.0 | 49.4 | 53.5 |
| pH → teplota → substrat → doba, potom znova pH (variant) | áno | – | 51.9 | 49.4 | 53.5 |

## OFAT: zhrnutie podľa poradia teploty a doby

| skupina | poradí | medián mediánov % optima | min | max |
|---|---|---|---|---|
| teplota pred dobou | 12 | 53.1 | 52.0 | 53.7 |
| doba pred teplotou | 12 | 81.4 | 77.3 | 85.2 |

## Ostatné enzýmy (dávky, medián % optima cez 10 seedov)

| enzým | úloha | OFAT bez šumu | OFAT | náhodné | ES (μ,8) | bayes. opt. | najlepšia |
|---|---|---|---|---|---|---|---|
| 1 | ladiaci | 64.6 | 63.1 | 57.3 | 53.2 | 90.3 | bayes. opt. |
| 2 | ladiaci | 49.1 | 58.4 | 59.3 | 52.2 | 89.6 | bayes. opt. |
| 3 | ladiaci | 48.7 | 48.2 | 56.9 | 63.9 | 87.6 | bayes. opt. |
| 4 | nevidený | 65.9 | 62.4 | 64.2 | 57.2 | 91.3 | bayes. opt. |
| 5 | nevidený | 53.7 | 53.7 | 68.1 | 64.6 | 88.9 | bayes. opt. |
| 6 | nevidený | 60.0 | 60.0 | 65.9 | 60.6 | 91.8 | bayes. opt. |
| 7 | nevidený | 50.6 | 50.6 | 67.8 | 63.1 | 92.2 | bayes. opt. |
| 8 | nevidený | 60.1 | 58.7 | 56.1 | 58.3 | 92.9 | bayes. opt. |
| 9 | nevidený | 58.8 | 63.1 | 66.5 | 62.5 | 89.3 | bayes. opt. |

## Vlastný experiment: opakovania kandidáta na poslednej doske (bayes, dávky, enzým 0)

| opakovaní | výťažok medián % optima | Q1 | Q3 | medián chyby čísla % | medián |chyby| % | Q1 | Q3 |
|---|---|---|---|---|---|---|---|
| 0 | 89.6 | 82.7 | 94.1 | 4.19 | 5.34 | 2.23 | 10.7 |
| 2 | 90.9 | 84.5 | 95.0 | 4.17 | 5.73 | 2.61 | 11.8 |
| 4 | 91.5 | 81.2 | 96.1 | 3.89 | 7.21 | 3.16 | 10.9 |
| 8 | 87.3 | 75.8 | 92.4 | 2.42 | 4.74 | 2.32 | 9.7 |

## Iný rozpočet (dávky, enzým 0, medián % optima cez 20 seedov)

| jamiek | dosiek | OFAT | náhodné | ES (μ,8) | bayes. opt. |
|---|---|---|---|---|---|
| 24 | 3 | 43.3 | 51.3 | 43.8 | 76.8 |
| 40 | 5 | 50.5 | 63.5 | 60.7 | 91.5 |
| 80 | 10 | 50.5 | 74.3 | 79.2 | 96.3 |

## Uložené riešenie

Metóda bayes/davky, seed 14: recept pH 6.38, 32.2 °C, 13.2 mM, 119 min; hlásený výťažok 368 µM, skutočný 378 µM (96 % optima).
