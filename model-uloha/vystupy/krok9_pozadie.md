# Krok 9: vlastný experiment – pozadie odhadnuté vedľa

Otázka: ako sa zmení integrovaný jas jadier, keď je pozadie odhadnuté o ±5 % alebo ±10 % vedľa (b̂ = 18, 19, 21, 22 namiesto 20)? Je nezáporný model citlivejší alebo odolnejší ako Tichonov? Pomôže, keď pozadie urobíme neznámou modelu?

λ pevné, najlepšie podľa jasu jadier: Tichonov 2.37e-02, nezáporný 5.62e-03. Chyba b o 1 foton/px znamená 4096 fotónov v celom meraní, čo je 9.1% celkového signálu.

| model | b̂ | chyba b | Σx | RMSE | RMSE pozadia | Σx na pozadí | jas MAPE | jas bias | jas max |
|---|---|---|---|---|---|---|---|---|---|
| Tichonov | 18 | -10 % | 50400 | 22.92 | 9.37 | 2463 | 10.2% | +8.3% | 38.8% |
| orez | 18 | -10 % | 53996 | 22.60 | 7.97 | 6055 | 10.1% | +8.3% | 38.8% |
| nezáporný | 18 | -10 % | 50842 | 18.08 | 5.53 | 2984 | 9.3% | +9.0% | 30.6% |
| Tichonov | 19 | -5 % | 47463 | 22.77 | 8.82 | 816 | 8.2% | +3.8% | 27.3% |
| orez | 19 | -5 % | 51641 | 22.39 | 7.04 | 4989 | 8.2% | +3.8% | 27.3% |
| nezáporný | 19 | -5 % | 47971 | 17.29 | 3.91 | 1690 | 6.4% | +3.8% | 17.5% |
| Tichonov | 20 | +0 % | 44527 | 22.76 | 8.59 | -830 | 6.5% | -0.8% | 25.0% |
| orez | 20 | +0 % | 49482 | 22.30 | 6.28 | 4119 | 6.5% | -0.8% | 25.0% |
| nezáporný | 20 | +0 % | 45334 | 16.69 | 2.63 | 788 | 4.3% | -1.8% | 20.0% |
| Tichonov | 21 | +5 % | 41590 | 22.91 | 8.71 | -2477 | 7.5% | -5.3% | 37.3% |
| orez | 21 | +5 % | 47515 | 22.33 | 5.68 | 3436 | 7.4% | -5.3% | 37.3% |
| nezáporný | 21 | +5 % | 42960 | 16.37 | 1.89 | 351 | 8.1% | -8.1% | 31.5% |
| Tichonov | 22 | +10 % | 38654 | 23.20 | 9.15 | -4123 | 10.1% | -9.9% | 49.5% |
| orez | 22 | +10 % | 45715 | 22.46 | 5.22 | 2907 | 10.0% | -9.8% | 48.8% |
| nezáporný | 22 | +10 % | 40751 | 16.49 | 1.54 | 177 | 14.7% | -14.7% | 44.2% |
| Tichonov, b neznáma | odhad 20.34 | – | 43539 | 22.80 | 8.59 | -1384 | 6.6% | -2.3% | 29.1% |
| nezáporný, b neznáma | odhad 19.74 | – | 45985 | 16.83 | 2.91 | 959 | 4.8% | -0.3% | 17.0% |

## Linearita Tichonova (teória vs. výpočet)

Tichonov je lineárny v dátach: x(b̂) = x(b) − (b̂ − b)·u, u = (HᵀH + λDᵀD)⁻¹Hᵀ1. Priemer u v jadrách = 1.408, na pozadí = 1.186, Σu = 2937.
Predikovaná zmena biasu jasu: -4.54% na +1 foton/px chyby b; vypočítaná: b̂ = 22 → -9.07%, b̂ = 18 → +9.07% (predikcia ±9.07%).

## Asymetria nezáporného modelu

Zmena biasu jasu oproti b̂ = 20: nezáporný b̂ = 18 → +10.8%, b̂ = 22 → -12.9%; Tichonov ±9.1%.
Plocha masiek jadier: 916 px z 2304.
