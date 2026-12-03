# Krok 3: Tichonovova dekonvolúcia a orez

Mriežka: 57 hodnôt λ od 1e-05 do 1e+02 (logaritmicky).
Súčet pravdy = 44948 fotónov, Σ(y − b) = 44917.

| λ | ‖Hx−(y−b)‖² | ‖Dx‖² | # záp. px | záp. hmota | z toho na pozadí | min x | Σx | Σ orez | RMSE Tich. | RMSE orez |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.00e-05 | 118602 | 121466839 | 1059 | 139033 | 63% | -644.3 | 44847 | 183880 | 174.01 | 125.55 |
| 3.16e-05 | 119994 | 38639896 | 1001 | 75238 | 67% | -346.2 | 44838 | 120076 | 101.12 | 75.44 |
| 1.00e-03 | 124020 | 2109974 | 850 | 13101 | 91% | -80.6 | 44801 | 57901 | 24.53 | 21.42 |
| 4.22e-03 | 126019 | 1094605 | 807 | 7773 | 97% | -38.6 | 44729 | 52502 | 20.67 | 19.41 |
| 1.00e-01 | 144196 | 347993 | 717 | 3404 | 100% | -17.5 | 44249 | 47653 | 26.29 | 26.10 |
| 3.16e+00 | 334563 | 38488 | 89 | 88 | 100% | -2.4 | 44113 | 44200 | 35.96 | 35.96 |
| 1.00e+02 | 720041 | 410 | 0 | -0 | nan% | 13.8 | 44090 | 44090 | 41.55 | 41.55 |

Predbežne najlepšie λ podľa RMSE (len náhľad, metriky v kroku 4): λ ≈ 4.22e-03.

## Kde ležia záporné fotóny pri λ ≈ 4.22e-03

Záporná hmota 7773 fotónov v 807 pixeloch (z 2304); kladná hmota 52502. Pás 3 px pri okraji výrezu nesie 21% zápornej hmoty pri 23% plochy.

| vzdialenosť od masky jadra | # pixelov | záporná hmota | podiel | na pixel |
|---|---|---|---|---|
| v maske jadra | 916 | 207 | 3% | 0.23 |
| 1 px | 444 | 2251 | 29% | 5.07 |
| 2 px | 283 | 2345 | 30% | 8.29 |
| 3 px | 221 | 1525 | 20% | 6.90 |
| 4–5 px | 356 | 1167 | 15% | 3.28 |
| 6–8 px | 84 | 278 | 4% | 3.31 |
| > 8 px | 0 | 0 | 0% | 0.00 |

Orez pridá k obrazu 7773 fotónov: Σ orez = 52502 oproti Σ pravda = 44948.
Pôvodný cieľ pri λ ≈ 4.22e-03: Tichonov 130635, orez 160100 (+22.6%).
