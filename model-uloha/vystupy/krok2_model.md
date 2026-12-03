# Krok 2: dopredný model

- PSF: 17×17, súčet = 1.000000000000, stred = 0.0255
- H: 4096×2304, nenulových prvkov 665856 (7.06%)
- súčty stĺpcov H: min 1.000000000000, max 1.000000000000 (zachovanie fotónov)
- max |H·truth − convolve2d(truth)| = 9.95e-14
- D: 4512×2304 (vertikálne + horizontálne diferencie), ||D·truth||² = 2769622
- singulárne čísla H: max 0.9777, min 2.38e-08, podmienenosť 4.11e+07

## Rezíduá y − (H·truth + b), normované z = (y − μ)/√μ

Pri správnom modeli má byť priemer ≈ 0, rozptyl z ≈ 1 a χ²/pixel ≈ 1 ± 0.022.

| model | priemer rezíduí | rozptyl z | χ²/pixel |
|---|---|---|---|
| správny model (sigma 2,5; posun 0) | -0.008 | 1.028 | 1.028 |
| posun o 1 px (zlé indexovanie) | -0.008 | 1.338 | 1.338 |
| sigma 2,0 (zlá PSF) | -0.008 | 1.296 | 1.302 |
| sigma 3,0 (zlá PSF) | -0.008 | 1.160 | 1.161 |

Očakávaná veľkosť šumu Σμ = 126868, nameraná Σr² = 131367, odhad z dát Σy = 126837.
