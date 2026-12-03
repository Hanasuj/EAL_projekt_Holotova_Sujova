# Krok 7: nezávislá kontrola optimality

Všetky porušenia KKT sú relatívne: k mierke gradientu s = ‖2Hᵀ(y−b)‖∞ (prípustnosť k max x).
Aktívny pixel: x ≤ 10⁻⁶·max x. proj_grad = ‖x − max(x − ∇f/L, 0)‖∞·L/s nezávisí od tejto hranice.

## 1. Všetkých 33 riešení Clarabel

- prípustnosť (x ≥ 0): max porušenie 0.0e+00
- stacionarita na voľných pixeloch: max 1.2e-03
- duálna prípustnosť na aktívnych pixeloch: max porušenie 0.0e+00
- komplementarita: max 7.9e-09
- projektovaný gradient: max 1.7e-04
- cieľ solvera vs. vlastný prepočet: max relatívny rozdiel 0.0e+00
- duálna medzera f(x̂) − q(μ): max relatívna 9.9e-09 (absolútne max 2.4e-03)

## 2. Iné solvery, orez a Tichonov pri vybraných λ

f_best = najmenší cieľ z troch solverov. Duálna medzera je certifikát: f(x) − p* ≤ medzera.

| λ | riešenie | cieľ f | f − f_best | max\|x − x_Clarabel\| | prípustnosť | stacionarita | duálna | komplementarita | proj_grad | duálna medzera (rel) | čas [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.00e-04 | Clarabel | 126430.4180 | +5.91e-04 | 0.0e+00 | 0.0e+00 | 1.9e-05 | 0.0e+00 | 4.1e-10 | 1.2e-05 | 6.4e-09 | 25.9 |
| 1.00e-04 | OSQP | 126430.4174 | +0.00e+00 | 1.2e-01 | 0.0e+00 | 7.6e-13 | 0.0e+00 | 4.9e-13 | 7.6e-13 | 2.6e-12 | 6.5 |
| 1.00e-04 | lsq_linear | 126430.4181 | +6.87e-04 | 3.3e-01 | 0.0e+00 | 2.1e-05 | 0.0e+00 | 1.1e-06 | 1.6e-05 | 4.7e-07 | 40.5 |
| 1.00e-04 | orez | 791621.3402 | +6.65e+05 | 1.9e+02 | 0.0e+00 | 4.1e-01 | 0.0e+00 | 2.1e-01 | 4.1e-01 | 3.1e+00 |  |
| 1.00e-04 | Tichonov (bez obmedzení) | 122634.7749 | -3.80e+03 | 2.0e+02 | 4.4e-01 | 1.4e-15 | 1.2e-15 | 7.4e-16 | 3.1e+00 | – |  |
| 1.78e-03 | Clarabel | 130324.3499 | +9.17e-05 | 0.0e+00 | 0.0e+00 | 3.3e-05 | 0.0e+00 | 3.3e-10 | 1.2e-05 | 1.1e-09 | 23.1 |
| 1.78e-03 | OSQP | 130324.3498 | +0.00e+00 | 1.6e-02 | 0.0e+00 | 2.6e-16 | 0.0e+00 | 1.1e-16 | 2.5e-16 | 9.7e-15 | 3.5 |
| 1.78e-03 | lsq_linear | 130324.3499 | +7.32e-06 | 1.1e-02 | 0.0e+00 | 1.2e-05 | 0.0e+00 | 1.1e-08 | 8.7e-06 | 1.8e-10 | 8.1 |
| 1.78e-03 | orez | 178412.3661 | +4.81e+04 | 5.5e+01 | 0.0e+00 | 1.1e-01 | 0.0e+00 | 4.7e-02 | 1.1e-01 | 1.9e+00 |  |
| 1.78e-03 | Tichonov (bez obmedzení) | 127525.0102 | -2.80e+03 | 6.4e+01 | 2.6e-01 | 1.3e-15 | 9.7e-16 | 6.7e-16 | 1.0e+00 | – |  |
| 5.62e-03 | Clarabel | 135138.5125 | +1.23e-04 | 0.0e+00 | 0.0e+00 | 3.8e-05 | 0.0e+00 | 4.4e-10 | 1.4e-05 | 1.7e-09 | 22.5 |
| 5.62e-03 | OSQP | 135138.5124 | +0.00e+00 | 1.3e-02 | 0.0e+00 | 2.2e-16 | 0.0e+00 | 1.4e-16 | 2.3e-16 | 1.5e-14 | 2.4 |
| 5.62e-03 | lsq_linear | 135138.5124 | +3.56e-08 | 1.3e-02 | 0.0e+00 | 3.9e-10 | 0.0e+00 | 7.1e-12 | 9.0e-07 | 3.2e-12 | 12.1 |
| 5.62e-03 | orez | 157362.8172 | +2.22e+04 | 3.2e+01 | 0.0e+00 | 7.8e-02 | 0.0e+00 | 3.5e-02 | 7.8e-02 | 1.4e+00 |  |
| 5.62e-03 | Tichonov (bez obmedzení) | 132092.5233 | -3.05e+03 | 3.3e+01 | 1.6e-01 | 1.0e-15 | 6.6e-16 | 9.4e-16 | 5.3e-01 | – |  |
| 1.00e-01 | Clarabel | 184039.6255 | +5.02e-04 | 0.0e+00 | 0.0e+00 | 4.4e-04 | 0.0e+00 | 4.5e-09 | 8.6e-05 | 5.3e-09 | 19.3 |
| 1.00e-01 | OSQP | 184039.6250 | +0.00e+00 | 8.0e-03 | 0.0e+00 | 4.2e-16 | 0.0e+00 | 4.1e-16 | 8.0e-16 | 7.9e-15 | 3.3 |
| 1.00e-01 | lsq_linear | 184039.6250 | +3.06e-09 | 8.0e-03 | 0.0e+00 | 1.6e-09 | 0.0e+00 | 1.5e-13 | 7.0e-09 | 5.1e-13 | 8.1 |
| 1.00e-01 | orez | 187499.8002 | +3.46e+03 | 8.9e+00 | 0.0e+00 | 4.3e-02 | 2.0e-03 | 1.5e-02 | 4.3e-02 | 3.9e-01 |  |
| 1.00e-01 | Tichonov (bez obmedzení) | 178995.5020 | -5.04e+03 | 1.8e+01 | 1.2e-01 | 1.3e-15 | 4.7e-16 | 1.0e-15 | 5.0e-01 | – |  |
| 1.00e+00 | Clarabel | 329919.1945 | +1.01e-04 | 0.0e+00 | 0.0e+00 | 3.3e-04 | 0.0e+00 | 3.7e-09 | 1.5e-04 | 1.4e-09 | 16.8 |
| 1.00e+00 | OSQP | 329919.1944 | +0.00e+00 | 2.6e-03 | 0.0e+00 | 7.5e-16 | 0.0e+00 | 6.1e-16 | 5.0e-16 | 1.4e-15 | 3.5 |
| 1.00e+00 | lsq_linear | 329919.1944 | +5.70e-08 | 2.5e-03 | 0.0e+00 | 2.9e-12 | 0.0e+00 | 5.2e-12 | 7.7e-06 | 2.5e-13 | 7.4 |
| 1.00e+00 | orez | 330334.4516 | +4.15e+02 | 1.8e+00 | 0.0e+00 | 9.3e-02 | 9.3e-02 | 5.5e-03 | 9.3e-02 | 4.6e-02 |  |
| 1.00e+00 | Tichonov (bez obmedzení) | 326770.2794 | -3.15e+03 | 7.9e+00 | 8.1e-02 | 3.9e-15 | 4.7e-16 | 3.0e-15 | 1.1e+00 | – |  |

## 3. Je optimom aj orezané riešenie?

Nie. Pri vybraných λ je cieľ orezu vyšší o 0.1% až 526% než optimum, stacionarita je porušená až o 40.9% mierky gradientu (Clarabel ≤ 1e-03, OSQP ≈ 1e−12) a relatívna duálna medzera je 0.05 až 3.1 (optimum ≤ 1e−8).
