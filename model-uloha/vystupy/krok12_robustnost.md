# Krok 12: robustnosť pravidiel voľby λ

20 nových realizácií Poissonovho šumu z tej istej pravdy, mriežka 19 hodnôt λ od 3.2e-05 do 1e+00. Strata je relatívne zhoršenie oproti najlepšiemu λ tej istej realizácie. Pri RL je v stĺpci λ počet iterácií a strata je oproti najlepšiemu počtu iterácií.

| model | pravidlo | medián λ | rozptyl log₁₀λ | medián chyby jasu | strata jasu, medián | strata jasu, max | strata RMSE, medián | strata RMSE, max |
|---|---|---|---|---|---|---|---|---|
| RL | χ²/pixel ≤ 1 | 5.0e+01 | 0.18 | 9.0% | +62% | +204% | +4% | +21% |
| Tichonov | orákulum (jas) | 1.8e-02 | 0.16 | 6.2% | +0% | +0% | +4% | +11% |
| Tichonov | pevné λ (podľa pravdy) | 1.8e-02 | 0.00 | 6.3% | +0% | +16% | – | – |
| Tichonov | diskrepancia | 3.2e-02 | 0.17 | 7.0% | +7% | +59% | +10% | +16% |
| Tichonov | GCV × diskrepancia | 1.0e-02 | 0.13 | 6.8% | +9% | +44% | +1% | +5% |
| Tichonov | GCV | 3.2e-03 | 0.15 | 8.5% | +36% | +105% | +2% | +16% |
| Tichonov | L-krivka | 5.6e-02 | 0.00 | 9.0% | +41% | +66% | +15% | +19% |
| nezáporný | orákulum (jas) | 3.2e-03 | 0.26 | 4.7% | +0% | +0% | +0% | +9% |
| nezáporný | pevné λ (podľa pravdy) | 3.2e-03 | 0.00 | 4.7% | +0% | +16% | – | – |
| nezáporný | GCV × diskrepancia | 3.2e-03 | 0.30 | 4.9% | +3% | +16% | +2% | +22% |
| nezáporný | GCV | 7.8e-04 | 0.48 | 5.1% | +14% | +84% | +16% | +170% |
| nezáporný | diskrepancia | 1.8e-02 | 0.27 | 6.2% | +34% | +125% | +18% | +40% |
| nezáporný | L-krivka | 5.6e-02 | 0.00 | 10.7% | +132% | +194% | +37% | +46% |

Pevné λ je zvolené podľa pravdy (najlepší medián cez realizácie); je to horný odhad toho, čo dosiahne jedno λ skalibrované vopred pre daný mikroskop, nie pravidlo bez pravdy.
