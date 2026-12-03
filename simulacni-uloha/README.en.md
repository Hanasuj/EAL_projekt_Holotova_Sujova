# Simulation task S06 – Enzyme on five plates

*English copy of [README.md](README.md) (Slovak is the primary version).*

Run: `uv run python simulacni-uloha/reseni.py` (about 2 minutes; writes everything to `simulacni-uloha/vystupy/`, the selected solution to `vystupy/reseni.json`). Checks: `uv run pytest simulacni-uloha`.

Every number in this README is copied from `vystupy/tabulky.md`, which `reseni.py` generates. Two consecutive runs produce an identical file.

## Summary

- **The lab technician's procedure (OFAT) reaches a median of 52 % of the best possible yield**, less than random search (62 %). The cause is the single strong interaction in the landscape, temperature × time, and the order in which OFAT tunes them.
- **Bayesian optimisation reaches 90 % in batches** (quartiles 83–94 %) and is the best method on all ten enzymes.
- **Switching to batches of eight cost Bayesian optimisation about 4.6 percentage points**; for the other methods the difference is within the spread.
- **The measured value of the winning well overstates the true yield by 17–25 %** for methods that converge. The model-based estimate has a median error of +4 % and a typical deviation of about 5 %.

## Task and variables

| Factor | Range | Unit |
|---|---|---|
| pH | 5 – 9 | – |
| temperature | 20 – 70 | °C |
| substrate | 0.5 – 50 | mM |
| incubation time | 5 – 120 | min |

- **Goal:** as much product (µM) as possible at the end of incubation. The score is the true (noise-free) yield of the recommended recipe as a share of the best possible.
- **Budget:** 40 wells. The base task measures one well at a time; the new requirement uses five plates of eight wells, proposed without knowing the results of the same plate.
- **Output:** one recipe and an estimate of its yield.
- **Noise:** multiplicative; each well about 10 %, the whole plate jointly about 8 %. Every call to `lab.zmer` is a new plate, so in the base task every measurement also carries its own plate error (about 12.8 % in total).
- **Encoding:** strategies work in the unit box [0, 1]⁴ (linear scaling). After conversion back, the recipe is clipped to the bounds, so the constraints hold by construction; no penalty is needed.
- **Template convention:** the objective is minimised, so the objective function is −measured yield.

## Methods and settings

All four methods come from the course list and all run in both modes with the same budget.

| Method | How it searches | Recommendation | Reported number |
|---|---|---|---|
| OFAT | factor by factor from the default recipe, 8 equally spaced values, best one kept (32 wells) | the final recipe | geometric mean of 8 replicates of the final recipe |
| Random search | 40 uniformly random recipes | the well with the highest value | the value of that well |
| Evolution strategy (μ, 8) | one generation = one plate, 4 generations from the default recipe, step shrinks ×0.8 | mean of the selected offspring | geometric mean of 8 replicates of the mean |
| Bayesian optimisation | Gaussian process on log-yield, UCB acquisition | the measured recipe with the highest model prediction | the model prediction |

Details of the main method (`s06_model.py`, `s06_strategie.py`):

- **Log-yield.** The noise is multiplicative; in the logarithm it is additive and equally large everywhere. A fifth of the space yields under 1 µM (minimum about 10⁻⁴⁷), so values are floored at 2 % of the current maximum before taking the logarithm.
- **Plate error in the model.** Covariance = smooth Matérn 5/2 kernel with its own length-scale per factor + well noise + shared noise for wells on the same plate. Only the smooth part is predicted.
- **Noise levels** are fixed from the assignment text (10 % and 8 %), not from the simulator's parameters.
- **First plate:** the default recipe and 7 Latin hypercube points.
- **Batch of eight points:** after a point is chosen, the model pretends its prediction was observed; uncertainty nearby drops and the next point lands elsewhere.
- **Libraries:** `scipy.linalg`, `scipy.optimize` (likelihood), `scipy.stats.qmc`; the evolution strategy and OFAT are written in NumPy.

### Tuning the settings (enzymes 1–3)

Settings are chosen only on enzymes 1–3 (batches, seeds 100–109) by rules fixed in advance; results are reported on enzyme 0 and on enzymes 4–9, which the tuning never saw.

- **Evolution strategy:** highest median yield → initial step 0.25, μ = 2 (68.7 %; the other settings 55–63 %).
- **Bayesian optimisation:** among settings losing at most 2 percentage points against the best, the one with the smallest error of the reported number → kappa = 2.0 and 0 replicates (88.7 %, error 6.5 %).
- The chosen kappa is on the upper edge of the grid; we did not extend the grid after tuning.
- The full tuning table is in `vystupy/ladenie.csv`.

## Results

### Comparison of methods (enzyme 0, 50 seeds, % of the best possible yield)

Table A uses each method's own recommendation rule. Table B gives every method the same rule (a model fitted to its 40 measurements picks the recipe), so differences in B come only from where the method measured.

| Method | Mode | A: median | A: Q1 – Q3 | B: median | B: Q1 – Q3 |
|---|---|---|---|---|---|
| OFAT | sequential | 52.7 | 50.5 – 53.8 | 53.5 | 47.8 – 53.8 |
| OFAT | batches | 52.0 | 49.9 – 53.8 | 52.0 | 49.0 – 53.8 |
| Random | sequential | 59.1 | 53.3 – 74.5 | 59.6 | 53.3 – 74.5 |
| Random | batches | 62.4 | 52.9 – 74.5 | 62.4 | 53.4 – 74.5 |
| ES (μ, 8) | sequential | 57.9 | 52.3 – 66.5 | 64.8 | 56.2 – 71.7 |
| ES (μ, 8) | batches | 61.4 | 52.0 – 71.1 | 64.7 | 56.3 – 73.2 |
| Bayesian opt. | sequential | 94.2 | 90.8 – 96.2 | 94.2 | 90.8 – 96.2 |
| Bayesian opt. | batches | 89.6 | 82.7 – 94.1 | 89.6 | 82.7 – 94.1 |

All 400 runs kept to the budget, the mode and the bounds. The default recipe alone gives 39.1 %.

![Comparison of methods](vystupy/porovnanie.png)

![Convergence](vystupy/konvergencia.png)

The convergence plot shows the highest true yield among the recipes measured so far, not the highest measured value (which also rises by luck). Figure labels are in Slovak.

### Cost of switching to batches

| Method | Sequential | Batches | Difference (A) | Difference (B) |
|---|---|---|---|---|
| OFAT | 52.7 | 52.0 | −0.7 | −1.5 |
| Random | 59.1 | 62.4 | +3.3 | +2.8 |
| ES (μ, 8) | 57.9 | 61.4 | +3.4 | −0.1 |
| Bayesian opt. | 94.2 | 89.6 | −4.6 | −4.6 |

### Reported number against the true yield (batches)

| Method | Estimate | Median error | Q1 – Q3 | Median \|error\| |
|---|---|---|---|---|
| OFAT | 8 replicates | −0.4 % | −5.4 – +7.0 % | 6.7 % |
| OFAT | winning well | +19.0 % | +13.0 – +25.6 % | 17.4 % |
| Random | winning well | 0.0 % | −5.2 – +9.3 % | 7.3 % |
| ES (μ, 8) | 8 replicates | −0.4 % | −5.4 – +7.0 % | 6.7 % |
| ES (μ, 8) | winning well | +17.3 % | +8.5 – +23.8 % | 16.2 % |
| Bayesian opt. | model | +4.2 % | −0.3 – +11.3 % | 5.3 % |
| Bayesian opt. | winning well | +17.4 % | +11.1 – +26.4 % | 16.0 % |

![Error of the reported number](vystupy/odhady.png)

In sequential mode the estimate from 8 replicates has a typical error of 3.2 % (each replicate is its own plate) and the Bayesian model 2.9 %. OFAT and ES have identical numbers in batches: the lab's noise depends only on the sequence of calls, and both methods measure their replicates on the fifth plate, so they receive the same noise multipliers.

### OFAT in all 24 orders (batches)

| Group of orders | Count | Median | Range of medians | Without noise |
|---|---|---|---|---|
| temperature before time | 12 | 53.1 % | 52.0 – 53.7 % | 53.8 % |
| time before temperature | 12 | 81.4 % | 77.3 – 85.2 % | 88.1 – 92.9 % |

The order from the assignment (pH → temperature → substrate → time) gives 52.0 %. A second pH sweep in place of the replicates does not help (51.9 %). All orders are in `vystupy/ofat_poradie.csv`.

![OFAT in the temperature × time landscape](vystupy/ofat_mapa.png)

### Other enzymes (batches, 10 seeds, median % of optimum)

| Enzyme | Role | OFAT | Random | ES (μ, 8) | Bayesian opt. |
|---|---|---|---|---|---|
| 1 | tuning | 63.1 | 57.3 | 53.2 | 90.3 |
| 2 | tuning | 58.4 | 59.3 | 52.2 | 89.6 |
| 3 | tuning | 48.2 | 56.9 | 63.9 | 87.6 |
| 4 | unseen | 62.4 | 64.2 | 57.2 | 91.3 |
| 5 | unseen | 53.7 | 68.1 | 64.6 | 88.9 |
| 6 | unseen | 60.0 | 65.9 | 60.6 | 91.8 |
| 7 | unseen | 50.6 | 67.8 | 63.1 | 92.2 |
| 8 | unseen | 58.7 | 56.1 | 58.3 | 92.9 |
| 9 | unseen | 63.1 | 66.5 | 62.5 | 89.3 |

### Own experiment: is it worth sacrificing wells for verification?

Question: how many wells of the last plate should the main method spend on replicates of the candidate (fixed before that plate is measured)? Enzyme 0, batches, 50 seeds.

| Replicates | Yield (median, Q1 – Q3) | Median error of the number | Median \|error\| |
|---|---|---|---|
| 0 | 89.6 % (82.7 – 94.1) | +4.2 % | 5.3 % |
| 2 | 90.9 % (84.5 – 95.0) | +4.2 % | 5.7 % |
| 4 | 91.5 % (81.2 – 96.1) | +3.9 % | 7.2 % |
| 8 | 87.3 % (75.8 – 92.4) | +2.4 % | 4.7 % |

![Replicates](vystupy/repliky.png)

Conclusion: 0 to 4 replicates are indistinguishable in yield and do not sharpen the number. A full plate of replicates lowers the error of the number by about half a percentage point and halves its overestimate, but costs about 2 percentage points of yield. Replicates on one plate cannot remove its shared 8 % error, which is why they help so little; the model already uses all 40 wells. Tuning on enzymes 1–3 chose 0 replicates and enzyme 0 does not contradict that choice.

### Different budget (batches, enzyme 0, 20 seeds)

| Wells | Plates | OFAT | Random | ES (μ, 8) | Bayesian opt. |
|---|---|---|---|---|---|
| 24 | 3 | 43.3 | 51.3 | 43.8 | 76.8 |
| 40 | 5 | 50.5 | 63.5 | 60.7 | 91.5 |
| 80 | 10 | 50.5 | 74.3 | 79.2 | 96.3 |

The 40-well row differs slightly from the main table because it uses 20 seeds, not 50. The ranking of methods does not change except for the evolution strategy, which overtakes random search at 80 wells. OFAT gains nothing from a larger budget (the extra wells are only replicates) and with 24 wells it never reaches the fourth factor.

## Interpretation

### The yield landscape

The best recipe for enzyme 0 is pH 6.49, 32.7 °C, 8.94 mM, 120 min (393.7 µM). The landscape has a single peak, large dead zones (almost zero yield above 50 °C and above pH 8) and one strong interaction: **the longer the incubation, the lower the best temperature**, because a warm enzyme is fast but denatures quickly. For 30 minutes the best temperature is about 40 °C, for 120 minutes 33 °C. Substrate is almost independent of the other factors and matters little above 5 mM.

### Why OFAT does badly

The technician tunes temperature at 30 minutes and picks 41 °C. At that temperature the enzyme dies within an hour, so extending the time no longer helps and the procedure ends on the wrong side of the ridge (54 % without noise). Had she tuned time before temperature, she would get 88–93 % without noise and 77–85 % with noise.

- **Would another order end differently?** Yes; only the relative order of temperature and time decides.
- **Could she have known in advance?** Not from data. Enzymology suggests that temperature and time are linked, which is a reason to tune them jointly, not a reason for a specific order.
- OFAT is worse than random search even though the good region is small (0.3 % of the volume exceeds 80 % of the optimum), because random search at least occasionally hits the combination of low temperature and long time.

### Answers to the assignment's questions

- **Does the winning well's value match the next repetition?** No. Picking the maximum also picks lucky noise: +17 to +25 % for methods that converge (many nearly equal wells compete). For random search the bias is small, because wells differ mainly in true yield.
- **Is it worth sacrificing wells for verification?** For a method with a model, rather not (own experiment). For methods without a model, yes: 8 replicates give an unbiased estimate with an error of 6.7 % in batches and 3.2 % sequentially.
- **Does the shared plate error help or hurt?** It helps when comparing recipes on one plate (the common factor cancels; this is the likely reason batches did not hurt random search and ES). It hurts the absolute number: replicates on one plate stay at 8 %.
- **Does the conclusion hold for other enzymes?** Yes. Bayesian optimisation is the best on all nine (87.6–92.9 %), including the six the tuning never saw. The ranking of OFAT, random search and ES changes between enzymes.

### Weak points

- The main method's reported number is slightly optimistic (median +4 %): the model's prediction at its own maximum is also a selection of a maximum.
- The evolution strategy is at the level of random search with 40 wells; four generations are not enough to travel from the default recipe to long incubation times.
- Differences in the cost of batching, except for Bayesian optimisation, are smaller than the spread between seeds.

## Checks

- **Noise-free recomputation:** `kontrola` evaluates the recommended recipe with `pravy_vytezek`; the strategy never sees it.
- **Budget, mode and bounds from the record:** `audit` checks `lab.zaznam` of each of the 2,970 runs (at most 40 wells; in batches 5 plates of at most 8; sequentially 40 plates of 1; recipes inside the bounds). Violations: 0.
- **Is the "best possible" really the best?** Two independent global starts agree to 10⁻¹³; a dense sample of 65,536 points does not beat it; substrate matches the analytic value √(Km·Ki); time is on the upper bound. This holds for all 10 enzymes (`vystupy/referencia.csv`).
- **The strategy does not learn from the truth:** `s06_strategie.py` and `s06_model.py` do not import the simulator, and a test verifies this from the source code.
- **Choice of the saved solution:** the run of the main method with the median reported estimate, without looking at the check. Saved: pH 6.38, 32.2 °C, 13.2 mM, 119 min; reported 368 µM, true 378 µM (96 % of the optimum).
- **Tests (23):** the saved solution is recomputed; a recipe outside the bounds, a 41st well, several wells at once in sequential mode and a sixth plate are all caught; every method in every mode keeps the rules; the same seed gives the same record; a budget of 24 wells works.

## Changes from the assignment and own decisions

- **OFAT:** the 8 spare wells are replicates of the final recipe (the assignment does not specify them).
- **The yield estimate** targets the true yield, i.e. the median of future wells. The mean of future wells is 0.8 % higher and a single future well scatters by roughly −22 to +29 %.
- **The default recipe** is part of the first plate of Bayesian optimisation (the technician knows it too).
- **Tuning on enzymes 1–3** by a rule fixed in advance; enzyme 0 was not used for tuning.
- **Two recommendation tables** (own and common rule), to separate searching from choosing.
- **Extension:** a different budget (24 and 80 wells).

## What if

- **Only 24 wells:** the budget is a parameter in the code; results are in the table above. OFAT in batches reaches only three factors.
- **Only three thermostats:** temperature would be chosen from at most three values for the whole experiment. In the strategy the candidate points would be restricted to those values; three levels are the minimum for the model to capture curvature.
- **Productivity instead of yield:** only the objective function would change (product divided by time + 20 min); the best time would move from the upper bound into the interior.

## Use of AI

The analysis of the assignment, the plan, the code, the tests and the text of this README were produced with the Claude Code agent. Verification: every number is generated by `reseni.py` and two runs give identical tables; the lab rules are checked by the audit of the record and by the tests; the reference optimum has the independent checks listed above. Working documents in English are in `docs/`.
