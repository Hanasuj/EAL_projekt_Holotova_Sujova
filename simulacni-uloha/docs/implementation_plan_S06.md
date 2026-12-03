# S06 – Implementation plan (edge cases, caveats, gotchas)

Prepared 3 Dec 2026, revised the same day after discussion. Nothing is implemented yet.

Builds on [research_report_S06.md](research_report_S06.md). Environment checked in the project `.venv`: Python 3.13, NumPy 2.5.5, SciPy 1.18.1, matplotlib 3.11.2 (`cma` and `optuna` are installed but this plan does not use them). Items marked **[probed]** were confirmed by running SciPy or the simulator in this environment; the rest are expectations to confirm during implementation.

Per `CLAUDE.md`, Python is always run through `EAL_projekt\.venv\Scripts\python.exe`. The deliverable command `uv run python simulacni-uloha/reseni.py` uses the same environment.

---

## 1. Methods (settled)

Four methods, all from `methods.md`, all usable both one well at a time and in plates of 8.

| Method | Entry in `methods.md` | Built with | Role |
|---|---|---|---|
| OFAT | Grid search, one factor at a time | NumPy | lab technician's baseline |
| Random search | Random Search | `scipy.stats.qmc` / NumPy generator | required baseline |
| Evolution strategy (μ, λ) with λ = 8 | ES | hand-written in NumPy | course method 1 |
| Bayesian optimisation | Bayesian Optimization (Gaussian processes, acquisition functions) | Gaussian process from `scipy.linalg`, `scipy.optimize`, `scipy.stats.norm`, `scipy.stats.qmc` | course method 2, main method |

SciPy is also used for the reference optimum (`scipy.optimize.differential_evolution` on the noise-free truth, evaluation only).

Dropped after discussion: Nelder–Mead (cannot take 8 points per round), differential evolution (not in the course list by name; keeps lucky parents across plates), simulated annealing (sequential only). Rejected earlier: full grid, gradient and Newton methods, Fibonacci search, and the discrete or exact methods in the list.

---

## 2. Proposed structure

| File | Content | Hard rule |
|---|---|---|
| `reseni.py` | template entry point: `vytvor_ucel`, `cena`, `kontrola`, `vyber`, `main`, experiment loop | the only file that touches `pravy_vytezek`, and only inside `kontrola` and reference computation |
| `strategie.py` | the four search methods | must not import `simulator` at all; receives a measuring function and bounds |
| `model.py` | Gaussian process on log-yield, acquisition, recommendation and yield estimators | no simulator import |
| `vyhodnoceni.py` | reference optimum, audit of `lab.zaznam`, tables, figures | may use the truth |
| `testy/test_simulace.py` | template tests plus the new ones in section 7 | |

Every strategy has the same shape: it gets a measuring function, the mode (sequential or batch), the budget, plate size and a random generator, and returns a recommended recipe and an estimate of its yield. Budget, plate size and number of plates are parameters everywhere, never the literals 40, 8, 5 (needed for the "24 wells" question and the budget extension).

---

## 3. Work order with the gotchas at each step

### Step 1 – Lab wrapper and template wiring

- **Single recipe breaks the template's bookkeeping [probed].** `lab.zmer` returns an array of shape `(1,)` even for one recipe. `Pocitadlo` then treats the call as a batch and pairs the first coordinate (pH) with the value, so `nejlepsi_x` becomes a scalar. Always pass recipes as an `(n, 4)` array, or return a float for a single recipe.
- **Every `zmer` call is a new plate.** The wrapper decides the mode: in sequential mode it refuses more than one recipe per call; in batch mode it refuses a sixth call. Otherwise a "sequential" method could quietly use 8-well plates and get less noise.
- **Two budget guards.** `Pocitadlo` raises `RozpocetVycerpan` before the lab raises `RuntimeError`. Strategies must be written so that neither fires in a correct run; the run still has to end with a valid `f.zvol(...)` if one does.
- **Sign.** The template minimises. The objective is the negative measured yield; every table and plot flips it back. The reported estimate passed to `f.zvol` is also negative.
- **Floating-point bounds [probed].** Mapping the unit box linearly back to physical units stays inside `MEZE`, but `exp(log(bound))` exceeds the bound for pH and temperature by one unit in the last place and the lab raises `ValueError`. Clip to `MEZE` after every transformation.
- **`ROZPOCET` is 1000 and `SEEDY` is 10 in the template**; they become 40 and at least 20.
- **The template's `main` loops over method × seed only.** Mode (sequential / batch) and instance (0–9) are two more dimensions. Simplest: method names carry the mode, and the instance loop is a separate experiment that does not save a solution.
- **`kontrola(x, sim)` has no instance argument**, so the saved solution is for instance 0. Its `hodnota` should be the plain negative true yield, with the percentage of the reference as an extra entry: the test recomputes `hodnota` to a relative tolerance of 1e-6, and a value that depends on an optimiser's output could differ across machines.

### Step 2 – Reference optimum ("best possible")

- Computed in `vyhodnoceni.py` with `differential_evolution` on the truth, several seeds, tight tolerance, for each instance; cached in memory, not in a file the strategies could read.
- Cross-checks to report: agreement between seeds, a dense quasi-random sample never exceeding it, substrate equal to √(Km·Ki), time on the upper bound.
- **Dead zones are numerically extreme [probed]:** the smallest true yield in the box is about 1e-47 µM, 22 % of the box is under 1 µM and 33 % under 1 % of the optimum. Local optimisers started there see a zero gradient and do not move; use a global method for the reference.

### Step 3 – Baselines

OFAT:

- Grid of 8 equally spaced values over the full range per factor; the default recipe's own values (7, 37, 10, 30) are not on these grids, so the default recipe is never measured. State this.
- 4 factors × 8 values = 32 wells. The remaining 8 are replicates of the final recipe (settled); a second sweep of pH is run as a variant in the OFAT-order experiment.
- Replicates in sequential mode are 8 separate plates (error about 4.5 %); in batch mode they share one plate (about 8.7 %).
- In batch mode each sweep is one plate, so the comparison inside a sweep has 10 % noise; in sequential mode each well is its own plate and the noise is 12.8 %. OFAT is therefore expected to do *better* in batches. This is a result, not a bug.
- Yield estimate for OFAT: the measured value of the winning well of the last sweep is the "naive lab" number and is biased upward; the replicate mean is the fair one. Report both.

Random search:

- Uniform in the box on a linear scale. Log-scaling substrate and time lowers the expected result from 63 % to 50 % of the optimum, so it is a variant to show, not the default.
- `qmc.Sobol` warns when the sample size is not a power of two (40 is not) **[probed]**; use `qmc.LatinHypercube` or plain uniform numbers for the baseline.
- Recommendation = best measured well. This is exactly where the winner's curse shows (about +7 %).

### Step 4 – Evolution strategy (μ, λ), λ = 8

Design:

- One generation = one plate of 8 offspring. Five generations use the 40 wells exactly.
- Work in the unit box; clip offspring to the bounds (the optimum sits on the upper bound of time, so clipped offspring pile up on that face, which is acceptable here).
- Comma selection: the μ best offspring of the current plate become parents; older parents are discarded.
- Generation 0 is centred on the default recipe.

Gotchas:

- **Ranking only inside a plate.** The shared plate factor cancels, which is the reason for choosing this method. Any comparison with an earlier generation would bring the plate error back, so there is none.
- **Step size cannot self-adapt in five generations.** Use a fixed shrinking schedule (initial step and shrink factor are tuned settings, section 5). Too large: offspring land in dead zones and the ranking is between zeros. Too small: the strategy cannot travel from the default recipe (39 %) to the optimum, which is about 0.13 of the range away in pH and 0.09 in temperature but 0.78 in time.
- **Time is the long axis.** A single isotropic step in the unit box is either too small for time or too large for pH and temperature. Decide in advance whether the step is isotropic; do not set per-factor steps from knowledge of the truth.
- **Dead-zone ties.** Several offspring can read practically zero; ranking among them is noise. Harmless as long as μ is smaller than the number of live offspring; with a large step all 8 can be dead and the generation is wasted.
- **The recombined parent mean is never measured.** After the last plate the natural answer (mean of the μ best) has no reading of its own. Options: recommend the mean and estimate its yield from the readings of the μ best (biased upward, they were selected), or spend part of the last plate on replicates of the mean of generation 4. The second mirrors the main method and is the proposal.
- **Sequential mode.** Same algorithm, each offspring measured alone, so each has its own plate factor (12.8 % instead of 10 %). The strategy does not use results earlier than once per 8 wells; this is deliberate, to measure what plates give this method.
- **Randomness.** All sampling from the strategy's own generator, never the lab's.

### Step 5 – Bayesian optimisation (main method)

Model:

- **Target is log-yield.** Noise is multiplicative, so it becomes additive with constant variance.
- **The logarithm needs a floor.** With true yields down to 1e-47, a single dead-zone well at log ≈ −100 would dominate any fit. Proposal: clamp measured values at a small fraction (for example 2 %) of the best value measured so far before taking the log. The floor moves as data arrive, so it is recomputed at every fit.
- **Plate effect in the kernel.** Covariance = smooth kernel over recipes + well-noise on the diagonal + plate-noise for pairs on the same plate. Predictions are made for the smooth part only. In sequential mode every well is its own plate and the two noise terms merge, with no special case in the code.
- **Noise levels.** The assignment text says "about 10 %" and "about 8 %"; those may be used as fixed values. The exact per-instance values live in `_parametry`, which the strategy must not read. With 40 points they cannot be estimated reliably anyway.
- **Hyperparameters with little data.** After the first plate there are 8 points for 4 length-scales; maximum likelihood then tends to run to extreme values. Keep length-scales fixed at a prior value for the first one or two plates, then fit with bounds (`scipy.optimize.minimize`, L-BFGS-B, a few starts).
- **Numerical safety.** Replicates produce identical rows; the noise term keeps the matrix well-conditioned, but wrap the Cholesky factorisation with a fallback that adds jitter.

First plate:

- Space-filling design of 8 points, with the default recipe as one of them. The chance that a uniformly random point exceeds 50 % of the optimum is 4.4 %, so about 70 % of purely random first plates contain no good well at all; the default recipe (39 %) guarantees an anchor. OFAT also starts from it, so this is fair.

Acquisition and batches:

- Expected improvement on the smooth prediction, measured against the best *predicted* value at measured recipes, not the best measured value (which is the luckiest well).
- Batch of 8: pick a point, pretend its result equals the model's prediction, pick the next, and so on, without refitting hyperparameters inside the batch.
- **Flat acquisition.** In dead zones expected improvement is exactly zero and gradient-based search stalls. Score a large quasi-random candidate set first, then polish the best few with L-BFGS-B inside the bounds.
- **Duplicates inside a batch** appear when the acquisition has one sharp peak. Either enforce a minimum distance or accept them knowingly as replicates.
- **Over-exploration.** With only 32 adaptive wells, a model unsure about most of the box may keep sampling empty regions. The exploration setting is the main tunable; it must be fixed without looking at the truth on the reporting instance (section 5).

Last plate, recommendation and estimate:

- Split the last plate between replicates of the current best candidate and further refinement. The candidate must be fixed **before** the plate is measured; replicates used both to choose and to estimate bring the bias back.
- Replicates on one plate cannot push the estimate's error below the 8 % plate error; 2–4 replicates are the useful range. Placing the candidate on plates 4 and 5 averages two plate factors.
- Recommend the measured recipe with the highest predicted smooth value (not a point nobody pipetted, and not the highest single measurement).
- Reported yield = exponential of the predicted log-yield at that recipe. This targets the true yield (the median of future wells). The mean of future wells is 0.8 % higher; a single future well scatters by roughly −22 % to +29 %.
- Even the model's prediction at its own maximum is slightly optimistic. Measure this bias over seeds; do not assume it is zero.

Sequential variant:

- Same model, one point per step. Refitting hyperparameters at all 40 steps is the slow part; refit every few steps.

### Step 6 – Recommendation and estimate, kept separate from the search

Two decisions the comparison depends on:

- **Recommendation rule.** Each method has a native answer (OFAT's final recipe, best well, mean of the selected offspring, model maximum). A common rule (fit the same Gaussian process to whatever 40 wells the method collected) separates "where did it measure" from "how did it choose".
- **Yield estimators** to compare: best well's value, mean of logs of replicates, model prediction.

Settled: both tables. Table A uses native rules (what each method would really report); table B applies the same model-based rule to every method's 40 wells, so the remaining difference comes only from where the method measured.

### Step 7 – Experiments and outputs

| Experiment | Dimensions | Output |
|---|---|---|
| Base task | 4 methods × ≥ 20 seeds, sequential, instance 0 | table (median, quartiles, % of optimum), convergence plot |
| Batches | the same 4 methods × ≥ 20 seeds | table, cost of batching per method |
| Estimate quality | estimators × seeds | estimate ÷ truth: bias and spread |
| OFAT orders | 24 orders × seeds | table, temperature × time map with paths |
| Tuning | settings grid × instances 1–3 × tuning seeds | table of settings and the chosen one |
| Other enzymes | 4 methods × instances 4–9 × seeds (1–3 shown separately, flagged as tuning enzymes) | ranking per instance |
| Own experiment | one of: last-plate split, control well, plate-size sweep, budget 24 / 80 | one table or figure and a conclusion |

Caveats:

- **Batching mixes two effects**: fewer decisions and less noise per comparison. A plate-size sweep (40 × 1, 20 × 2, 10 × 4, 5 × 8) with the same method would show the trend and is a candidate for the own experiment.
- **Runs are not paired across methods.** The lab's noise stream depends on the sequence of calls, so the same seed gives different noise to different methods. Differences must be read from distributions, not run by run.
- **Seeding.** The lab uses `[instance, seed]`. The strategy's own randomness needs a separate generator derived from the same seed, so that a run is reproducible and never shares state with the lab.
- **20 seeds give a rough median.** If runtime allows, use 30–50 and say how many.
- **Convergence plot.** The template's `prubeh` tracks the best *measured* value, which rises with luck. Plot the true yield of the current recommendation instead (computed afterwards from the log).
- **Runtime.** Roughly 4 methods × 2 modes × 20 seeds × up to 10 instances, plus the tuning stage, with model fits inside. Measure one Bayesian run early and scale the experiment to a few minutes total. Multiprocessing on Windows needs the `__main__` guard and re-imports everything per process; start serial.
- **README numbers must match the run.** Write tables to `vystupy/` as CSV and Markdown and paste from there.

---

## 4. Rules that are easy to break by accident

| Risk | Guard |
|---|---|
| Strategy learns from the truth | `strategie.py` and `model.py` do not import `simulator`; a test checks the source for `pravy_vytezek` and `_parametry` |
| Truth picks the submitted run | `vyber` uses only self-reported estimates (template default: median run of the main method) |
| Settings tuned on the reporting instance | tune on instances 1–3 only, report on instance 0 and 4–9 (settled; see section 5) |
| Learning from the kinetic formula | generic kernel only; no parametric enzyme model; noise levels taken from the assignment text, not from `_parametry` |
| Same-round results used inside a batch | a batch strategy is called once per round and receives only earlier rounds |
| Reference optimum leaks | computed and cached only in `vyhodnoceni.py` |

---

## 5. Tuning on enzymes 1–3 (settled)

Settings are chosen on instances 1–3, frozen, and then used unchanged on instance 0 (main results) and instances 4–9 (generalisation).

| Method | Tuned settings | Candidate values (keep the grid this small) |
|---|---|---|
| Evolution strategy | initial step, number of parents μ | 3 × 2 |
| Bayesian optimisation | exploration level, replicates on the last plate | 3 × 4 (0, 2, 4, 8) |
| OFAT, random search | nothing | – |

Gotchas:

- **Tuning must be reproducible by the one command.** If the tuning table appears in the README, `reseni.py` has to regenerate it. Proposal: tuning is the first stage of `reseni.py`; the chosen settings are passed on in memory and written to `vystupy/`, never copied by hand into the code.
- **The selection rule is fixed before running.** Search settings: highest median true yield relative to each enzyme's own optimum, pooled over instances 1–3. Replicates involve two goals (yield and accuracy of the reported number); proposed rule: the setting with the smallest median error of the reported number among those that lose at most 2 percentage points of median yield against the best.
- **Yields must be relative.** Optima differ between enzymes (330–528 µM), so raw yields cannot be pooled.
- **Separate seeds.** Tuning seeds and reporting seeds do not overlap, even though the enzymes already differ.
- **Tune in batch mode** (the new requirement) and reuse the settings in sequential mode; tuning both modes separately doubles the cost and the room for overfitting.
- **Three enzymes and a dozen candidates can still overfit.** Differences between neighbouring settings will often be within the seed-to-seed spread; when they are, prefer the middle value and say so.
- **Noise levels differ per enzyme** (well 8–12 %, plate 5–10 %). Settings that depend on a noise level use the assignment's "about 10 % and 8 %", not the per-instance values.
- **The 0 / 2 / 4 / 8 replicate comparison is now part of tuning.** The same comparison on instance 0 is reported afterwards as the own experiment, as a check of the choice, not as its source.
- **Enzymes 1–3 are not clean evidence for generalisation.** They are reported separately and flagged.
- **Runtime.** Bayesian tuning is about 12 settings × 3 enzymes × 10 seeds = 360 runs; measure one run first.

---

## 6. Environment and repository

- `scipy.optimize` once failed to import on this machine ("An Application Control policy has blocked this file") and worked on every later attempt; an earlier combined import of SciPy, `cma`, `optuna` and matplotlib took over two minutes. Expect an occasional slow or failed first run.
- matplotlib: select the `Agg` backend so the script runs without a display.
- Windows console encoding: `reseni.py` prints Czech characters; when run directly (not through `spust_vse.py`) reconfigure stdout to UTF-8 and open every output file with `encoding="utf-8"`.
- Not yet tracked by git: `uv.lock`, `simulator.py`. Both must be committed, as must `vystupy/reseni.json` once it exists.
- Tests must stay fast: they recompute the saved solution and run tiny experiments (two seeds), never the full study.
- Documentation: `README.md` in Slovak and `README.en.md` as an English copy; tables in both are pasted from the generated files. New code comments in Slovak, template function names stay Czech.

---

## 7. Tests

| Test | Catches |
|---|---|
| Saved solution recomputed by `kontrola` (template) | stale or edited `reseni.json` |
| Recipe outside bounds flagged by `kontrola` | broken solution (required by the assignment) |
| Strategy that asks for a 41st well is rejected | budget violation (required) |
| Audit of `lab.zaznam` for every method: ≤ 40 wells, batch mode = 5 plates of ≤ 8, sequential = 40 plates of 1, all inside `MEZE` | silent mode or budget cheating |
| Same seed twice gives an identical record | hidden global randomness |
| Strategy sources contain no reference to the truth | leakage |
| Reported estimate is finite and positive for every run | failed model fit, sign mix-up |
| Reference optimum ≥ a dense random sample of the truth | wrong "best possible" |

---

## 8. Decisions

Settled:

| Topic | Decision |
|---|---|
| Methods | OFAT, random search, evolution strategy (μ, 8), Bayesian optimisation |
| OFAT spare wells | 8 replicates of the final recipe; pH re-sweep as a variant |
| Recommendation rule | both tables: native rules and one common model-based rule |
| Tuning | on instances 1–3; report on 0 and 4–9 |
| README | Slovak, plus an English copy |

Still open:

1. Rule for choosing the number of replicates during tuning (proposal in section 5).
2. Evolution strategy: isotropic step or not; replicates of the final mean on the last plate.
3. Noise levels fixed from the assignment text (10 %, 8 %) or estimated.
4. Number of seeds and acceptable runtime of `reseni.py`.
