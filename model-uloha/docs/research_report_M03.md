# M03 – Sharpen the image of nuclei: research report

Prepared 3 Dec 2026. Research only: nothing in `reseni.py`, `m03/`, the tests or `README.md` was changed.

Follow-up (same day, branch `m03-audit-doplnky`): audit items 1, 5, 6, 7 and the content gaps in item 8 of section 9 were addressed, and sections 6.2, 7.1 and 7.2 became steps 10–12 of `reseni.py`. Items 2–4 (cache, re-run in the locked environment, CVXPY blocked on this machine) remain open. The text below is the state before those changes.

Sources: `assignment_project.md`, `assignment_M03.md`, `data/README.txt`, `data/instance_0.npz`, the solution already committed in `model-uloha/` (commit `0e6b20a`), and a throw-away numerical analysis written from scratch in numpy/scipy (own forward model, own active-set solver, no CVXPY, no code from `m03/`). That script is not part of the repository. Its numbers are an independent cross-check of the README, not a replacement for `reseni.py`.

Deadlines: final submission **Tue 8 Dec 2026, 23:59**; defence **Wed 9 Dec 2026, 14:00**.

---

## 1. Bottom line

1. **The committed solution covers every item the assignment lists, and its headline numbers reproduce independently** (section 5). The open risks are in reproducibility and housekeeping, not in the mathematics (section 9).
2. **`uv run pytest model-uloha` currently fails at collection** on this machine: two files named `test_model.py` (`tests/` and the old template `testy/`) collide, and `import cvxpy` is blocked by Windows Application Control. The first is a repo bug; the second is local but means nothing CVXPY-based could be re-run here.
3. **The CVXPY solution cache is not in git** (and not on disk). A clean clone therefore needs about 25 minutes, not the 50 s the README advertises.
4. **Non-negativity is cheap and it pays where biologists look.** It raises the original objective by 1–5 %, cuts nucleus-brightness error from 6.6 % to 4.3 % and background RMSE from 8.5 to 2.6. Clipping changes nothing about nucleus brightness and is not an optimum of anything relevant.
5. **Tikhonov's good brightness result is a bias cancellation, not a real optimum.** Its brightness bias changes sign near λ ≈ 2·10⁻²; the minimum is only 0.5 decade wide. The non-negative model has no such crossing and is flat over about 1.7 decades. This is the best single explanation of why λ is easier to choose with the constraint.
6. **The given instance is a slightly unlucky noise draw** (noise energy 1.4 standard deviations above its expectation). Rules that depend on the noise level (discrepancy) behave differently on it than on fresh noise. Any claim about a rule must rest on several realisations, which the README already does with 6–10; 20 are affordable.
7. **Benefit of non-negativity is conditional.** It shrinks to nothing for high background (b = 500) and for a wide PSF (σ = 3.5) and grows with exposure (4× better brightness at 10× photons). This answers the second "question to think about" with numbers the README currently only argues in words.

---

## 2. What the assignment asks for

| # | Requirement | Source | Status in repo |
|---|---|---|---|
| R1 | Tikhonov deconvolution, dependence on λ, where the negative photons are | M03 | done (`krok3`) |
| R2 | Clipping as the "quick fix" for comparison | M03 | done |
| R3 | Modified model: non-negative, still convex, requirement inside the model | M03, project | done (`m03/nezaporny.py`) |
| R4 | Three-way comparison: cost in the original objective, gain in image, background, nucleus brightness; metrics chosen and justified | M03 | done (`krok4`, `krok6`) |
| R5 | Whether non-negativity moves the best λ | M03 | done |
| R6 | Independent optimality check; is the clipped solution an optimum | M03 | done (`krok7`: KKT, duality gap, OSQP, `lsq_linear`) |
| R7 | Truth-free rule for λ, justification, loss against the oracle, for both models | M03 | done (`krok8`), see section 6 for caveats |
| R8 | Own experiment with question, table/figure, conclusion | M03 | done (background ±10 %, background as unknown) |
| R9 | Plan the λ sweep, store intermediate results | M03 | cache implemented, **not committed** |
| R10 | One command recomputes everything into `vystupy/` | M03, project | works only with CVXPY importable; 25 min from clean |
| R11 | README by template, changes against the assignment stated | M03 | done |
| R12 | Tests incl. one that catches a deliberately broken solution | M03, project | written, **collection currently fails** |
| R13 | Data unpacked directly into `model-uloha/data/` | M03 | done; stray duplicate `data-M03/` is untracked |
| R14 | README says where AI helped and how output was verified | project | **missing** (root README still has the placeholder) |
| R15 | Be ready for "what if" at the defence | M03, project | partly in README, see section 8 |

---

## 3. Data facts that matter

- `y` is 64 × 64, integer-valued photon counts, range 8–128, mean 31.0. `truth` is 48 × 48, range 0–328, sum 44 948. Σ(y − b) = 44 917, so the measurement carries the photon total to 0.07 %.
- **64 % of truth pixels are exactly zero.** 60 % of pixels are background by the mask; the background holds only 76.5 photons in 49 pixels. Inside masks 136 of 916 pixels are zero (the mask is one pixel wider than the nucleus).
- 19 nuclei, areas 12–128 px, brightness 402–6 867 photons (a 17× range). The mean relative error therefore weights a 12-pixel nucleus like a 128-pixel one.
- **11 of 19 nuclei touch the crop edge**, and the outermost pixel ring holds 5 688 photons (13 % of the total). "Nucleus across the edge" is the normal case in this instance, not a corner case. It works because the camera sees r = 8 px beyond the reconstructed area and nothing shines outside.
- Signal-to-noise: the blurred signal peaks at 98 photons over a background of 20. Noise standard deviation is 4.5 on background and 10.9 at the peak, so noise varies 2.4× across the image. Least squares ignores this.
- Model check on the truth: χ²/pixel = 1.028 (expected 1 ± 0.022). The unweighted residual energy is 131 367 against an expectation of 126 868 ± 3 144, i.e. **+1.4 σ**. This matters for the discrepancy principle (section 6).
- Conditioning: the PSF is separable, so H = H₁ ⊗ H₁ with H₁ of size 64 × 48. Singular values of H run from 0.98 to 2.4·10⁻⁸ (condition number 4·10⁷). Only 150 of 2 304 singular values exceed 0.1 and 312 exceed 0.01. The data determine a few hundred numbers; the remaining ~2 000 come from the regulariser and the constraint.

---

## 4. Models and theory

**Forward model.** y ~ Poisson(Hx + b), H = full 2D convolution with the truncated Gaussian, columns sum to 1.

**Base model.** min ‖Hx − (y − b)‖² + λ‖Dx‖², D = first differences inside the crop. Q = HᵀH + λDᵀD is positive definite (H has full column rank), so the problem is strictly convex with the closed form x_T = Q⁻¹Hᵀ(y − b).

**Modified model.** Same objective, x ≥ 0. Convex QP, unique optimum, KKT: ∇f(x) = μ, x ≥ 0, μ ≥ 0, μᵢxᵢ = 0.

Three facts worth having ready at the defence (the first is not in the README):

1. **The price of the constraint is a distance.** Because f is quadratic with minimiser x_T, for every x: f(x) = f(x_T) + (x − x_T)ᵀQ(x − x_T). The non-negative optimum is therefore the projection of the Tikhonov solution onto {x ≥ 0} **in the Q-norm**, while clipping is the projection in the ordinary Euclidean norm. Both are projections of the same point; clipping simply uses the wrong metric. This gives f(Tikhonov) ≤ f(non-negative) ≤ f(clip) without computation and explains why clipping is not optimal: Q couples neighbouring pixels, so zeroing a negative pixel should change its neighbours too.
2. **Tikhonov nearly conserves photons for free.** Multiplying the normal equations by 1ᵀ and using D·1 = 0 gives (H1)ᵀ(Hx − d) = 0. H1 equals 1 except near the border, so Σx ≈ Σ(y − b). Measured: 44 478–44 847 against 44 917.
3. **The constraint is information, not just cosmetics.** With ~300 well-determined singular directions and 2 304 unknowns, fixing about 60 % of pixels at exactly zero removes most of the null-space freedom. The effective number of parameters at the best λ drops from about 180 (Tikhonov) to about 110–120.

**Why least squares at all.** It is the Gaussian approximation of the Poisson likelihood with equal variances. The exact Poisson negative log-likelihood Σ(Hx + b − y·log(Hx + b)) is also convex; Richardson–Lucy is the classical iteration that maximises it under x ≥ 0.

---

## 5. Independent numerical findings (instance 0)

Grid of 43 values of λ from 10⁻⁵ to 10². The non-negative QP was solved with an own primal–dual active-set method (3–16 Cholesky steps, about 0.1 s per λ) and verified by KKT: stationarity below 2·10⁻¹³ of the gradient scale, no dual violation, at every λ.

### 5.1 Agreement with the README

| Quantity | README | This analysis |
|---|---|---|
| χ²/pixel on truth | 1.028 | 1.028 |
| Condition number of H | 4·10⁷ | 4.1·10⁷ |
| Best RMSE: Tikhonov / clip / non-negative | 20.7 / 19.3 / 15.2 | 20.67 / 19.33 / 15.21 |
| Best brightness error: Tikhonov / non-negative | 6.5 % / 4.3 % | 6.57 % / 4.29 % |
| Background RMSE, Tikhonov → non-negative | 8.6 → 2.6 | 8.52 → 2.62 |
| Share of negative mass on background at RMSE-best λ | 97 % | 96 % |
| Cost of x ≥ 0 in the objective | 1.0–3.1 % | 1.0–3.1 % on the same range, up to 4.8 % at λ = 10⁻⁵ |

Small differences come from the different grid. The two implementations share no code, so this is a genuine second opinion on the committed results.

### 5.2 Where the negative photons are

| λ | negative pixels | negative mass | on background | 1–3 px ring around nuclei |
|---|---|---|---|---|
| 10⁻⁵ | 1 059 | 139 033 | 63 % | 41 % |
| 10⁻³ | 850 | 13 101 | 91 % | 66 % |
| 3·10⁻³ | 815 | 8 520 | 96 % | 74 % |
| 3·10⁻² | 794 | 4 630 | 100 % | 67 % |
| 1 | 387 | 1 188 | 100 % | 3 % |
| ≥ 10 | 0 | 0 | – | – |

- At useful λ the negatives are ringing just outside nucleus edges. At very small λ they are amplified noise everywhere, including inside nuclei (37 % of the mass). At very large λ the image is too flat to go negative.
- The 3-pixel band along the crop edge holds 20–28 % of the negative mass and 23 % of the area, so the crop edge is **not** a special source of negatives.
- Consequence for clipping: it removes the negative half of each ring and keeps the positive half. Brightness inside the masks does not move (6.57 % → 6.56 %), while false background brightness goes from −977 to about +4 100 photons and the photon total from 44 500 to 46 000 or more.

### 5.3 Why Tikhonov's brightness optimum is fragile

| λ | Tikhonov bias | Tikhonov error | non-negative bias | non-negative error |
|---|---|---|---|---|
| 10⁻³ | +6.7 % | 10.1 % | −2.2 % | 4.4 % |
| 4.6·10⁻³ | +5.6 % | 9.9 % | −1.7 % | 4.3 % |
| 2.2·10⁻² | −0.2 % | 6.8 % | −4.8 % | 5.6 % |
| 10⁻¹ | −12.4 % | 12.4 % | −14.4 % | 14.4 % |

Tikhonov overshoots inside nuclei at small λ (the positive counterpart of the negative ring; the total is conserved, so −2 600 photons on background means +2 600 in masks) and loses brightness to blur at large λ. The minimum sits at the sign change. Error stays within 1.25× of its minimum over **0.5 decade** for Tikhonov and **1.7 decades** for the non-negative model.

The best λ moves down under the constraint: by 3× for RMSE (4.6·10⁻³ → 1.5·10⁻³) and 4.6× for brightness (3.2·10⁻² → 6.8·10⁻³). The constraint does part of the regulariser's job.

### 5.4 Is clipping an optimum?

No. Its stationarity violation reaches 119 % of the gradient scale, dual violation 9.6 %, and its objective exceeds the constrained optimum by 0 % (λ ≥ 10, where nothing is negative) up to a factor of 60 (λ = 10⁻⁵). It is optimal exactly when the Tikhonov solution has no negative pixel.

---

## 6. Choosing λ without the truth

Candidate rules and what they assume:

| Rule | Idea | Needs | Known weakness |
|---|---|---|---|
| Discrepancy (Morozov) | fit ‖Hx − (y − b)‖² equals expected noise energy, here Σy | noise level (Poisson gives it) | fit is flat in λ, so a 2 % fluctuation of the noise energy moves λ by up to a decade; over-smooths in theory |
| Poisson discrepancy (Bertero et al., Bardsley & Goldes) | Σ (y − Hx − b)²/(Hx + b) = m | Hx + b > 0 | same flatness; undefined where Tikhonov predicts negative counts |
| GCV | minimise m‖r‖²/(m − tr A)² | trace of the influence matrix | assumes equal variances; for x ≥ 0 only an active-set approximation; flat minimum |
| L-curve (Hansen) | corner of (log fit, log ‖Dx‖²) | nothing | no sharp corner here |
| Residual whiteness | residual map must show no nucleus outlines | nothing | diagnostic, hard to turn into one number |
| Simulation calibration | reconstruct, treat the result as truth, re-blur and re-noise with known σ and b, pick λ best on the simulation | σ, b, noise model (all known here) | circular if the first reconstruction is poor; untested here |

### 6.1 The given instance

| Model | Rule | λ | brightness error | loss vs oracle | RMSE | loss vs oracle |
|---|---|---|---|---|---|---|
| Tikhonov | discrepancy | 6.8·10⁻³ | 9.5 % | +44 % | 20.8 | +1 % |
| Tikhonov | χ² = m | 1.0·10⁻² | 8.8 % | +33 % | 21.2 | +3 % |
| Tikhonov | GCV | 4.6·10⁻³ | 9.9 % | +51 % | 20.7 | 0 % |
| Tikhonov | L-curve | 6.8·10⁻² | 9.3 % | +42 % | 25.3 | +22 % |
| non-negative | discrepancy | 6.8·10⁻⁴ | 4.6 % | +8 % | 16.3 | +7 % |
| non-negative | χ² = m | 2.2·10⁻³ | 4.4 % | +2 % | 15.3 | +1 % |
| non-negative | GCV | 1.0·10⁻³ | 4.4 % | +3 % | 15.5 | +2 % |
| non-negative | L-curve | 6.8·10⁻² | 11.3 % | +164 % | 24.1 | +58 % |

This matches `krok8` in the README.

### 6.2 Twenty fresh noise realisations of the same truth

Loss in brightness error against the per-realisation oracle (median / maximum), and how much the chosen λ scatters (standard deviation of log₁₀λ):

| Model | Rule | median λ | scatter | brightness loss | RMSE loss |
|---|---|---|---|---|---|
| Tikhonov | discrepancy | 3.2·10⁻² | 0.16 | +7 % / +59 % | +10 % / +16 % |
| Tikhonov | χ² = m | 3.2·10⁻² | 0.26 | +12 % / +116 % | +11 % / +22 % |
| Tikhonov | GCV | 3.2·10⁻³ | 0.14 | +36 % / +105 % | +2 % / +16 % |
| Tikhonov | L-curve | 5.6·10⁻² | 0.00 | +41 % / +66 % | +15 % / +19 % |
| Tikhonov | one fixed λ = 1.8·10⁻² | – | – | 0 % / +16 % | – |
| non-negative | discrepancy | 1.8·10⁻² | 0.26 | +34 % / +125 % | +18 % / +40 % |
| non-negative | χ² = m | 1.8·10⁻² | 0.31 | +46 % / +125 % | +20 % / +40 % |
| non-negative | GCV | 7.8·10⁻⁴ | 0.47 | +14 % / +84 % | +16 % / +170 % |
| non-negative | L-curve | 5.6·10⁻² | 0.00 | +132 % / +194 % | +37 % / +46 % |
| non-negative | one fixed λ = 3.2·10⁻³ | – | – | 0 % / +16 % | – |

Median brightness error: non-negative with GCV 5.1 %, with oracle 4.7 %; Tikhonov with oracle 6.3 %.

What this says:

- **The ranking in the README holds**: GCV for the non-negative model, nothing reliable for Tikhonov brightness, L-curve always too smooth. The non-negative model with a truth-free rule still beats Tikhonov with the oracle.
- **Instance 0 flatters the discrepancy principle on the non-negative model** (+8 %, against a median of +34 %). The cause is the +1.4 σ noise draw: the target Σy is below the actual noise energy, which pushes λ down, where this model happens to be good. On typical noise the discrepancy rule over-smooths by a factor of about 5 in λ. The single-instance table should not be the argument.
- **GCV on the non-negative model is not safe either**: its λ scatters over 1.7 decades (3·10⁻⁵ to 1.8·10⁻³) and the worst case costs +84 % in brightness and +170 % in RMSE. It errs toward small λ, where brightness is forgiving and RMSE is not. A lower bound on λ, or checking that the GCV curve has a real minimum, would be a sensible safeguard.
- **The optimum barely moves between noise realisations** (scatter 0.10–0.25 decade). One fixed λ for all 20 realisations loses at most 16 %. For "a thousand images" from the same microscope this suggests calibrating λ once, on a simulation built from a reconstruction with the known σ, b and Poisson noise, and reusing it. The fixed λ in the table was picked with the truth, so it is an upper bound on what calibration can reach, not a tested rule. Its real limitation is that the best λ depends on exposure and background (section 7.2), so calibration is per imaging condition.

How to recognise a good λ without truth (third question to think about): normalised residuals (y − Hx̂ − b)/√(Hx̂ + b) with variance near 1 and no nucleus outlines; stability of nucleus brightness under a factor-of-2 change in λ; Σx̂ close to Σ(y − b). The stability test is much easier to pass with the constraint.

---

## 7. Own experiment: candidates

The README already contains the background experiment (b̂ off by ±5/±10 %, background as an unknown). Pilot numbers for the alternatives, to decide whether a second experiment is worth adding:

### 7.1 Richardson–Lucy against the convex models (strongest candidate)

RL with known background, flat start, instance 0:

| Iterations | RMSE | brightness error | bias | χ²/pixel |
|---|---|---|---|---|
| 10 | 26.7 | 24.1 % | −24.1 % | 1.27 |
| 50 | 18.9 | 7.3 % | −7.3 % | 1.02 |
| 126 | **17.7** | 5.3 % | −3.7 % | 1.004 |
| 158 | 17.8 | **5.26 %** | −3.4 % | 1.001 |
| 200 | 18.0 | 5.3 % | −3.1 % | 1.000 |
| 1 000 | 25.9 | 6.3 % | −3.4 % | 0.992 |
| 10 000 | 65.8 | 8.9 % | −4.2 % | 0.987 |

- RL is non-negative by construction and lands between the two convex models: 5.3 % against 6.6 % (Tikhonov) and 4.3 % (non-negative QP); RMSE 17.7 against 20.7 and 15.2.
- It shows semi-convergence: the iteration count is the regularisation parameter. Run to convergence it over-fits (RMSE 66).
- Stopping when χ²/pixel reaches 1 (about 200 iterations) gives 5.3 %, practically the RL optimum. For RL the Poisson discrepancy rule works well on this instance; it would need the same multi-seed check as section 6.2.
- Clear question, clear answer, and it connects the assignment's "classical algorithm of microscopy" to the convex model. It needs no solver, so it adds seconds to the run.

### 7.2 When is non-negativity worth less? (cheap, answers a listed question)

Median over 5 noise realisations, oracle λ for each model:

| Condition | Tikhonov brightness / RMSE | non-negative brightness / RMSE | gain in brightness | gain in RMSE |
|---|---|---|---|---|
| σ = 2.5, b = 20 (as given) | 6.4 % / 21.9 | 4.6 % / 17.5 | 1.39× | 1.25× |
| b = 0 | 5.4 % / 20.0 | 3.0 % / 16.3 | 1.80× | 1.23× |
| b = 100 | 8.9 % / 24.2 | 7.1 % / 19.7 | 1.26× | 1.22× |
| b = 500 | 14.1 % / 28.4 | 16.0 % / 24.5 | **0.88×** | 1.16× |
| σ = 1.5 | 4.2 % / 14.6 | 3.2 % / 12.0 | 1.33× | 1.22× |
| σ = 3.5 | 9.0 % / 27.9 | 9.8 % / 22.3 | **0.93×** | 1.25× |
| σ = 5.0 | 27.2 % / 33.1 | 23.1 % / 29.4 | 1.18× | 1.13× |
| exposure × 0.1 | 31.2 % / 33.7 | 26.3 % / 32.1 | 1.19× | 1.05× |
| exposure × 10 | 4.7 % / 17.1 | 1.2 % / 12.6 | **4.04×** | 1.36× |

- The image-quality gain (RMSE) is stable at 1.2–1.3× and fades only when noise dominates.
- The brightness gain depends on signal-to-background: it disappears at b = 500 and at σ = 3.5 and quadruples at 10× exposure. With five seeds the two values below 1 are within noise of "no gain", not evidence of harm.
- The README's answer to this question is qualitative; this table would make it quantitative.

### 7.3 Lower-value candidates

- **Photon conservation** (Σx = Σ(y − b)). Tikhonov already conserves to 0.4 % (section 4). Adding the equality in closed form changes brightness error from 6.57 % to 6.44 % at the best λ and RMSE not at all. The non-negative model overshoots the total by 0.8 % (45 300 against 44 917), so the constraint would bind there, but the room for improvement is small. Convex, easy, unexciting.
- **Saturated pixels.** Capping y at 100 (21 pixels) or 80 (74 pixels) moves the brightness error from 4.3 % to 4.3 % and 4.8 %; at 60 (270 pixels) it is 8.6 %. Dropping saturated pixels from the fit was *not* better than fitting the capped values (5.2 % and 9.8 %), because dropping throws away the information "at least this bright". The correct convex model is an inequality Hx + b ≥ cap on those pixels. That variant was not tested (it needs a general QP solver).
- **Background ±10 %** is already in the README. Independent check at fixed λ: Tikhonov bias −11.6 % and non-negative −14.9 % at b̂ = 22, +6.3 % and +8.8 % at b̂ = 18, same pattern as the README (the non-negative model is more sensitive, and asymmetric).

---

## 8. "What if" questions for the defence

| Change | What happens in the model | Evidence |
|---|---|---|
| Wider PSF | r = ⌈3σ⌉ grows, y grows to (48 + 2r)², H is rebuilt; conditioning worsens, best λ falls, both models degrade | σ = 3.5: 9.0 % / 9.8 %; σ = 5: 27 % / 23 % (7.2) |
| Background not uniform | b becomes a vector: known map → subtract it; unknown → add a low-dimensional parametrisation (plane b₀ + b₁i + b₂j) as extra variables. Objective stays convex quadratic | Unmodelled tilt of ±2 photons across the field: Tikhonov 6.7 → 7.4 %, non-negative 5.5 → 8.4 %; ±4: 10.9 % and 14.2 %. The constrained model is hurt more |
| Background mis-estimated | 1 photon/px is 4 096 photons, 9 % of the whole signal; over-estimated b cannot be absorbed by negative pixels, so nuclei lose brightness | 7.3 and README `krok9` |
| Nucleus across the crop edge | Already the case for 11 of 19 nuclei. Fine as long as light from outside the crop is zero. If a nucleus continues outside, its light leaks into y with no variable to explain it; fix by reconstructing a larger area (a margin of r pixels of extra unknowns) and reporting only the inner part | Section 3 |
| Brighter or dimmer sample | Least squares is not scale-free under Poisson noise: best λ moves (non-negative: 1.8·10⁻² at 0.1×, 5.6·10⁻⁴ at 10×) | 7.2 |
| Poisson noise handled properly | Weighted least squares with weights 1/y, or the Poisson likelihood; both convex with x ≥ 0 | RL as a reference point (7.1) |
| Sharp edges instead of smoothness | Replace ‖Dx‖² by ‖Dx‖₁ (total variation): still convex, no longer a QP with closed form; becomes an LP/SOCP-type problem in CVXPY | not tested |
| Another solver or larger image | Dense 2 304² matrices will not scale; use the separable structure H = H₁ ⊗ H₁ or FFT-based operators with a first-order method (projected gradient, ADMM) | own active-set solver: 0.1 s per λ against 22 s in CVXPY/Clarabel |

---

## 9. Audit of the committed solution

Mathematics, structure (data → model → solution → check) and the README are in good shape. Issues found, most important first:

1. **Test collection fails.** `model-uloha/testy/test_model.py` (template leftover, tracked in git, contains only a skipped placeholder) and `model-uloha/tests/test_model.py` have the same basename without packages, so pytest stops with "import file mismatch". The README claims 57 passing tests. Removing the `testy/` leftover fixes it; the root README still points to `testy/test_model.py`.
2. **Cache not versioned.** `vystupy/cache/` is neither in git nor on disk (there is no `.gitignore`, so it was simply never added). Clean run = 33 Clarabel solves ≈ 25 min plus OSQP runs; integration tests over the cache are skipped silently. Either commit the cache (about 1–2 MB) or state the 25 minutes as the default in the README.
3. **Python version mismatch.** `vystupy/suhrn.md` records Python 3.10.20, numpy 2.2.6, scipy 1.15.3, while `pyproject.toml` and `uv.lock` require ≥ 3.11 and the local `.venv` has Python 3.13.15, numpy 2.5.5, scipy 1.18.1. The committed outputs were therefore not produced by the locked environment, which is exactly what "numbers in the report match the run" is graded on. One re-run under `uv run` settles it.
4. **Local environment cannot run CVXPY.** `import cvxpy` fails here with "DLL load failed while importing qdldl: An Application Control policy has blocked this file"; `tifffile` and `scs` are also missing from `.venv`. This is a machine issue, but it means the final re-run needs another machine or a policy exception, and should not be left to the last evening.
5. **AI disclosure missing.** Required by the project rules; the root README still contains the "Doplňte" placeholder and the M03 README has no such section.
6. **Untracked clutter in `model-uloha/`**: `data-M03/` (duplicate of `data/`, same image content), `assignment_*.md`, `CLAUDE.md`. The assignment asks explicitly that there be no `data-M03/` level. Do not commit it.
7. **`CLAUDE.md` in `model-uloha/` is a copy of the S06 one**: it is titled "Task S06", mentions `simulator.py`, and refers to a `methods.md` that exists only in `simulacni-uloha/`. That list is about derivative-free methods; the entries relevant to M03 are quadratic programming, the Lagrange function and KKT conditions.
8. **Content gaps worth a sentence or a table in the README** (none is a requirement violation):
   - the single-instance rule table in "Voľba λ" is partly a noise-draw artefact (section 6.2);
   - the Q-norm projection argument for the cost and for clipping (section 4);
   - the bias sign change behind Tikhonov's narrow optimum (section 5.3);
   - a quantitative answer to "under what conditions would the benefit be smaller" (section 7.2);
   - Richardson–Lucy as a reference point (section 7.1).

---

## 10. Suggested order of work

1. Delete the template `testy/` leftover and confirm `uv run pytest model-uloha` on a machine where CVXPY imports.
2. Re-run `uv run python model-uloha/reseni.py --prepocitat` in the locked environment, commit `vystupy/` and decide about the cache.
3. Fill in the AI section; fix `CLAUDE.md`; keep `data-M03/` out of git.
4. Optional, in order of value per hour: RL comparison (7.1), conditions table (7.2), robustness with 20 seeds and a GCV safeguard (6.2).
5. Prepare the defence around section 4 (three facts), section 5.3 and section 8.

---

## 11. Limits of this report

- All numbers here come from a throw-away script with its own grid and solver; they agree with the README where they overlap, but only `reseni.py` output belongs in the README.
- CVXPY, Clarabel and OSQP could not be run on this machine, so the committed solver results were cross-checked by an independent method, not re-executed.
- Section 6.2 uses 20 realisations, section 7.2 only 5 per condition; the latter supports trends, not second digits.
- Not tested: saturation as an inequality constraint, total variation, Poisson likelihood in a convex solver, simulation-calibrated λ as an actual truth-free procedure, other crops of `human_mitosis.tif`.

## 12. References

- Tikhonov A. N., Arsenin V. Y. (1977), *Solutions of Ill-Posed Problems*.
- Morozov V. A. (1966), On the solution of functional equations by the method of regularization (discrepancy principle).
- Golub G. H., Heath M., Wahba G. (1979), Generalized cross-validation as a method for choosing a good ridge parameter, *Technometrics* 21.
- Hansen P. C. (1992), Analysis of discrete ill-posed problems by means of the L-curve, *SIAM Review* 34.
- Lawson C. L., Hanson R. J. (1974), *Solving Least Squares Problems* (non-negative least squares).
- Richardson W. H. (1972), *J. Opt. Soc. Am.* 62; Lucy L. B. (1974), *Astron. J.* 79.
- Bardsley J. M., Goldes J. (2009), Regularization parameter selection methods for ill-posed Poisson maximum likelihood estimation, *Inverse Problems* 25.
- Bertero M., Boccacci P., Talenti G., Zanella R., Zanni L. (2010), A discrepancy principle for Poisson data, *Inverse Problems* 26.
- Rudin L., Osher S., Fatemi E. (1992), Nonlinear total variation based noise removal algorithms, *Physica D* 60.
- Boyd S., Vandenberghe L. (2004), *Convex Optimization* (KKT conditions, duality).
