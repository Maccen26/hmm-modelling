# Suggested improvements to the thesis

Scope I kept to: (1) build an HMM that explains Room 15's CO₂ and also forecasts well, and
(2) estimate how many votes, and how many weeks, are needed before the thermal comfort curve can be estimated.
Nothing below adds new models, data or analyses. The suggestions fix wording, repetition, contradictions,
and how the parameters are interpreted. Line numbers refer to `Thesis/Chapters/*.tex`.
The Discussion, Conclusion and Future Work chapters are empty, so they are not reviewed.

---

## 1. Most important: interpreting the AR(1) emission parameters

These four points change what the Results chapter concludes about the states, so I'd fix them first.

### 1.1 μ is the level the state reverts to, not the level it is observed at
`05_Results.tex:80` (K=3, state 3: "a very high CO₂ level, which is a bit odd … most of the probability mass would lie in (4994; 6646)")
and `05_Results.tex:128` (K=4, state 4: "much higher than the room would be expected to be in").

From `03_Theory.tex:132`, μ = P/α is the **equilibrium** the process moves towards, and σ/√(1−φ²) is the spread
of the **stationary** distribution, which the process only reaches if it stays in the state for a long time.
State 3 (K=3) and state 4 (K=4) are left within a few steps (γ₃₃ = 0.79 and γ₄₄ = 0.71 at base), so the room never
gets close to μ. It only climbs towards it. So the "(4994; 6646)" range is not where the observations lie, and a
high μ is exactly what a build-up state should have. The same applies to the range quoted for K=4 state 2 (line 128),
which is also left quickly (γ₂₂ = 0.54). K=3 state 2 is different: it is persistent in working hours (γ₂₂ = 0.97),
so its observations really do sit near μ₂, as your text already notes (lines 103–109).

A short check that fits the text: the AR(1) emission implies the expected drift per step is (1−φ)(μ − y).
Putting in the observed mean CO₂ from the state-summary tables gives

| Model | State | (1−φ)(μ − ȳ) | Observed mean drift |
|---|---|---|---|
| K=3 | 1 | −15.8 | −17.8 |
| K=3 | 3 | 183.0 | 186.5 |
| K=4 | 1 | −7.0 | −7.3 |
| K=4 | 2 | −169.3 | −194.0 |
| K=4 | 3 | −32.8 | −38.1 |
| K=4 | 4 | 159.9 | 169.9 |

One or two sentences with this check would replace the "odd" remarks. It also explains why the observed mean CO₂
in each state differs from μ (lines 100, 155): the states are visited while the room is on its way towards μ.

### 1.2 Use the physical meaning of φ and μ that the Theory chapter already derives
The Theory chapter derives φ = e^{−αΔt} and μ = P/α (`03_Theory.tex:132`), but the Results chapter never uses it.
Inverting gives α = −ln(φ)/Δt and P = (μ − 420)·α, with Δt = 0.5 h and 420 ppm as outdoor level:

| Model | State | α (1/h) | P (ppm/h) |
|---|---|---|---|
| K=3 | 1 | 0.12 | 11 |
| K=3 | 2 | 0.30 | 429 |
| K=3 | 3 | 0.09 | 496 |
| K=4 | 1 | 0.09 | 5 |
| K=4 | 2 | 0.39 | 69 |
| K=4 | 3 | 0.14 | 26 |
| K=4 | 4 | 0.12 | 495 |

This backs up the interpretations you already make, with numbers:
- K=3 states 2 and 3 have about the **same production** (≈430–500 ppm/h, so both are occupied), but state 2 has
  roughly **3× the air change**. That matches "occupied with door/window open" (state 2) and "occupied, closed
  door, build-up" (state 3).
- The build-up state has the same P ≈ 495 ppm/h for both K=3 and K=4, which is a nice consistency point.
- In K=4, states 2 and 3 share an equilibrium (≈ empty room) and differ only in air change: a fast decay (state 2)
  and a slow decay (state 3) after the room is left.

A small table with α and P per state (or one sentence per state) is enough. No new modelling is needed.

### 1.3 Theory assumes one α, but the model has φᵢ per state
`03_Theory.tex:78–85` makes only P depend on the state, so α (and therefore φ) would be the same in every state.
The fitted model has a separate φᵢ per state, and the Results chapter reads a lower φ as "open door/window"
(higher air change). Add one sentence in 3.1.2 saying that α may also depend on the state, e.g. through doors or
windows, so that μᵢ = 420 + Pᵢ/αᵢ and φᵢ = e^{−αᵢΔt}. That connects the physical model to the AR(1)-HMM and to the
interpretations.

### 1.4 Reading the log-differences of μ
`05_Results.tex:76`: "none of the log differences in the μ values is negative, meaning that there is a difference
in the means". This is not right. μₖ − μₖ₋₁ = exp(·) is positive for **any** value of the log-difference, so its
sign says nothing. What matters is whether it is very negative: that means the two means are practically equal.
This is exactly the K=4 case (`05_Results.tex:125–128`): the log-difference of state 3 is −6.50, so μ₃ − μ₂ ≈ 0.0015 ppm,
and the ordering constraint is active. Suggest saying this directly instead of calling the states "weird": the
optimiser wanted μ₃ ≤ μ₂, the ordering reparameterisation forces them to be equal, and the two states are then
separated by σ and φ (dynamics), not by level.

---

## 2. Errors and contradictions

| Where | Issue | Suggested fix |
|---|---|---|
| `05_Results.tex:19` | "The AIC … does not account for the increase of parameters in the model" | It does (2p). It just penalises less than the BIC, as stated in Sec. `sec:aic`. Rewrite as "penalises additional parameters less than BIC". |
| `05_Results.tex:32–33` | "when increasing the model complexity, the predictive metrics always become better" and "Adding the autoregressive term drastically improves the predictive metrics across all horizons compared to the HMM(β) …" | Not true at h = 6, 8: HMM(β) beats AR(1)-HMM for K ≥ 3 (e.g. K=4, h=8: 389.7 vs 419.2 RMSE). This actually supports your point that covariates matter at long horizons, so say it that way. |
| `05_Results.tex:34` | "…as it performs the same on shorter horizons as HMM(β)" | Should be "as AR(1)-HMM". |
| `05_Results.tex:16–17` | "across all states, the test statistics always favour the more complex models for states 3 and 4", then "this is true across all numbers of states" | Pick one statement: all LRTs are significant except HMM(β) vs HMM at K=6. |
| `05_Results.tex:17–19` (table) | AR(1)-HMM with K=6 has a **lower** log-likelihood (−15919.6) than K=5 (−15912.3) | A 6-state model can always reproduce a 5-state one, so this means the K=6 fit got stuck in a local optimum. Add one sentence saying so, rather than reading it as "6 states is just worse". The same likely explains HMM(β) K=6 (p = 0.874). |
| `05_Results.tex:47` vs `:57` | Line 47: 3-state model misses the "more extreme values" (both tails); line 57: it misses "lower outliers" | Use one description consistently. |
| `05_Results.tex:54` vs `:57` | Line 54: "apart from lag 1 the residuals are close to uncorrelated"; line 57: "more than the expected number of lags outside the confidence band" | Contradiction. Keep one. |
| `05_Results.tex:63` | "the 3 states mainly perform better … and the 3-state model is slightly better at the h=6 horizon" | On the test set, K=3 is better at **every** horizon on RMSE and MAPE, except MAPE at h=8 (21.78 vs 21.74, a tie). Say that plainly. |
| `05_Results.tex:64` | "(WHY IS THAT???)": test RMSE is lower but MAPE is higher than on validation | The test period has lower and less variable CO₂ (mean 808 vs 919 ppm, sd 423 vs 598 ppm). Less variability gives smaller absolute errors (RMSE), while a lower level makes the same error a larger percentage (MAPE). One sentence is enough. |
| `05_Results.tex:86` | "the log-odds increase for going out of state 1 to state 3 … This shows that the chain wants to move to state 2" | The significant effect is 1→3 (+4.36), so in working hours the chain moves from 1 to **3** (build-up), and once in 2 it stays longer (2→1: −2.56). |
| `05_Results.tex:86` | "the base logits already model the off days" | The base (x = 0) is a **working day outside 08–17**. Off-day β ≈ 0 means off days behave like working-day nights. That is the precise interpretation. |
| `05_Results.tex:84–86` | β entries with CI [0.00, 0.00] (K=3: 2→3 and 3→1) are treated like any other estimate | These transitions have probability 0 at base (logits −54 and −181), so their β cannot be estimated. The [0, 0] CI means "unidentified", not "precisely zero". One sentence. |
| `05_Results.tex:94` vs `:95` | Line 94: "there is an increase in the probability of staying in state 3"; line 95: "In state 3, it cannot be said whether there is a change" | Keep line 95 (both β's from state 3 contain 0). |
| `05_Results.tex:157` | "State 2 seems to act as an intermediate state between the volatile and build-up states" | State 2 **is** the volatile state in K=4. This probably means state 3. |
| `05_Results.tex:158` | "Both states had the same phi values" (states 1 and 3, K=4) | φ₁ = 0.957 [0.954, 0.961] and φ₃ = 0.931 [0.926, 0.935]: the CIs don't overlap. The sentence also ends mid-way ("…so"). |
| `05_Results.tex:100` | "This state also sometimes seems to contain a little occupancy, as there is production of CO₂ that is higher than the air change" | Q₀.₇₅ of the drift is +5 ppm, well within the noise (σ₁ = 23 ppm). Drop it, or say the small positive drifts are within the measurement noise. |
| `03_Theory.tex:383` | "making the optimisation convex in the transition matrix by adding a ridge penalty" | A ridge penalty does not make the HMM likelihood convex. Also, the code penalises only β (λ = 0.01), not the base logits, which is why base logits like −54 and −181 still appear. Suggest: "A ridge penalty λ‖β‖² with λ = 0.01 keeps the covariate effects from diverging." Also state λ in the Methodology chapter. |
| `03_Theory.tex:228` | δ = **1**ᵀ(I − Γ + E)⁻¹ | **1** was defined as a row vector (line 214), so this should be δ = **1**(I − Γ + E)⁻¹. |
| `03_Theory.tex:312` | "stationarity constraint \|φᵢ\| ≤ 1" | Should be strict, \|φᵢ\| < 1 (the sigmoid gives the open interval). |
| `04_Implementation.tex:191` | Stopping rule "‖∇g(θ)‖ ≥ ε" | That's the condition to continue. Stop when ‖∇g(θ)‖ < ε. |
| `04_Implementation.tex:9` | Split "training (65%), validation (15%) and test set" | Add "(20%)" for the test set. |
| `04_Implementation.tex:178` | "average RMSE performance across 8 steps" | It's the average over the 5 horizons H = {1, 2, 4, 6, 8}. |
| `02_Data.tex:178–179` | "This motivates a covariate denoting the working hours and also the weekday. There does not seem to be a weekly pattern" (repeated in summary, line 195–196) | The models only use `off_day` and `working_hours`, and the next sentence says there is no weekday pattern. Replace "weekday" with "off day". |
| `02_Data.tex:162–164` | Negative PACF at lag 2 "can also be understood as the previous observation simply carrying less effect" | Not the right reading. Suggest: "once y_{t−1} is known, a high y_{t−2} predicts a slightly lower y_t, i.e. the series tends to revert after a rise, as a mean-reverting process does." |
| `03_Theory.tex:71–73` | Lists "the number of occupants" among the factors the model does not capture | The model does include occupancy through P(t). Remove it from that list. |

---

## 3. Repetitions

- **Theory intro twice.** `03_Theory.tex:3–8` and `:12–14` say the same thing (ODE → SDE → AR(1) → production rate). Keep one.
- **uv paragraph twice.** `04_Implementation.tex:418–421` and `:460–464` are almost identical. Delete one.
- **3-vs-4-state recap.** `05_Results.tex:57` repeats the QQ and ACF observations from lines 46–54 almost sentence by sentence (and contradicts them, see above). Cut it down to a two-line conclusion: "Both models forecast equally well and leave the same residual structure, so both are carried forward."
- **Working-hours transitions for K=3, said three times.** `05_Results.tex:86`, `:94` and `:95` each say "more likely to stay in state 2, less likely to go 2→1". Line 95 even says it twice. Keep one.
- **Reparameterisation re-explained.** `05_Results.tex:70` re-explains (and reverses) the reparameterisation from the Theory chapter. Replace it with a reference to `eq:mu-reparam`–`eq:phi-reparam`.

---

## 4. Sentences that don't read well (suggested rewrites)

| Where | Current | Suggestion |
|---|---|---|
| `05_Results.tex:25–26` | "Because in-sample fits also denote how well the model explains the data, an out-of-sample fit is also needed … This can very well be done by assigning a state that captures these outliers." | "A good in-sample fit can be reached by spending a state on outliers, so the models are also compared out of sample." |
| `05_Results.tex:19` | "…which also leads to the conclusion that 6 states is just worse." | Drop it (see the local-optimum point above). Note too that the AIC difference is only 1.9. |
| `05_Results.tex:20` | "the two closest models when increasing and decreasing the number of states are the 3- and 5-state models" | "The 5- and 3-state models have the second- and third-lowest BIC." |
| `05_Results.tex:33` | "the data is indeed modelled by an AR(1) process" | "the data is well described by an AR(1) process within each state". |
| `05_Results.tex:34` | "This shows that so far, the change in CO₂ is only modelled by the AR(1) process" | "At short horizons the forecast is dominated by the last observation through the AR(1) term." |
| `05_Results.tex:61` | "…the predictive metrics on the test set are examined to check that the models can indeed be compared" | "As a final check, both candidates are evaluated once on the held-out test set." |
| `05_Results.tex:70` | "Due to the constraints … the working parameters have been transformed such that label switching is avoided and the constraints are removed." | The natural parameters were reparameterised **into** working parameters, not the other way round. Also, this sits under "Emission parameters" but talks about the transition matrix. |
| `05_Results.tex:92–93` | "state 2 is volatile, meaning it must go to a more volatile state before it can pass on to a steady state" | "so the chain must pass through the volatile state 2 before it returns to the steady state 1." |
| `05_Results.tex:104–106` | ŷ in μ₂ + φ₂(ŷ − μ₂) = 1764.22 is never defined | "where ŷ = 1747.85 is the mean observed CO₂ in state 2". Or use the drift form from 1.1 for all states at once. |
| `05_Results.tex:128` | "all-observing state" | "catch-all state". |
| `05_Results.tex:128` | "The weird states 2 and 3" | "States 2 and 3 share the same mean (the ordering constraint is active, see 1.4)". |
| `05_Results.tex:157` | "there is an increase in the decrease in the slope around 16" | "the probability starts to fall around 16". |
| `05_Results.tex:157` | "average state count over the simulations" | "mean state probability over the sampled paths" (same wording as for K=3). |
| `03_Theory.tex:113–114` | "tends to oscillate around some equilibrium state" | "fluctuates around and reverts to an equilibrium level". |
| `03_Theory.tex:118–124` | Out of scope "as it would require more in-depth knowledge of SDEs" | "A constant diffusion coefficient is used for simplicity." |
| `04_Implementation.tex:120–122` | Switches between "local maxima" and "local minimum" | Use one. You minimise −ℓ, so "local minima of the negative log-likelihood". |
| `04_Implementation.tex:173` | "Given that the chain is fitted for the k'th time" | "for the k'th random start". |
| `04_Implementation.tex:346` | "the temperature is uniform over the range of the cut-points" | The range is 15–25 °C, wider than the cut-points 17–23 °C. Write "uniform on [15, 25] °C". |
| `01_Introduction.tex:19` | "heating … is a byproduct of the thermal comfort of the occupants" | "heating is driven by the occupants' thermal comfort". |

---

## 5. Notation and consistency

Small things, but a reader will trip over them:

- **Number of states** is written k, n, N, N_states and K in different places. Results use K, so use K everywhere. Note that k is also used for the number of parameters in the AIC (`04_Implementation.tex:82`), while the table uses p.
- **β means four different things**: the production rate β_{S(t)} (`03_Theory.tex:82`), the covariate effects, the ordinal-logistic slope, and the simulation β = (1, 2). The simplest fix is to rename the production rate to P_{S(t)} or Pₖ, since P(t) is already used.
- **α means two things**: air change rate and ordinal-logistic intercept (which is then set to 0 anyway, so it could be dropped).
- **C̃** is the calibrated CO₂ in `02_Data.tex:53` but the excess concentration in `03_Theory.tex:38`. The model is fitted to calibrated ppm (not excess), so μᵢ = 420 + Pᵢ/αᵢ, not Pᵢ/αᵢ. One sentence fixes both.
- **State variable**: S_t in most places, X_t in `eq:ar-emission` and Algorithm 1. **Observations**: y in most places, O in the FFBS derivation. Unify.
- **Algorithm 1** mixes u_{t|t−1} (line 349) and u_t (lines 353, 357). It also passes y_t to `TransitionMatrix`, which doesn't depend on y.
- **Model names**: HMM(β), HMM(β,1), AR(1)-HMM(β,1) and "AR(1)-Covariates HMM" (table caption) are all used. Pick HMM(β) / AR(1)-HMM(β) throughout, including captions.
- **State numbering**: Results use states 1…K, while `feedback_p_*.tex` uses "state 0, 1, 2".
- **Simulation parameter**: the text and cut-point table use β ∈ {1, 2}, the figure captions use "scale s = 0.5, 1 °C". Use one (and say s = 1/β if you keep both). Also say how the cut-points c relate to τ in the ordinal model (τⱼ = β·cⱼ, or with the 20 °C centring).
- **H** is a single horizon in `04_Implementation.tex:36` and the set of horizons in line 179.
- **π** is the initial distribution but also the time share π_i^{(p)} (`04_Implementation.tex:229`), and p is both the path index and the feedback probability. Optional to fix.
- **Wrong reference**: the Results intro (line 3) points to `sec:theory-ffbs`, and Section 5.3.3 to the "Monte Carlo simulation". Point both to `sec:ffbs-setup` and call it "the sampled state paths". Line 8 says "As described in the experimental setup", but the chapter is called "Methodology", so use `\cref`.
- **Label in the wrong place**: in `03_Theory.tex:517`, `\label{eq:ordinal-categori-prob}` is after `\end{equation}`, so the reference in `04_Implementation.tex:344` won't point to the equation. Move it inside.
- **Methodology intro** (`04_Implementation.tex:5`) promises a file path for each section, but only the FFBS section gives one. Either add `drivers.models.random_search` to the fitting section or soften the promise.
- **Out of scope**: `04_Implementation.tex:452–455` lists Requests/pyproj for DMI humidity data, which is never used in the thesis. Remove. statsmodels is also used for `OrderedModel`, so mention that.

---

## 6. Leftovers to resolve

- Placeholders: `01_Introduction.tex:6, 8, 11, 18, 33`; `02_Data.tex:41` (you can reuse `senseair_abc`, which is cited two lines later); `03_Theory.tex:96` "(SHOULD BE REVISED)"; `04_Implementation.tex:120` "[REFERENCE TO ZUCCHINE]"; `05_Results.tex:64` (answered above), `:92` "(REF TO EMISSION PARAMETER SECTION)"; `05_Results.tex:160` empty Chapter Summary.
- **Introduction aim** (`01_Introduction.tex:25–26`): mention both halves as you defined them. That means explaining the room *and* forecasting 3–4 h ahead, and *how long* (not only how many votes) it takes to estimate the comfort curve. One clause each, so the intro matches the two parts.
- **Smoothed probabilities** (`03_Theory.tex:389`): this section is only needed if Ch. 6 uses the smoothed estimator. The `feedback_p_*` table caption says "HMM-smoothed", so it does. But its Methodology description is commented out (`04_Implementation.tex:270–297`, `:348–373`). Either restore a short version or drop the theory section and the `feedback_rates.py` reference.

---

## 7. Chapter 6 (not written yet): one thing to settle before writing it

The visible Methodology doesn't define **when "enough votes" is reached**. How the curve is estimated, the test on
the band widths, the 80% power rule and the conversion to weeks are all in commented-out blocks
(`04_Implementation.tex:348–413`). Without that, Ch. 6 can show the cut-points narrowing but can't answer the
research question "how many votes / how many weeks". I'd uncomment a trimmed version (estimation + criterion +
weeks conversion). That isn't new content, just the content the second part of the thesis already depends on.

Also worth one sentence in Ch. 6: the HMM only enters through **time-to-N-votes** (via time in state and pᵢ), because
the temperatures don't depend on the state. Your commented-out text (`:404–409`) already says this well.

---

### Deliberately not suggested
No new models, covariates, rooms, robustness checks or extra plots. The residual lag-1 / 24-h structure is
mentioned in the text already and doesn't need more analysis for this thesis.
