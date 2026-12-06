# Proposed grammar changes

How to read this file:

- Every entry gives the **file**, the **section** it sits in, the **line(s)**, the text **From** and the text **To**.
- When a sentence runs over several source lines, the lines are joined with a single space in *From*/*To*.
- Changes are as small as possible. Meaning is kept, and "I/we/our/us" sentences are rewritten without a personal subject (mostly passive or "it is …").
- *Fixes* lists what changed, so each one can be checked quickly.
- `% commented-out` LaTeX is not included, because it does not appear in the PDF.
- Line numbers refer to the files as they are now (branch `refactor`, uncommitted edits included). If an entry is applied, the line numbers below it in the same file can shift by a line or two. Working from the bottom of each file up avoids this.

---

## 0. Global changes (repeated issues)

These come up many times. Where a line also has its own entry further down, the entry's *To* text already includes the global fix.

### 0.1 Hyphenate compound adjectives (number + unit before a noun)

| File | Line | From | To |
|---|---|---|---|
| 02_Data.tex | 55 | `trailing 2 hour mean` | `trailing 2-hour mean` |
| 02_Data.tex | 76 | `30 minute bins` | `30-minute bins` |
| 02_Data.tex | 76 | `their 2 hour mean` | `their 2-hour mean` |
| 02_Data.tex | 80 | `The 2 hour mean` | `The 2-hour mean` |
| 02_Data.tex | 84 | `into 30 minute bins` | `into 30-minute bins` |
| 02_Data.tex | 158 | `a 24 hour cycle` | `a 24-hour cycle` |
| 02_Data.tex | 190 | `into 30 minute bins` | `into 30-minute bins` |
| 04_Implementation.tex | 275 | `the 30 minute time steps` | `the 30-minute time steps` |
| 04_Implementation.tex | 329 | `one 30 minute time step` | `one 30-minute time step` |
| 04_Implementation.tex | 474 | `into 30 minute intervals` | `into 30-minute intervals` |
| Tables/data/room_015_gaps.tex | 12 (caption) | `Gaps of empty 30 minute bins` | `Gaps of empty 30-minute bins` |
| Plots/data/room_015_raw_floor.tex | 4 (caption) | `8 and 15 day trailing floors` | `8- and 15-day trailing floors` |

Note: the two captions are written by the plotting/table scripts in `drivers/`. Change them in the script too, or the next run will overwrite the fix.

### 0.2 Write CO₂ the same way everywhere

The thesis writes `$\text{CO}_2$` everywhere except the Results chapter, which uses `co2` and `CO2`. Every Results entry below already uses `$\text{CO}_2$`. Affected lines in `05_Results.tex`: 42, 85, 86, 117, 124, 129, 131, 164, 165, 167, 169, 171, 172, 174, 175, 181, 183, 184, 247, 250, 251, 253, 267.

### 0.3 British spelling (the thesis otherwise uses *-ise*: optimise, normalised, characterised, favour, behaviour …)

| File | Line | From | To |
|---|---|---|---|
| 03_Theory.tex | 358 | `normalized` | `normalised` |
| 03_Theory.tex | 384, 385 | `optimization` | `optimisation` |
| 04_Implementation.tex | 3 | `analyzed` | `analysed` |
| 04_Implementation.tex | 124 | `optimization` | `optimisation` |
| 04_Implementation.tex | 127, 128, 201, 202 | `optimizer` | `optimiser` |
| 04_Implementation.tex | 227, 236 | `analyze` | `analyse` |
| 05_Results.tex | 82 | `favor` | `favour` |
| 05_Results.tex | 83 | `penalizy` | `penalises` |
| 05_Results.tex | 108 | `optimizer` | `optimiser` |
| 05_Results.tex | 164 | `analyze` | `analyse` |
| Appendix.tex | 14 | `parametrization` | `parametrisation` |
| Appendix.tex | 27 | `discretize` | `discretise` |
| Appendix.tex | 62 | `recognize` | `recognise` |
| Appendix.tex | 145 | `discretized` | `discretised` |

### 0.4 "Figure" used for tables

`\ref{tab:...}` points to a table, but the text says "Figure". Entries below change it to "Table": `05_Results.tex` lines 34, 119, 136, 148.

---

## 1. Front matter

### Approval.tex (section *Approval*)

**L3**
- From: `in partial fulfilment for the degree Master of Science in Engineering, MSc Eng.`
- To: `in partial fulfilment of the requirements for the degree Master of Science in Engineering, MSc Eng.`
- Fixes: fixed phrase is "in partial fulfilment of the requirements for".

**L5**
- From: `It is assumed that the reader has a basic knowledge in the areas of statistics.`
- To: `It is assumed that the reader has a basic knowledge of statistics.`
- Fixes: "knowledge in the areas of statistics" → "knowledge of statistics".

---

## 2. Chapter 1 – Introduction (`Chapters/01_Introduction.tex`)

**L10–11**
- From: `This imposes a challenge, as one has to be able to understand the behaviour of the occupants in the buildings before we can gain the largest optimisation in energy consumption.`
- To: `This imposes a challenge, as one has to be able to understand the behaviour of the occupants in the buildings before the largest optimisation in energy consumption can be gained.`
- Fixes: removed "we".

**L20**
- From: `An aspect of heating of a building is the byproduct of the thermal comfort of the occupants in the building,`
- To: `An aspect of heating a building is that it is a byproduct of the thermal comfort of the occupants in the building,`
- Fixes: "heating of a building is the byproduct" did not form a correct sentence.

**L21–22**
- From: `and therefore, if we can understand the thermal comfort of the occupants in the buildings, we can optimise the energy consumption drastically.`
- To: `and therefore, if the thermal comfort of the occupants in the buildings can be understood, the energy consumption can be optimised drastically.`
- Fixes: removed "we" (×2).

**L22–24**
- From: `However, the thermal comfort curve is a personal preference of the occupants, and we should therefore expect this to differ depending on the individual buildings and the number of occupants.`
- To: `However, the thermal comfort curve is a personal preference of the occupants, and it should therefore be expected to differ depending on the individual buildings and the number of occupants.`
- Fixes: removed "we".

**L30–31**
- From: `and how much thermal comfort feedback we need to collect from the occupants in order to be able to infer the true thermal comfort of the occupants in the building.`
- To: `and how much thermal comfort feedback needs to be collected from the occupants in order to be able to infer the true thermal comfort of the occupants in the building.`
- Fixes: removed "we".

**L33**
- From: `We will do this by using a Hidden Markov Model (HMM) to model the state of the room.`
- To: `This will be done by using a Hidden Markov Model (HMM) to model the state of the room.`
- Fixes: removed "we".

---

## 3. Chapter 2 – Data (`Chapters/02_Data.tex`)

### Section *Data type & Collection method*

**L9**
- From: `\section{Data type \& Collection method}`
- To: `\section{Data Type \& Collection Method}`
- Fixes: capitalisation matches the other section titles ("Preprocessing of Data", "Exploratory Data Analysis").

**L13**
- From: `where the occupants could rate the temperature of a office. Both data types was collected from`
- To: `where the occupants could rate the temperature of an office. Both data types were collected from`
- Fixes: a → an; was → were.

**L18–19**
- From: `The data are provided by Climify \parencite{climify}, and the data was collected in the period`
- To: `The data was provided by Climify \parencite{climify}, and the data was collected in the period`
- Fixes: "are provided" mixed plural and present tense with "was collected" in the same sentence; the chapter otherwise treats "data" as singular.

**L14, L16, L184** – "room 15" vs "Room 15"
- From: `room 15`
- To: `Room 15`
- Fixes: the rest of the thesis writes "Room 15" with a capital R.

### Section *Summary*

**L196–197**
- From: `Finally, there were strong indications of a difference in the behaviour in the office between off days and working days, and that people are present from 8--17 in Room 15.`
- To: `Finally, there were strong indications that the behaviour in the office differs between off days and working days, and that people are present from 8--17 in Room 15.`
- Fixes: both parts now follow "indications that …" in the same form ("of a difference … and that …" did not match).

---

## 4. Chapter 3 – Theory (`Chapters/03_Theory.tex`)

### Section *Inference* → *Likelihood evaluation by the forward algorithm and MLE*

**L358** (algorithm comment)
- From: `Filtered state distribution (normalized)`
- To: `Filtered state distribution (normalised)`
- Fixes: British spelling.

**L372**
- From: `In litterature, the Baum-Welch algorithm is commonly used to learn parameters of a Hidden Markov Model.`
- To: `In the literature, the Baum-Welch algorithm is commonly used to learn the parameters of a Hidden Markov Model.`
- Fixes: litterature → literature; added "the" (×2).

**L373**
- From: `Unfortunately, this require motifying the algorithm for each new class of HMM.`
- To: `Unfortunately, this requires modifying the algorithm for each new class of HMM.`
- Fixes: require → requires; motifying → modifying.

**L374**
- From: `In this thesis, we will rely on the maximum likelihood estimate instead for learning the parameters of our mode.`
- To: `In this thesis, the maximum likelihood estimate is instead relied on for learning the parameters of the model.`
- Fixes: removed "we/our"; mode → model.

**L382–383**
- From: `Because the working parameters lies in the range of $(-\infty;\infty)$ wich is mapped into a natural parameter range of $(0;1)$, the parameters can keep pushing to $-\infty$ if that transtiion is 0.`
- To: `Because the working parameters lie in the range of $(-\infty;\infty)$, which is mapped into a natural parameter range of $(0;1)$, the parameters can keep pushing to $-\infty$ if a transition is 0.`
- Fixes: lies → lie; wich → which (+ comma); transtiion → transition; "that transition" had no earlier transition to point back to, so it becomes "a transition".

**L384**
- From: `However, we can stop this by making the optimization convex in the transition matrix by adding a ridge penality.`
- To: `However, this can be stopped by making the optimisation convex in the transition matrix by adding a ridge penalty.`
- Fixes: removed "we"; optimization → optimisation; penality → penalty.

**L384–385**
- From: `Adding a ridge penality is the same as adding Gaussian priors on the transtion logits. optimization is defined as`
- To: `Adding a ridge penalty is the same as adding Gaussian priors on the transition logits. The optimisation is then defined as`
- Fixes: penality → penalty; transtion → transition; the sentence started with a lowercase word and had no article.

**L389–390**
- From: `and the mean is $\mu_{\text{prior}} = 0$`
- To: `and the mean is $\mu_{\text{prior}} = 0$.`
- Fixes: missing full stop.

---

## 5. Chapter 4 – Methodology (`Chapters/04_Implementation.tex`)

### Chapter introduction

**L2**
- From: `This section provides the experimental setup of the training, validation and test of the models.`
- To: `This chapter provides the experimental setup of the training, validation and test of the models.`
- Fixes: it is a chapter, not a section.

**L3**
- From: `It provides a section on how the model was analyzed and how a the model was used to simulate`
- To: `It provides a section on how the model was analysed and how the model was used to simulate`
- Fixes: removed stray "a"; analyzed → analysed.

**L5–6**
- From: `It also goes into detail about the coding envoriment, what libraries were used and why, how the code was designed.`
- To: `It also goes into detail about the coding environment, what libraries were used and why, and how the code was designed.`
- Fixes: envoriment → environment; added "and" before the last item of the list.

### Section *Evaluation of Fit* → *Train-Validation-Test split*

**L10–11**
- From: `Our models are strcutred such that they can learn online and because it is important for the models to be able to predict future occupancy, it has been choosen to split the data up into a training (65\%), validation (15\%) and test set.`
- To: `The models are structured such that they can learn online, and because it is important for the models to be able to predict future occupancy, it has been chosen to split the data into a training (65\%), validation (15\%) and test set.`
- Fixes: removed "Our"; strcutred → structured; choosen → chosen; comma before "and because"; "split … up into" → "split … into".

**L12**
- From: `The split is visualised in Figure~\ref{fig:room_015_split},`
- To: `The split is visualised in Figure~\ref{fig:room_015_split}.`
- Fixes: the sentence ended with a comma.

**L14–16**
- From: `In the thesis, each series split will be denoted $\mathcal{Y}_{\text{train}}$, $\mathcal{Y}_{\text{val}}$ and $\mathcal{Y}_{\text{test}}$, where $\mathcal{Y} = (\mathcal{Y}_{\text{train}},\mathcal{Y}_{\text{val}}, \mathcal{Y}_{\text{test}}$), where $\mathcal{Y}$ denotes the whole observed sequence.`
- To: `In the thesis, each series split will be denoted $\mathcal{Y}_{\text{train}}$, $\mathcal{Y}_{\text{val}}$ and $\mathcal{Y}_{\text{test}}$, where $\mathcal{Y} = (\mathcal{Y}_{\text{train}},\mathcal{Y}_{\text{val}}, \mathcal{Y}_{\text{test}}$) denotes the whole observed sequence.`
- Fixes: removed the repeated "where $\mathcal{Y}$".

### Section *Model Fitting* → *Seeding of models*

**L124–125**
- From: `It is known that the optimization problem of a HMM is typically a non-linear with multiple local maximas.`
- To: `It is known that the optimisation problem of an HMM is typically non-linear with multiple local maxima.`
- Fixes: optimization → optimisation; a HMM → an HMM (as in the Theory chapter); removed stray "a"; maximas → maxima (already plural).

**L127**
- From: `This means that the inital starting values matter a lot, as depending on the optimizer, is random what local minimum the optimizer ends up in.`
- To: `This means that the initial starting values matter a lot, as, depending on the optimiser, it is random which local minimum the optimiser ends up in.`
- Fixes: inital → initial; missing subject "it"; what → which; optimizer → optimiser.

**L128**
- From: `Therefore, it is important that we try different inital starting points.`
- To: `Therefore, it is important to try different initial starting points.`
- Fixes: removed "we"; inital → initial.

**L129**
- From: `To find different local maximias, we use a warm start from the previous model and 10 random inits from the data.`
- To: `To find different local maxima, a warm start from the previous model and 10 random initialisations from the data are used.`
- Fixes: maximias → maxima; removed "we"; "inits" (informal) → "initialisations".

**L130**
- From: `where the new introduced parameters are set determinitic or from the data.`
- To: `where the newly introduced parameters are set deterministically or from the data.`
- Fixes: new → newly; determinitic → deterministically (adverb).

**L131**
- From: `We will now introduce the methods for initiliazing the models.`
- To: `The methods for initialising the models will now be introduced.`
- Fixes: removed "we"; initiliazing → initialising.

### *Random starts* (end of paragraph)

**L179**
- From: `Given the $k$'th time fitting the chain and the model is the $m$'th model in the chain with $N_{\text{states}}$, the random number generator is seeded with $(N_{\text{states}}, m, k)$.`
- To: `Given that the chain is fitted for the $k$'th time and that the model is the $m$'th model in the chain with $N_{\text{states}}$ states, the random number generator is seeded with $(N_{\text{states}}, m, k)$.`
- Fixes: "Given the k'th time fitting the chain and the model is" was not a complete clause; added the missing noun "states".

### *Decision rules for choosing fitted models on training data*

**L185–186**
- From: `When fitting the models, some selection rules have been appllied to rule out models that read a degenratiuve parameter fit.`
- To: `When fitting the models, some selection rules have been applied to rule out models that reach a degenerate parameter fit.`
- Fixes: appllied → applied; read → reach; degenratiuve → degenerate.

**L186–187**
- From: `The models are then selected on a scoring rule, that focus on the average RMSE preformance aross 8 steps on the validation set.`
- To: `The models are then selected on a scoring rule that focuses on the average RMSE performance across 8 steps on the validation set.`
- Fixes: no comma before restrictive "that"; focus → focuses; preformance → performance; aross → across.

**L190**
- From: `validation set as desribed in \ref{sec:emission-forecasting}.`
- To: `validation set as described in Section~\ref{sec:emission-forecasting}.`
- Fixes: desribed → described; a bare number needs "Section".

**L200**
- From: `The models were fitted with a L-BFGS algorithm using optax.`
- To: `The models were fitted with an L-BFGS algorithm using optax.`
- Fixes: a → an ("L" is pronounced "el").

**L200–201**
- From: `This algorithm was selected due to the problem being a uncontrained one. The optimizer was run with 10,000 steps`
- To: `This algorithm was selected due to the problem being an unconstrained one. The optimiser was run with 10,000 steps`
- Fixes: a → an; uncontrained → unconstrained; optimizer → optimiser.

**L201–202**
- From: `\left\| \nabla_{\theta}\, g(\theta) \right\|_2 \;\geq\; \varepsilon$ where $ \varepsilon = 10^{-6}$ and $g(\theta)$ is the objective function handed to the optimizer.`
- To: `\left\| \nabla_{\theta}\, g(\theta) \right\|_2 \;\geq\; \varepsilon$, where $ \varepsilon = 10^{-6}$ and $g(\theta)$ is the objective function handed to the optimiser.`
- Fixes: comma before "where"; optimizer → optimiser.

### Section *State Characterisation with FFBS Setup*

**L226–228**
- From: `as described in the section \ref{sec:theory-ffbs}. This lets us analyze how our values behave based on the uncertani assicuated with the underlying state.`
- To: `as described in Section~\ref{sec:theory-ffbs}. This makes it possible to analyse how the values behave based on the uncertainty associated with the underlying state.`
- Fixes: "the section \ref" → "Section~\ref"; removed "us/our"; uncertani → uncertainty; assicuated → associated.

**L234–235**
- From: `Sampling the paths, instead of computing a single most likely path means that simple summary statistics can be computed with spread acorss the paths.`
- To: `Sampling the paths, instead of computing a single most likely path, means that simple summary statistics can be computed with spread across the paths.`
- Fixes: closing comma for the inserted phrase; acorss → across.

**L236**
- From: `This let us analyze certain characstictics and the uncertany of these statistics.`
- To: `This makes it possible to analyse certain characteristics and the uncertainty of these statistics.`
- Fixes: removed "us"; characstictics → characteristics; uncertany → uncertainty.

**L237–241**
- From: `For each state $i$ and path $p$, let the indicator function $\mathds{1}^{(p)}_t(i)$ denote of path $p$ at time $t$ that state $i$ was visited, then we compute the mean observed $\text{CO}_2$ level, the mean drift $y_t - y_{t-1}$ in the state, which shows whether the $\text{CO}_2$ level rises or falls while the room is in the state, and the share of time spent in each state $s$ for each path $p$.`
- To: `For each state $i$ and path $p$, let the indicator function $\mathds{1}^{(p)}_t(i)$ denote whether path $p$ visited state $i$ at time $t$. Then the mean observed $\text{CO}_2$ level, the mean drift $y_t - y_{t-1}$ in the state, which shows whether the $\text{CO}_2$ level rises or falls while the room is in the state, and the share of time spent in each state $s$ for each path $p$ are computed.`
- Fixes: "denote of path p … that state i was visited" → "denote whether path p visited state i"; comma splice split into two sentences; removed "we".

**L247** (end of the `align`)
- From: `\pi^{(p)}_i &= \frac{1}{T} \sum_{t=1}^{T} \mathds{1}^{(p)}_t(i),`
- To: `\pi^{(p)}_i &= \frac{1}{T} \sum_{t=1}^{T} \mathds{1}^{(p)}_t(i).`
- Fixes: the next sentence starts with a capital ("Each statistic"), so the equation should end with a full stop.

**L282** (end of the equation)
- From: `p^{(p)}_i = \frac{n^{(p)}_i}{\sum_{t=1}^{T} \mathds{1}^{(p)}_t(i)},`
- To: `p^{(p)}_i = \frac{n^{(p)}_i}{\sum_{t=1}^{T} \mathds{1}^{(p)}_t(i)}.`
- Fixes: the next sentence starts with a capital ("The mean"), so the equation should end with a full stop.

### Section *Thermal Comfort Curve Sample Estimation Setup*

**L323**
- From: `\section{Thermal Comfort Curve Sample Estimation Setup}`
- To: `\section{Thermal Comfort Curve Sample Size Estimation Setup}`
- Fixes: "Sample Estimation" is missing "Size", which the text and Chapter 6 both use.

**L328–330**
- From: `It is done by simulating $R = 200$ datasets, where each one sample in the dataset is simulated one 30 minute time step at a time from the fitted AR(1)-HMM($\beta$) until it holds $N_{\max} = 300$ feedbacks.`
- To: `It is done by simulating $R = 200$ datasets, where each dataset is simulated one 30-minute time step at a time from the fitted AR(1)-HMM($\beta$) until it holds $N_{\max} = 300$ feedbacks.`
- Fixes: "each one sample in the dataset … until it holds" → "each dataset", which is what "it holds" refers to; hyphen.

**L346**
- From: `\item \textbf{Feedback} Whether feedback is given`
- To: `\item \textbf{Feedback.} Whether feedback is given`
- Fixes: matches the first item's heading ("State and CO₂.").

**L350**
- From: `\item \textbf{Temperature} The indoor temperature`
- To: `\item \textbf{Temperature.} The indoor temperature`
- Fixes: same as above.

**L353–355**
- From: `\item \textbf{Temperautre Vote} Given a feedback and a temperaure of a room, a ordinal logistic model is used to sample a category of the feedback for our occupant. This lets us then determine the amount of category votes needed to estimate the true underlying comfort curve.`
- To: `\item \textbf{Temperature Vote.} Given a feedback and a temperature of a room, an ordinal logistic model is used to sample a category of the feedback for the occupant. This then makes it possible to determine the number of category votes needed to estimate the true underlying comfort curve.`
- Fixes: Temperautre → Temperature; temperaure → temperature; a → an; removed "our/us"; "amount" → "number" (votes are countable).

**L362** (end of `equation*`)
- From: `\underbrace{[23, \infty)}_{\text{opt4}}.`
- To: `\underbrace{[23, \infty)}_{\text{opt4}},`
- Fixes: the sentence continues after the equation ("with the cutoff temperature points …"), so it ends with a comma, not a full stop.

**L365–366**
- From: `The simulatioin is run for with two beta coefficent, namely $\beta = (1, 2)$ to see how the paramitzation affects the uncertainty.`
- To: `The simulation is run with two beta coefficients, namely $\beta = (1, 2)$, to see how the parametrisation affects the uncertainty.`
- Fixes: simulatioin → simulation; removed "for"; coefficent → coefficients (plural); comma after the inserted phrase; paramitzation → parametrisation.

**L367**
- From: `The proberbility of drawing a categori $j$ is then defined as in \ref{eq:ordinal-categori-prob}`
- To: `The probability of drawing a category $j$ is then defined as in \cref{eq:ordinal-categori-prob}.`
- Fixes: proberbility → probability; categori → category; bare `\ref` → `\cref` (as elsewhere); missing full stop.

**L369–372**
- From: `This simulation design makes three simplifying assumptions wich are \\ 1) the temperature is uniform over the range of the cut-points and it does not depend on the state of the room,\\ 2) the decision to give feedback does not depend on the temperature but only on the state in the markov chain \\ 3) Feedback on temperature only depends on the temperature of the room.`
- To: `This simulation design makes three simplifying assumptions, which are: \\ 1) the temperature is uniform over the range of the cut-points and it does not depend on the state of the room,\\ 2) the decision to give feedback does not depend on the temperature but only on the state in the Markov chain, and \\ 3) feedback on temperature only depends on the temperature of the room.`
- Fixes: wich → which (+ comma and colon); markov → Markov; list punctuation (comma + "and"); lowercase "feedback" to match items 1 and 2.

### Section *Coding environment*

**L441–442**
- From: `This section provides a overview of the coding envoriment and the libraries used and why they were choosen.`
- To: `This section provides an overview of the coding environment and the libraries used and why they were chosen.`
- Fixes: a → an; envoriment → environment; choosen → chosen.

**L445**
- From: `The implementation of the HMM models is in Python 3.11 uv \parencite{uv} is used as a package manager.`
- To: `The implementation of the HMM models is in Python 3.11, and uv \parencite{uv} is used as the package manager.`
- Fixes: two sentences ran into each other; added ", and".

**L455–456**
- From: `All model computations, (the emission densities, the transition matrices and the forward algorithm), are written in JAX.`
- To: `All model computations (the emission densities, the transition matrices and the forward algorithm) are written in JAX.`
- Fixes: no commas around a parenthesis.

---

## 6. Chapter 5 – Model Results (`Chapters/05_Results.tex`)

### Chapter introduction

**L3–4**
- From: `Then the working and natural parameters of the choosen model(s) will be presented along a analysis of the dynamics in the states from from the FFBS described in \ref{sec:theory-ffbs}.`
- To: `Then the working and natural parameters of the chosen model(s) will be presented along with an analysis of the dynamics in the states from the FFBS described in Section~\ref{sec:theory-ffbs}.`
- Fixes: choosen → chosen; "along a" → "along with an"; removed repeated "from"; "Section~" before the reference.

### Section *Model Selection & Comparison*

**L9**
- From: `As described in the experimental setup, we fit 4 models with an increasing order of complexity.`
- To: `As described in the experimental setup, 4 models are fitted with an increasing order of complexity.`
- Fixes: removed "we".

**L10**
- From: `Each increase adds a new layer to the structure of the models and capture a new dynamic of the room.`
- To: `Each increase adds a new layer to the structure of the models and captures a new dynamic of the room.`
- Fixes: capture → captures.

### *In-sample comparison*

**L14**
- From: `The following tables pressent in sample fits of our fitted models for state $2$ to $6$.`
- To: `The following table presents the in-sample fits of the fitted models for $2$ to $6$ states.`
- Fixes: only one table follows; pressent → presents; in sample → in-sample (adjective); removed "our"; "state 2 to 6" → "2 to 6 states" (it is the number of states, not state number 2–6).

**L18**
- From: `For state 6, there is no statistically significant evidence that HMM($\beta$) is better than the HMM model.`
- To: `For 6 states, there is no statistically significant evidence that HMM($\beta$) is better than the HMM model.`
- Fixes: "state 6" reads as the sixth state; the 6-state model is meant.

**L18–20**
- From: `We see that for states 5 and 6, the AIC and BIC do not always improve as well when we increase the model complexity, which is an indication that there are too many states in the models.`
- To: `For 5 and 6 states, the AIC and BIC do not always improve as well when the model complexity is increased, which is an indication that there are too many states in the models.`
- Fixes: removed "we" (×2); "states 5 and 6" → "5 and 6 states".

**L20–21**
- From: `Given our likelihood ratio test, it is conclueded that the complexity of the model shold be the AR(1)-HMM($\beta$) model, as this is true across all states in the in sample.`
- To: `Given the likelihood ratio test, it is concluded that the complexity of the model should be the AR(1)-HMM($\beta$) model, as this is true across all numbers of states in sample.`
- Fixes: removed "our"; conclueded → concluded; shold → should; "in the in sample" → "in sample".

**L22**
- From: `Within this model hiearchy, it can be seen that that from the BIC, that the 4 states model are the best.`
- To: `Within this model hierarchy, it can be seen from the BIC that the 4-state model is the best.`
- Fixes: hiearchy → hierarchy; removed the repeated "that"; "4 states model are" → "4-state model is".

**L23–24**
- From: `The AIC, as described in \ref{sec:aic}, does not account for the incresement of parameters in our model, which can lead to overfitting.`
- To: `The AIC, as described in Section~\ref{sec:aic}, does not account for the increase of parameters in the model, which can lead to overfitting.`
- Fixes: "Section~"; incresement → increase; removed "our".

**L24**
- From: `We see that the 6 state model has a worse AIC than the 5 states, whcih also leads to conclude that 6 states is just worse.`
- To: `The 6-state model has a worse AIC than the 5-state model, which also leads to the conclusion that 6 states is just worse.`
- Fixes: removed "we"; hyphen; "the 5 states" → "the 5-state model"; whcih → which; "leads to conclude" → "leads to the conclusion".

**L25**
- From: `It' seen that from the BIC, that the two closes model in the incresement and decreasement of the states are state 3 and 5.`
- To: `It is seen from the BIC that the two closest models when increasing and decreasing the number of states are the 3- and 5-state models.`
- Fixes: "It' seen" → "It is seen"; removed the repeated "that"; closes model → closest models; "incresement and decreasement" (not words) → "increasing and decreasing"; "state 3 and 5" → "the 3- and 5-state models".

### *Out-of-sample comparison*

**L30–31**
- From: `Because in sample fits also denote how well our model explains the data, we also need an out of sample fit, to make sure our model havent just "remembered" outliers with it states.`
- To: ``Because in-sample fits also denote how well the model explains the data, an out-of-sample fit is also needed to make sure the model has not just ``remembered'' outliers with its states.``
- Fixes: hyphens; removed "our/we"; havent → has not; it → its; LaTeX quotes ` ``…'' ` (straight `"` prints wrong in LaTeX). Check the meaning: "also denote" may have been meant as "only denote".

**L34**
- From: `Figure ~\ref{tab:forecast_comparison_room_015_calibrated_anchor_val} present the forecast metrics for the`
- To: `Table~\ref{tab:forecast_comparison_room_015_calibrated_anchor_val} presents the forecast metrics for the`
- Fixes: it is a table; removed the space before `~`; present → presents.

**L35**
- From: `which corresponds to a range of $30$min to $4$ hours.`
- To: `which correspond to a range of $30$ minutes to $4$ hours.`
- Fixes: "which" refers to the horizons (plural); "30min" → "30 minutes", to match "4 hours".

**L38**
- From: `In genereal across the horizons, when increasing the model complexity, the predictive metrics alsways becomes better.`
- To: `In general, across the horizons, when increasing the model complexity, the predictive metrics always become better.`
- Fixes: genereal → general (+ comma); alsways → always; becomes → become.

**L39–40**
- From: `We can see, that adding the autoregressive term drasitccally improve the preditvie metrics across all horizons compared to the HMM($\beta$) and HMM models. This is a indications that the model is indeed modelled by a AR(1) process.`
- To: `Adding the autoregressive term drastically improves the predictive metrics across all horizons compared to the HMM($\beta$) and HMM models. This is an indication that the data is indeed modelled by an AR(1) process.`
- Fixes: removed "We can see, that"; drasitccally → drastically; improve → improves; preditvie → predictive; "a indications" → "an indication"; a → an; "the model is modelled" → "the data is modelled" (a model cannot be modelled by a process; check this matches what you meant).

**L41–43**
- From: `Comparing AR(1)-HMM and AR(1)-HMM($\beta$) across the horizons, hte predictive metrics are almost the same up to horizon 2. This tells us that so far, the change in co2 is only modelled by the AR(1) process, wich makes sense because as this captures the current dynamics and occupant behavour and this weights more than the covariates.`
- To: `Comparing AR(1)-HMM and AR(1)-HMM($\beta$) across the horizons, the predictive metrics are almost the same up to horizon 2. This shows that so far, the change in $\text{CO}_2$ is only modelled by the AR(1) process, which makes sense, as this captures the current dynamics and occupant behaviour, and this weighs more than the covariates.`
- Fixes: hte → the; "tells us" → "shows"; CO₂; wich → which; "because as" → ", as"; behavour → behaviour; weights → weighs.

**L43–44**
- From: `However, from $h=4$ to $h=8$, we see that the AR(1)-HMM($\beta$) starts outpreforming the AR(1)-HMM model.`
- To: `However, from $h=4$ to $h=8$, the AR(1)-HMM($\beta$) starts outperforming the AR(1)-HMM model.`
- Fixes: removed "we see that"; outpreforming → outperforming.

**L44**
- From: `This tells us that on a longer forecast horizon, the covariates models the room dynamics.`
- To: `This shows that on a longer forecast horizon, the covariates model the room dynamics.`
- Fixes: "tells us" → "shows"; models → model.

**L44–45**
- From: `This also makes sense, as on generel in a longer forecast horizons, the ocupant behvaour of the room has shifted.`
- To: `This also makes sense, as in general, on longer forecast horizons, the occupant behaviour of the room has shifted.`
- Fixes: "on generel" → "in general"; "in a longer … horizons" → "on longer … horizons"; ocupant → occupant; behvaour → behaviour.

**L45–47**
- From: `The predictive metrics therefore indicate that the best model is again AR(1)-HMM($\beta$), as it prefroms the same on shorted horizons than HMM($\beta$), but better than all the other models on the longer horizons.`
- To: `The predictive metrics therefore indicate that the best model is again AR(1)-HMM($\beta$), as it performs the same on shorter horizons as HMM($\beta$), but better than all the other models on the longer horizons.`
- Fixes: prefroms → performs; shorted → shorter; "the same … than" → "the same … as". Check: the paragraph above compares it with **AR(1)-HMM** on the short horizons, so "HMM($\beta$)" may be a typo.

**L49**
- From: `Within the model AR(1)-HMM($\beta$), the $2,3$ and $4$ states preform the best on predictive metrics.`
- To: `Within the model AR(1)-HMM($\beta$), the $2$, $3$ and $4$ states perform the best on the predictive metrics.`
- Fixes: preform → perform; added "the".

**L49–50**
- From: `We see for the $s=5$ states, that on $h=8$, it acually has the worst MAPE score $4\%$ points.`
- To: `For $s=5$ states, at $h=8$, the model actually has the worst MAPE score, by about $4\%$ points.`
- Fixes: removed "we"; acually → actually; added "by about" so the number reads as a margin (in the table, 23.60 vs ≈19–20.7 for the others).

**L50**
- From: `Looking the theRMSE, the 2 states preform almost the same on the predictive metrics as the 3 and 4 states.`
- To: `Looking at the RMSE, the 2 states perform almost the same on the predictive metrics as the 3 and 4 states.`
- Fixes: "Looking the theRMSE" → "Looking at the RMSE"; preform → perform.

**L51–52**
- From: `We see that the 3 states preform the best on $h=6$ compared to the 4 state, but the 4 states preform better on $h=8$.`
- To: `The 3 states perform the best on $h=6$ compared to the 4 states, but the 4 states perform better on $h=8$.`
- Fixes: removed "we"; preform → perform (×2); "4 state" → "4 states".

**L54–55**
- From: `Because the 4 states best explain the traning data and is one of the best preforming models on the horizons, we will chose this model as a candidate for explaing the rooms dynamics.`
- To: `Because the 4-state model best explains the training data and is one of the best performing models on the horizons, this model is chosen as a candidate for explaining the room's dynamics.`
- Fixes: "4 states … explain … and is" → "4-state model … explains … and is"; traning → training; preforming → performing; removed "we will chose"; explaing → explaining; rooms → room's.

**L55–56**
- From: `The second model we will choose as a candita is the 3 states, as it exlained the training data almost as well as the 5 states, but preformed the same as the 4 states on predictive metrics.`
- To: `The second model chosen as a candidate is the 3-state model, as it explained the training data almost as well as the 5-state model, but performed the same as the 4-state model on the predictive metrics.`
- Fixes: removed "we will choose"; candita → candidate; exlained → explained; preformed → performed; "the 3 states" → "the 3-state model" (it is one model).

### *Comparing 3 and 4 states for the AR(1)-HMM(β)*

**L61**
- From: `We now want to look at the residuals of our models on the training data and our validation data.`
- To: `The residuals of the models on the training data and the validation data are now examined.`
- Fixes: removed "we/our".

**L64–65**
- From: `Figure ~\ref{fig:room_015_ar1_hmm_beta_residuals_qq} shows the forecast pseudo residuals on both the training and validation data, to see how well our model explain an insample data set and a out of sample dataset.`
- To: `Figure~\ref{fig:room_015_ar1_hmm_beta_residuals_qq} shows the forecast pseudo-residuals on both the training and validation data, to see how well the models explain an in-sample dataset and an out-of-sample dataset.`
- Fixes: space before `~`; pseudo-residuals (as in Ch. 4); "our model explain" → "the models explain"; insample → in-sample; "data set" → "dataset"; a → an; hyphens.

**L66**
- From: `We can see that the 4 state model explain the dataset best in sample and out of sample.`
- To: `The 4-state model explains the dataset best in sample and out of sample.`
- Fixes: removed "we"; hyphen; explain → explains.

**L66–67**
- From: `The 3 state model seems to miss capturing the more extrame values compared to the 4 states, only seem to miss capturing the higher extreme values.`
- To: `The 3-state model seems to miss capturing the more extreme values compared to the 4-state model, which only seems to miss capturing the higher extreme values.`
- Fixes: hyphen; extrame → extreme; "the 4 states, only seem" → "the 4-state model, which only seems" (the second clause had no subject).

**L67–68**
- From: `This tells us that model 4 explains both in sample and out of sample data best.`
- To: `This shows that the 4-state model explains both in-sample and out-of-sample data best.`
- Fixes: "tells us" → "shows"; "model 4" → "the 4-state model"; hyphens (adjectives before "data").

**L71**
- From: `shows the autocorrelation in the forecast pseudo residuals for both the traning and validation dataset.`
- To: `shows the autocorrelation in the forecast pseudo-residuals for both the training and validation datasets.`
- Fixes: pseudo-residuals; traning → training; dataset → datasets.

**L75–76**
- From: `but there seem to be some cycle left in the residuals, as for all 4 subplots, the 47 acf lag is outside it confidence band.`
- To: `but there seems to be some cycle left in the residuals, as for all 4 subplots, the ACF at lag 47 is outside its confidence band.`
- Fixes: seem → seems; "the 47 acf lag" → "the ACF at lag 47"; it → its.

**L76–77**
- From: `We see that the autocorrelation in the training data is the same as in the validation data.`
- To: `The autocorrelation in the training data is the same as in the validation data.`
- Fixes: removed "we".

**L80–81**
- From: `Both models preforms the same on the predictive metrics in Table~\ref{tab:forecast_comparison_room_015_calibrated_anchor_val} for the AR(1)-HMM($\beta$) models for states 3 and 4.`
- To: `Both models perform the same on the predictive metrics in Table~\ref{tab:forecast_comparison_room_015_calibrated_anchor_val} for the AR(1)-HMM($\beta$) models with 3 and 4 states.`
- Fixes: preforms → perform; "for states 3 and 4" → "with 3 and 4 states".

**L81–83**
- From: `In Table~\ref{tab:model_comparison_room_015_calibrated_anchor}, its seen that the test-statistics almost always favor the more complex model, and that within the AR(1)-HMM($\beta$) models, the 4 states is the best in the BIC statistics, which also penalizy the number of parameters.`
- To: `In Table~\ref{tab:model_comparison_room_015_calibrated_anchor}, it is seen that the test statistics almost always favour the more complex model, and that within the AR(1)-HMM($\beta$) models, the 4-state model is the best in the BIC statistic, which also penalises the number of parameters.`
- Fixes: its → it is; test-statistics → test statistics (noun, no hyphen); favor → favour; "the 4 states is" → "the 4-state model is"; statistics → statistic (one BIC); penalizy → penalises.

**L83**
- From: `The 3 state model is second closes to the best explainng model.`
- To: `The 3-state model is the second closest to the best explaining model.`
- Fixes: hyphen; added "the"; closes → closest; explainng → explaining.

**L83–85**
- From: `In the QQ-plots of the forecast pseud residuals in Figure~\ref{fig:room_015_ar1_hmm_beta_residuals_qq}, it's seen that state 4 explains the traning data very well, and that the 3 states miss some lower outliers, whcih can be due to sudden drops in the co2 levels.`
- To: `In the QQ-plots of the forecast pseudo-residuals in Figure~\ref{fig:room_015_ar1_hmm_beta_residuals_qq}, it is seen that the 4-state model explains the training data very well, and that the 3-state model misses some lower outliers, which can be due to sudden drops in the $\text{CO}_2$ levels.`
- Fixes: pseud residuals → pseudo-residuals; it's → it is; "state 4" → "the 4-state model"; traning → training; "the 3 states miss" → "the 3-state model misses"; whcih → which; CO₂.

**L85–86**
- From: `In the validation QQ-plot, it's shown that the 4 states again capure the data a bit better compared to the 3 states, but both seems to miss sudden rises in the co2 levels.`
- To: `In the validation QQ-plot, it is shown that the 4-state model again captures the data a bit better compared to the 3-state model, but both seem to miss sudden rises in the $\text{CO}_2$ levels.`
- Fixes: it's → it is; "4 states … capure" → "4-state model … captures"; seems → seem; CO₂.

**L86–89**
- From: `The autorccorelation plot in Figure~\ref{fig:room_015_ar1_hmm_beta_residuals_acf} tells us that the models capture the same temporal dynamics in the data, but seems to not capture all, as there is more than the expected number of algs outside the confidence band, and there seems to be a patteren for every around 24 hours, where the lag becomes significant again.`
- To: `The autocorrelation plot in Figure~\ref{fig:room_015_ar1_hmm_beta_residuals_acf} shows that the models capture the same temporal dynamics in the data, but seem not to capture all of them, as there are more than the expected number of lags outside the confidence band, and there seems to be a pattern around every 24 hours, where the lag becomes significant again.`
- Fixes: autorccorelation → autocorrelation; "tells us" → "shows"; seems → seem (models); "capture all" → "capture all of them"; is → are; algs → lags; patteren → pattern; "for every around" → "around every".

**L90–91**
- From: `Due to model 3 and 4 preforming the same on the predictive metrics and they both capture the same amount of temporal dynamics in the data, we will move on with both models and inspect the working and natural parameters of both.`
- To: `Because the 3- and 4-state models perform the same on the predictive metrics and both capture the same amount of temporal dynamics in the data, both models are carried forward, and the working and natural parameters of both are inspected.`
- Fixes: "Due to … preforming … and they both capture" did not fit together (rewritten as a "because" clause); preforming → perform; removed "we".

**L94–95**
- From: `To make a final comparison of the models, we will look at the test predictive metrics to check that the models can indeed be compared.`
- To: `To make a final comparison of the models, the predictive metrics on the test set are examined to check that the models can indeed be compared.`
- Fixes: removed "we".

**L97–98**
- From: `In Table~\ref{tab:test_metrics_room_015_calibrated_anchor} the horizon predictions are shown on the test set for the model AR(1)-HMM($\beta$) for state 3 and 4.`
- To: `In Table~\ref{tab:test_metrics_room_015_calibrated_anchor}, the horizon predictions are shown on the test set for the model AR(1)-HMM($\beta$) with 3 and 4 states.`
- Fixes: comma after the opening phrase; "for state 3 and 4" → "with 3 and 4 states".

**L98–99**
- From: `It can be seen, that the 3 states mainly preform better on the predictive metrics.`
- To: `It can be seen that the 3 states mainly perform better on the predictive metrics.`
- Fixes: no comma before "that"; preform → perform.

**L99**
- From: `and the 3 model is slightly better in the $h=6$ horizon.`
- To: `and the 3-state model is slightly better at the $h=6$ horizon.`
- Fixes: "3 model" → "3-state model"; in → at.

**L100–101**
- From: `the models seems to preform worse in the MAPE metrics, but better on the RMSE metric`
- To: `the models seem to perform worse on the MAPE metric, but better on the RMSE metric`
- Fixes: seems → seem; preform → perform; "in the MAPE metrics" → "on the MAPE metric" (same form as "on the RMSE metric"). Note: the red question in brackets on this line was left as it is.

### Section *AR(1)-HMM(β) with 3 states*

**L105–106**
- From: `This section present the natural parameters of the choosen models and their interpretability.`
- To: `This section presents the natural parameters of the chosen models and their interpretability.`
- Fixes: present → presents; choosen → chosen.

#### *Emission parameters*

**L108–109**
- From: `Due to the constraints on our proberbility tranisition matrix and label swiching in the optimizer, we have transformed our working parameters such that we have avoided label witching and removed the constrants.`
- To: `Due to the constraints on the probability transition matrix and label switching in the optimiser, the working parameters have been transformed such that label switching is avoided and the constraints are removed.`
- Fixes: removed "our/we" (×4); proberbility → probability; tranisition → transition; swiching/witching → switching; optimizer → optimiser; constrants → constraints.

**L112**
- From: `In Tabel~\ref{tab:params_working_emission_room_015_calibrated_anchor_ar1_hmm_beta_1_K3}, the emission working parameters`
- To: `In Table~\ref{tab:params_working_emission_room_015_calibrated_anchor_ar1_hmm_beta_1_K3}, the emission working parameters`
- Fixes: Tabel → Table.

**L115–116**
- From: `we see that none of log difference in the my values is negative, meaning that there is difference in the mean of the states.`
- To: `none of the log differences in the $\mu$ values is negative, meaning that there is a difference in the means of the states.`
- Fixes: removed "we see that"; "none of log difference" → "none of the log differences"; "my" → "$\mu$" (typo); "is difference" → "is a difference"; mean → means.

**L116–117**
- From: `Its also clear that there is a difference in the distance between the means, as the distnace between means from state 2 to 3 is larger.`
- To: `It is also clear that there is a difference in the distance between the means, as the distance between the means from state 2 to 3 is larger.`
- Fixes: Its → It is; distnace → distance; added "the".

**L117**
- From: `We see that state 1 mean sits close to the outside co2 with around 100pm difference.`
- To: `The state 1 mean sits close to the outside $\text{CO}_2$ level, with a difference of around 100 ppm.`
- Fixes: removed "we see that"; added "The"; CO₂; "100pm" → "100 ppm"; "with around 100 ppm difference" → "with a difference of around 100 ppm".

**L117**
- From: `It's seen that none of the working paramers sit close to a boundary.`
- To: `It is seen that none of the working parameters sit close to a boundary.`
- Fixes: It's → It is; paramers → parameters.

**L119–120**
- From: `In Figure~\ref{tab:params_emission_room_015_calibrated_anchor_ar1_hmm_beta_1_K3}, the natural parameters are presented with CI and the marginal standard deviation of the state dependent emission distributions.`
- To: `In Table~\ref{tab:params_emission_room_015_calibrated_anchor_ar1_hmm_beta_1_K3}, the natural parameters are presented with CIs and the marginal standard deviation of the state-dependent emission distributions.`
- Fixes: Figure → Table; CI → CIs; state-dependent (hyphen).

**L121**
- From: `When looking at the natural parameters, state 1 is intepreted as a steady state. The wald CI around the mean`
- To: `When looking at the natural parameters, state 1 is interpreted as a steady state. The Wald CI around the mean`
- Fixes: intepreted → interpreted; wald → Wald (proper name).

**L122–123**
- From: `and the estimated standard devation is also very small. The marginal standard devation is also small compared to the mean, and we see that with 2 standard deviations, most of the proberbility mass lies in the range of $(376\text{;}652)$.`
- To: `and the estimated standard deviation is also very small. The marginal standard deviation is also small compared to the mean, and with 2 standard deviations, most of the probability mass lies in the range of $(376\text{;}652)$.`
- Fixes: devation → deviation (×2); removed "we see that"; proberbility → probability.

**L123–124**
- From: `we see that the state is concetrated on the lower co2 levels capture when the rooms more steady.`
- To: `The state is concentrated on the lower $\text{CO}_2$ levels captured when the room is more steady.`
- Fixes: lowercase start + "we see that" → "The state"; concetrated → concentrated; CO₂; capture → captured; "the rooms more steady" → "the room is more steady".

**L124–125**
- From: `This also shows in the high phi value, meaning this can be interpretened as a closed door state.`
- To: `This also shows in the high phi value, meaning this can be interpreted as a closed-door state.`
- Fixes: interpretened → interpreted; closed-door (hyphen).

**L125**
- From: `For state 2 we see a mugh higher mean. but also a much higher marginal standard devation.`
- To: `State 2 has a much higher mean, but also a much higher marginal standard deviation.`
- Fixes: removed "we see"; mugh → much; full stop in the middle of the sentence → comma; devation → deviation.

**L125–126**
- From: `Most of its proberbility mass lies in the range of $(819;2919)$ wich is a very volatile state.`
- To: `Most of its probability mass lies in the range of $(819;2919)$, which makes it a very volatile state.`
- Fixes: proberbility → probability; wich → which (+ comma); "which is a … state" → "which makes it a … state" (a range is not a state).

**L126–127**
- From: `The lower phi value is 0.86 and its wald CI is not overlapping with any of the other states, which means that this is a indications of increse in air change for this room.`
- To: `The lower phi value is 0.86, and its Wald CI does not overlap with those of any of the other states, which is an indication of an increase in air change for this room.`
- Fixes: comma before "and"; wald → Wald; "is not overlapping with any of the other states" → "does not overlap with those of any of the other states"; "which means that this is a indications of increse" → "which is an indication of an increase".

**L127–128**
- From: `This state will can then be interpretated as a state which contains a open door or window for some period of time.`
- To: `This state can then be interpreted as a state which contains an open door or window for some period of time.`
- Fixes: removed "will"; interpretated → interpreted; a → an.

**L128–129**
- From: `The last state, state 3, containt a very high co2 level, whcih is a bit odd.`
- To: `The last state, state 3, contains a very high $\text{CO}_2$ level, which is a bit odd.`
- Fixes: containt → contains; CO₂; whcih → which.

**L129–130**
- From: `Looking at the marginal standard devation also, most of the proberbility mass would lay in the range of $(4994;6646)$, which again is very high.`
- To: `Looking at the marginal standard deviation also, most of the probability mass would lie in the range of $(4994;6646)$, which again is very high.`
- Fixes: devation → deviation; proberbility → probability; lay → lie.

**L130–132**
- From: `We notice the standard devation is much lower in the last state even tough we would expect more erradic readings in state with higher co2, and espcially in a state with so high co2 mean, as this indicates that there is severel people present in the rooom and that the productin rate is high.`
- To: `The standard deviation is much lower in the last state, even though more erratic readings would be expected in a state with higher $\text{CO}_2$, and especially in a state with such a high $\text{CO}_2$ mean, as this indicates that there are several people present in the room and that the production rate is high.`
- Fixes: removed "we notice/we would expect"; devation → deviation; "even tough" → ", even though"; erradic → erratic; "in state" → "in a state"; espcially → especially; "so high co2 mean" → "such a high CO₂ mean"; "there is severel" → "there are several"; rooom → room; productin → production.

#### *Transition parameters*

**L136–137**
- From: `In Figure~\ref{tab:params_working_transition_room_015_calibrated_anchor_ar1_hmm_beta_1_K3}, the working parameters of the the tranistion matrix is presetned.`
- To: `In Table~\ref{tab:params_working_transition_room_015_calibrated_anchor_ar1_hmm_beta_1_K3}, the working parameters of the transition matrix are presented.`
- Fixes: Figure → Table; "the the" → "the"; tranistion → transition; "is presetned" → "are presented".

**L137–138**
- From: `What is quicly notices is that the tranisition for state 3 to 1 sits at the boudary of our constraint, and the wald CI should there be ignored, as there are small to no cuvature in the objective function in this direction.`
- To: `What is quickly noticed is that the transition from state 3 to 1 sits at the boundary of the constraint, and the Wald CI should therefore be ignored, as there is little to no curvature in the objective function in this direction.`
- Fixes: quicly notices → quickly noticed; tranisition → transition; for → from; boudary → boundary; removed "our"; wald → Wald; there → therefore; "there are small to no cuvature" → "there is little to no curvature".

**L138–139**
- From: `This also aplies for state 2 to 3, as this have a -53 negative logits.`
- To: `This also applies to state 2 to 3, as this has a negative logit of $-53$.`
- Fixes: aplies → applies; for → to; have → has; "a -53 negative logits" → "a negative logit of $-53$".

**L140**
- From: `We see that most of our beta parameters is containing zero in its wald CI. all the off days contains zero in its wald ci,`
- To: `Most of the beta parameters contain zero in their Wald CI. All the off-day parameters contain zero in their Wald CI,`
- Fixes: removed "we see/our"; "is containing … its" → "contain … their"; lowercase start of sentence; "the off days contains" → "the off-day parameters contain"; wald ci → Wald CI.

**L141**
- From: `which would tells us that there is a indication that the base logits already model the off days.`
- To: `which is an indication that the base logits already model the off days.`
- Fixes: "would tells us that there is a indication" → "is an indication" (removes "us" and the grammar error).

**L141–142**
- From: `For our working hours, the only tranisitions, that do not contain 0 in their wald CIs, is state 1 to 3 and 2 to 1.`
- To: `For the working hours, the only transitions that do not contain 0 in their Wald CIs are state 1 to 3 and 2 to 1.`
- Fixes: our → the; tranisitions → transitions; no commas around the restrictive "that" clause; wald → Wald; is → are.

**L142–143**
- From: `Here, the log odds increase going out of the state to state 3, and decrease for gout out of state 2 to 1.`
- To: `Here, the log-odds increase for going out of state 1 to state 3, and decrease for going out of state 2 to 1.`
- Fixes: log odds → log-odds (as in Ch. 3); "increase going" → "increase for going" (same form as the second half); "the state" → "state 1"; gout → going.

**L143**
- From: `This tells us that the chain wants to move to state 2 and be more likely to state in 2 of working hours.`
- To: `This shows that the chain wants to move to state 2 and is more likely to stay in state 2 during working hours.`
- Fixes: "tells us" → "shows"; be → is; "to state in 2 of working hours" → "to stay in state 2 during working hours".

**L148–149**
- From: `In Figure~\ref{tab:params_transition_room_015_calibrated_anchor_ar1_hmm_beta_1_K3}, the natural parameters is shown of the tranistiion matrix for the $K=3$ states.`
- To: `In Table~\ref{tab:params_transition_room_015_calibrated_anchor_ar1_hmm_beta_1_K3}, the natural parameters of the transition matrix are shown for $K=3$ states.`
- Fixes: Figure → Table; "parameters is shown of the …" → "parameters of the … are shown"; tranistiion → transition; removed "the" before $K=3$.

**L149**
- From: `Starting off with the base logits, we see that the chain almost certanily stay in state 1.`
- To: `Starting off with the base logits, the chain almost certainly stays in state 1.`
- Fixes: removed "we see that"; certanily → certainly; stay → stays.

**L150**
- From: `If it moves to state 2 or 3, it quickly, with in a few steps, move 1 state down.`
- To: `If it moves to state 2 or 3, it quickly, within a few steps, moves 1 state down.`
- Fixes: "with in" → "within"; move → moves.

**L150–152**
- From: `We also notice that moving from state 2 to 3 is zero, and state 3 to 1 is also zero, meaning that you can only enter state 3 from state 1, and you can only move from state 3 to 1 trough state 2.`
- To: `The probability of moving from state 2 to 3 is zero, and from state 3 to 1 is also zero, meaning that state 3 can only be entered from state 1, and the chain can only move from state 3 to 1 through state 2.`
- Fixes: removed "we/you"; "moving … is zero" → "the probability of moving … is zero"; trough → through.

**L152**
- From: `As presente in (REF TO EMISSION PARAMETER SECTION), state 2 is volatile,`
- To: `As presented in (REF TO EMISSION PARAMETER SECTION), state 2 is volatile,`
- Fixes: presente → presented.

**L153–154**
- From: `We will not look at the off days, as we cannot say that there is a difference between these parameters and the base tranisition matrix.`
- To: `The off days will not be examined, as it cannot be said that there is a difference between these parameters and the base transition matrix.`
- Fixes: removed "we" (×2); tranisition → transition.

**L154**
- From: `However, looking at the working hours, we see a shift in the proberbilty of tranisiting.`
- To: `However, looking at the working hours, there is a shift in the probability of transitioning.`
- Fixes: removed "we see"; proberbilty → probability; tranisiting → transitioning.

**L155**
- From: `It becomes much more likely to go grom state 1 to 3, and there is a increase in the proberbility of staying in state 3 compared to the base transition.`
- To: `It becomes much more likely to go from state 1 to 3, and there is an increase in the probability of staying in state 3 compared to the base transition.`
- Fixes: grom → from; a → an; proberbility → probability.

**L156**
- From: `There is also a increate in the proberbility of staying in state 2, as there is a decrease from going to state 1 from 2.`
- To: `There is also an increase in the probability of staying in state 2, as there is a decrease in going from state 2 to state 1.`
- Fixes: "a increate" → "an increase"; proberbility → probability; "a decrease from going to state 1 from 2" → "a decrease in going from state 2 to state 1".

**L156–159**
- From: `This tells us that there is a higher chance og foing to state 3 from 1, in state 3 we cant say if there is a change in the transition proberbilities, as those beta coefficients contained 0 in their Wald CI, but there is a increase in staying  state 2 and a lower proerbility of going to state 1.`
- To: `This shows that there is a higher chance of going to state 3 from 1. In state 3, it cannot be said whether there is a change in the transition probabilities, as those beta coefficients contained 0 in their Wald CI, but there is an increase in staying in state 2 and a lower probability of going to state 1.`
- Fixes: "tells us" → "shows"; "og foing" → "of going"; comma splice → two sentences; removed "we cant"; proberbilities → probabilities; a → an; "staying  state 2" → "staying in state 2"; proerbility → probability.

#### *State dynamics*

**L163–164**
- From: `Trough our Monte Carlo simulation desribed in sec.~\ref{sec:ffbs-setup}, some summary statistics has been compauted to analyze the observed co2 valus associated with each state.`
- To: `Through the Monte Carlo simulation described in Section~\ref{sec:ffbs-setup}, some summary statistics have been computed to analyse the observed $\text{CO}_2$ values associated with each state.`
- Fixes: Trough → Through; our → the; desribed → described; sec. → Section; has → have; compauted → computed; analyze → analyse; CO₂; valus → values.

**L165–166**
- From: `shows us the observed CO2 mean trough the process and the mean drift with quantiles in our states.`
- To: `shows the observed $\text{CO}_2$ mean through the process and the mean drift with quantiles in the states.`
- Fixes: removed "us/our"; CO₂; trough → through.

**L166–167**
- From: `is computed from the posteiour distribution, its descirbes our emission sequence and their underlying paths.`
- To: `is computed from the posterior distribution, it describes the emission sequence and its underlying paths.`
- Fixes: posteiour → posterior; "its descirbes" → "it describes"; our → the; their → its (one sequence).

**L167–168**
- From: `What we see is that for state 1, the Mean CO2 is actually much higher than the estimated $\mu$ value, and the mean drift is negative with a very little positive drift at the $Q_{0.75}$ qantile.`
- To: `For state 1, the mean $\text{CO}_2$ is actually much higher than the estimated $\mu$ value, and the mean drift is negative, with a very small positive drift at the $Q_{0.75}$ quantile.`
- Fixes: removed "What we see is that"; Mean → mean; CO₂; "very little positive drift" → "very small positive drift"; qantile → quantile.

**L168–169**
- From: `This tells us that state 1 is mainly a empty room and steade room, and enter the state from a higher co2 state.`
- To: `This shows that state 1 is mainly an empty and steady room, which is entered from a higher $\text{CO}_2$ state.`
- Fixes: "tells us" → "shows"; a → an; "empty room and steade room" → "empty and steady room"; "and enter the state from" had no subject → "which is entered from"; CO₂.

**L169–170**
- From: `From the drift, we also see that most of the change in co2 is little negative, which again advocates for a empty room with a closed door.`
- To: `From the drift, it is also seen that most of the change in $\text{CO}_2$ is slightly negative, which again advocates for an empty room with a closed door.`
- Fixes: removed "we"; CO₂; "little negative" → "slightly negative"; a → an.

**L170–171**
- From: `This state also sometomes seems to contain a little occupancy, as there is production of co2 that is higher than the air change in the room.`
- To: `This state also sometimes seems to contain a little occupancy, as there is production of $\text{CO}_2$ that is higher than the air change in the room.`
- Fixes: sometomes → sometimes; CO₂.

**L172–173**
- From: `The mean observed co2 values in state 2 and 3 is very interesting, as they are almost the same, even tough state 3 had a much higher estomated mean in`
- To: `The mean observed $\text{CO}_2$ values in states 2 and 3 are very interesting, as they are almost the same, even though state 3 had a much higher estimated mean in`
- Fixes: CO₂; state → states; is → are; tough → though; estomated → estimated.

**L174**
- From: `The range of the observed co2 values is almost the same, so what differentiates is in wich way the place the distribution of the state.`
- To: `The range of the observed $\text{CO}_2$ values is almost the same, so what differentiates them is in which way they place the distribution of the state.`
- Fixes: CO₂; added the object "them"; wich → which; "the place" → "they place".

**L175**
- From: `the mean co2 siths closed to the estimated mean $\mu_2 \approx 1870$.`
- To: `the mean $\text{CO}_2$ sits close to the estimated mean $\mu_2 \approx 1870$.`
- Fixes: CO₂; siths → sits; closed → close.

**L176**
- From: `With a phi value of $\phi_2 = 0.86$, this gives us a mean value in the distribution of`
- To: `With a phi value of $\phi_2 = 0.86$, this gives a mean value in the distribution of`
- Fixes: removed "us".

**L181–182**
- From: `As this is almost the same as the mean co2, this indicates that the room has found a equilibrum state here, were there is some open door perhaps that compensates for the production.`
- To: `As this is almost the same as the mean $\text{CO}_2$, this indicates that the room has found an equilibrium state here, where there is perhaps some open door that compensates for the production.`
- Fixes: CO₂; "a equilibrum" → "an equilibrium"; were → where; moved "perhaps" before "some open door".

**L183–184**
- From: `State 3 mayli containts postive drifts in CO2, meaning this is a build up state for the CO2 rooms.`
- To: `State 3 mainly contains positive drifts in $\text{CO}_2$, meaning this is a build-up state for the $\text{CO}_2$ in the room.`
- Fixes: mayli → mainly; containts → contains; postive → positive; CO₂; build up → build-up (adjective); "for the CO2 rooms" → "for the CO₂ in the room".

**L184**
- From: `The range here would then indicate that state 3 definitely has occupancy given the model assumptions are true.`
- To: `The range here would then indicate that state 3 definitely has occupancy, given that the model assumptions are true.`
- Fixes: comma + "given that".

**L187–188**
- From: `both the off days and working hours are presented as mean proberbilites over the sampled paths.`
- To: `both the off days and working hours are presented as mean probabilities over the sampled paths.`
- Fixes: proberbilites → probabilities.

**L188–189**
- From: `In sub-figure~\ref{fig:room_015_ar1_hmm_beta_daily_states_K3_working}, we see that the proberbility if being in state 1 drops around the start of the day and rises quickly at arund 16.`
- To: `In Subfigure~\ref{fig:room_015_ar1_hmm_beta_daily_states_K3_working}, the probability of being in state 1 drops around the start of the day and rises quickly at around 16.`
- Fixes: sub-figure → Subfigure (same as L192); removed "we see that"; proberbility → probability; if → of; arund → around.

**L189**
- From: `Close to 18, the proberbilty is already over 0.8.`
- To: `Close to 18, the probability is already over 0.8.`
- Fixes: proberbilty → probability.

**L189–190**
- From: `For Room 3, we see that it rises in the morning till around 10 and slowly decline after this, where at state 2 proberbility rises.`
- To: `For state 3, the probability rises in the morning until around 10 and slowly declines after this, whereas the state 2 probability rises.`
- Fixes: "Room 3" → "state 3" (typo); removed "we see that it" (added "the probability" as the subject); till → until; decline → declines; "where at state 2 proberbility" → "whereas the state 2 probability".

**L190–192**
- From: `This could be explained as over a period of time, were the rooms has risen, the proberbility of it entering a steady state or people leaving the room or having a open door is higher.`
- To: `This could be explained by the fact that over a period of time where the room's $\text{CO}_2$ has risen, the probability of it entering a steady state or people leaving the room or having an open door is higher.`
- Fixes: "explained as" → "explained by the fact that"; were → where; "the rooms has risen" → "the room's CO₂ has risen" (a room cannot rise); proberbility → probability; a → an.

**L192–193**
- From: `Looking at subfigure~\ref{fig:room_015_ar1_hmm_beta_daily_states_K3_off}, itss pretty clear that the chain mainly just stays in state 1.`
- To: `Looking at Subfigure~\ref{fig:room_015_ar1_hmm_beta_daily_states_K3_off}, it is pretty clear that the chain mainly just stays in state 1.`
- Fixes: subfigure → Subfigure; itss → it is.

**L193–194**
- From: `We see a little increase in state 3 around working hours, and this could be explained by that someone has actually worked in the weekend or been there for a short amount of time.`
- To: `There is a small increase in state 3 around working hours, and this could be explained by someone having actually worked at the weekend or been there for a short amount of time.`
- Fixes: removed "we see"; little → small; "explained by that someone has" → "explained by someone having"; "in the weekend" → "at the weekend".

### Section *AR(1)-HMM(β) with 4 states*

**L203**
- From: `This section present the parameters and state dynamics of the same model, but with 4 states.`
- To: `This section presents the parameters and state dynamics of the same model, but with 4 states.`
- Fixes: present → presents.

#### *Emission parameters*

**L206**
- From: `Table~\ref{tab:params_working_emission_room_015_calibrated_anchor_ar1_hmm_beta_1_K4}, the working parameters is presetned.`
- To: `In Table~\ref{tab:params_working_emission_room_015_calibrated_anchor_ar1_hmm_beta_1_K4}, the working parameters are presented.`
- Fixes: added "In"; "is presetned" → "are presented".

**L206–207**
- From: `We see here, that one fo the parameters, the mean value in state 3, sits a the bounday and therefore the wald CI cannot be used.`
- To: `Here, one of the parameters, the mean value in state 3, sits at the boundary, and therefore the Wald CI cannot be used.`
- Fixes: removed "We see"; fo → of; "a the bounday" → "at the boundary"; comma before "and therefore"; wald → Wald.

**L207–209**
- From: `We see that the parameters of the mean is increasing again, besides in state 3, and that the working phi values is again different, besides for state 3 and 4.`
- To: `The parameters of the mean are increasing again, besides in state 3, and the working phi values are again different, besides for states 3 and 4.`
- Fixes: removed "We see that … that"; is → are (×2); state → states.

**L211**
- From: `Table~\ref{tab:params_emission_room_015_calibrated_anchor_ar1_hmm_beta_1_K4} is the working parameters of the room.`
- To: `Table~\ref{tab:params_emission_room_015_calibrated_anchor_ar1_hmm_beta_1_K4} presents the natural parameters of the room.`
- Fixes: "is the … parameters" → "presents the … parameters". Check: this label is the **natural**-parameter table (the working one is described just before), so "working" has been changed to "natural".

**L212**
- From: `We quickly notice the weird states 2 and 3. Bioth have the exact same mean values, but state 2 have a very large marginal standard devation with a compared to its mean.`
- To: `The weird states 2 and 3 are quickly noticed. Both have the exact same mean values, but state 2 has a very large marginal standard deviation compared to its mean.`
- Fixes: removed "We"; Bioth → Both; have → has; devation → deviation; removed stray "with a".

**L213–214**
- From: `We see that with 2 sd range, most of the proberbility mass lies in the range of $(-369;1567)$, which seems to be a all observing state.`
- To: `Within a range of 2 standard deviations, most of the probability mass lies in the range of $(-369;1567)$, which seems to be an all-observing state.`
- Fixes: removed "We see that"; "with 2 sd range" → "within a range of 2 standard deviations"; proberbility → probability; "a all observing" → "an all-observing".

**L214–215**
- From: `State 3 has the same mean, buyt a mch smaller margianl standard devation, so we would expect the emission distribution to have a more dense mass around the mean here.`
- To: `State 3 has the same mean, but a much smaller marginal standard deviation, so the emission distribution would be expected to have a denser mass around the mean here.`
- Fixes: buyt → but; mch → much; margianl → marginal; devation → deviation; removed "we"; "more dense" → "denser".

**L215–217**
- From: `If look at state 4, the mean is very high, much higher than we would expect the room to be in, and most of its mass lies in the range of $(3716;5520)$, which is ofcourse also very high.`
- To: `Looking at state 4, the mean is very high, much higher than the room would be expected to be in, and most of its mass lies in the range of $(3716;5520)$, which is of course also very high.`
- Fixes: "If look at" → "Looking at"; removed "we"; ofcourse → of course.

**L217**
- From: `It seens that state 2, which is the volatile state,`
- To: `It is seen that state 2, which is the volatile state,`
- Fixes: seens → is seen.

#### *Transition parameters*

**L222–223**
- From: `In Table~\ref{tab:params_working_transition_room_015_calibrated_anchor_ar1_hmm_beta_1_K4}, it is seen that most of the Wald CI's , as for the tranistion parameters in K=3, they contain 0 in the $95\% CI's$.`
- To: `In Table~\ref{tab:params_working_transition_room_015_calibrated_anchor_ar1_hmm_beta_1_K4}, it is seen that most of the Wald CIs, as for the transition parameters for $K=3$, contain 0 in the 95\% CIs.`
- Fixes: CI's → CIs (plural, no apostrophe; ×2); removed the space before the comma; tranistion → transition; K=3 in math mode; removed the repeated subject "they"; "CI's" was in math mode (italic), now text.

**L223–224**
- From: `For the off days, only transition $s_3 \rightarrow s_1, s_3 \rightarrow s_4$ is posistive and without 0 in the CI's.`
- To: `For the off days, only the transitions $s_3 \rightarrow s_1$ and $s_3 \rightarrow s_4$ are positive and without 0 in the CIs.`
- Fixes: "only transition … is" → "only the transitions … are"; added "and"; posistive → positive; CI's → CIs.

**L225–226**
- From: `For working hours, only $s_3 \rightarrow s_4, s_4 \rightarrow s_1$ has not 0 in their wald ci. The transition from $s_3$ to $s_4$ is postive and $s_4 \rightarrow s_1$ is negative.`
- To: `For working hours, only $s_3 \rightarrow s_4$ and $s_4 \rightarrow s_1$ do not have 0 in their Wald CIs. The transition from $s_3$ to $s_4$ is positive, and $s_4 \rightarrow s_1$ is negative.`
- Fixes: added "and"; "has not 0" → "do not have 0"; wald ci → Wald CIs; postive → positive; comma before "and".

**L235**
- From: `which fits a empty room on off days.`
- To: `which fits an empty room on off days.`
- Fixes: a → an.

**L239**
- From: `where the CO$_2$ builds up in state 4 and decays trough the volatile state 2, as also seen for $K=3$. The chain seems to be indefferent between`
- To: `where the CO$_2$ builds up in state 4 and decays through the volatile state 2, as also seen for $K=3$. The chain seems to be indifferent between`
- Fixes: trough → through; indefferent → indifferent.

**L240**
- From: `and $s_2$ and $s_3$ is likely to be visited for a few steps`
- To: `and $s_2$ and $s_3$ are likely to be visited for a few steps`
- Fixes: is → are.

#### *State dynamics*

**L245**
- From: `This subsection presents the summary state statistics for 4 states model.`
- To: `This subsection presents the summary state statistics for the 4-state model.`
- Fixes: added "the"; "4 states model" → "4-state model".

**L247–248**
- From: `We can see here, that the mean co2 of the states is higher for state $1,2$ and $3$ compared to the narual parameters of the model,`
- To: `Here, the mean $\text{CO}_2$ of the states is higher for states $1$, $2$ and $3$ compared to the natural parameters of the model,`
- Fixes: removed "We can see"; CO₂; state → states; narual → natural.

**L248–249**
- From: `State 1 has a small mean drift, and the quantiles for the drift is not extreme, so the interpretation of state 1 would be a empty room with a door closed.`
- To: `State 1 has a small mean drift, and the quantiles for the drift are not extreme, so the interpretation of state 1 would be an empty room with a door closed.`
- Fixes: is → are; a → an.

**L249–250**
- From: `State 2 is the volatile state, whcih also shows in the mean drift and the quantiles.`
- To: `State 2 is the volatile state, which also shows in the mean drift and the quantiles.`
- Fixes: whcih → which.

**L250–251**
- From: `This state seems to be entered from higher co2 states, and seems to capture large drifts in the co2. This state would be interpretated as a open window or door state.`
- To: `This state seems to be entered from higher $\text{CO}_2$ states, and seems to capture large drifts in the $\text{CO}_2$. This state would be interpreted as an open window or door state.`
- Fixes: CO₂ (×2); interpretated → interpreted; a → an.

**L251–252**
- From: `State 3 has a smaller mean observed co2 value than state 2, even tough they had the same $\mu$ values, and the quantiles of the drift is both negative and the mean drift is also negative.`
- To: `State 3 has a smaller mean observed $\text{CO}_2$ value than state 2, even though they had the same $\mu$ values, and the quantiles of the drift are both negative, and the mean drift is also negative.`
- Fixes: CO₂; tough → though; is → are; comma between the two clauses.

**L252–253**
- From: `The phi value in state 3 was high as in the other states, so this state could be interpretated as someone just left the room with a door closed.`
- To: `The phi value in state 3 was high, as in the other states, so this state could be interpreted as someone having just left the room with a door closed.`
- Fixes: comma before "as in"; interpretated → interpreted; "as someone just left" → "as someone having just left".

**L253–254**
- From: `State 4 is again a build up state with the highest co2 mean and only positive drifts, so this mean that someone has entered the room.`
- To: `State 4 is again a build-up state with the highest $\text{CO}_2$ mean and only positive drifts, so this means that someone has entered the room.`
- Fixes: build-up; CO₂; mean → means.

**L256–258**
- From: `Figure~\ref{fig:room_015_ar1_hmm_beta_daily_states} is the average state count over the simulations, where Sub Figure~\ref{fig:room_015_ar1_hmm_beta_daily_states_working} is on the working day in the data and Sub Figure~\ref{fig:room_015_ar1_hmm_beta_daily_states_off} is the off days.`
- To: `Figure~\ref{fig:room_015_ar1_hmm_beta_daily_states} shows the average state count over the simulations, where Subfigure~\ref{fig:room_015_ar1_hmm_beta_daily_states_working} is for the working days in the data and Subfigure~\ref{fig:room_015_ar1_hmm_beta_daily_states_off} is for the off days.`
- Fixes: "is the average" → "shows the average"; Sub Figure → Subfigure (×2); "is on the working day" → "is for the working days"; "is the off days" → "is for the off days".

**L258–259**
- From: `Sub Figure~\ref{fig:room_015_ar1_hmm_beta_daily_states_working} confirms the interoreated states from the parameters.`
- To: `Subfigure~\ref{fig:room_015_ar1_hmm_beta_daily_states_working} confirms the interpreted states from the parameters.`
- Fixes: Sub Figure → Subfigure; interoreated → interpreted.

**L259–260**
- From: `We see state 4 rise quicly during the morning and a increse in the decrese in the slope around 16.`
- To: `State 4 rises quickly during the morning, and there is an increase in the decrease in the slope around 16.`
- Fixes: removed "We see"; rise → rises; quicly → quickly; added "there is"; "a increse" → "an increase"; decrese → decrease.

**L260–261**
- From: `State 2, whcih was the volatile state, seems to follow the same patteren as for the 3 states, where is increases during the day.`
- To: `State 2, which was the volatile state, seems to follow the same pattern as for the 3 states, where it increases during the day.`
- Fixes: whcih → which; patteren → pattern; is → it.

**L261**
- From: `The interpreation of state 2 was not howeever seen as a steady room, as it had a large drift.`
- To: `The interpretation of state 2 was, however, not a steady room, as it had a large drift.`
- Fixes: interpreation → interpretation; howeever → however (with commas); removed "seen as" ("The interpretation … was not seen as" said the same thing twice).

**L261–263**
- From: `And due to state 4 being in a higher proberbility, this effectively means that the chain jumps back to state 4, after there a been a higher period of air change in the room (open door/open window).`
- To: `And due to state 4 having a higher probability, this effectively means that the chain jumps back to state 4 after there has been a period of higher air change in the room (open door/open window).`
- Fixes: "being in a higher proberbility" → "having a higher probability"; removed the comma before "after"; "there a been" → "there has been"; "a higher period of air change" → "a period of higher air change".

**L263–264**
- From: `State 2 seems to act as a intermedia state between the volatile and buid up state, where is rises when the day is over. This could be explained by that the room uses it as a state before entering state 1.`
- To: `State 2 seems to act as an intermediate state between the volatile and build-up states, where it rises when the day is over. This could be explained by the room using it as a state before entering state 1.`
- Fixes: "a intermedia" → "an intermediate"; buid up → build-up; state → states; is → it; "explained by that the room uses" → "explained by the room using". Check: the paragraph has already called state 2 the volatile state, so this sentence may be about **state 3**.

**L265–267**
- From: `As presented in Table~\ref{tab:params_emission_room_015_calibrated_anchor_ar1_hmm_beta_1_K4}, state 3s mean was $\mu_3 = 598$ with a $\sigma=28$, where at state 1 gaussian parameters was $\mu_1 = 480$ with $\sigma_1 = 20$. Both states had the same phi values, and we would expect a higher drift in state 3, as the co2 values is higher here, so`
- To: `As presented in Table~\ref{tab:params_emission_room_015_calibrated_anchor_ar1_hmm_beta_1_K4}, state 3's mean was $\mu_3 = 598$ with $\sigma_3 = 28$, whereas the Gaussian parameters of state 1 were $\mu_1 = 480$ with $\sigma_1 = 20$. Both states had the same phi values, and a higher drift would be expected in state 3, as the $\text{CO}_2$ values are higher here, so`
- Fixes: 3s → 3's; "with a $\sigma=28$" → "with $\sigma_3 = 28$" (same form as $\sigma_1$); "where at state 1 gaussian parameters was" → "whereas the Gaussian parameters of state 1 were"; removed "we"; CO₂; is → are. Note: the sentence stops after "so" and needs an ending.

---

## 7. Chapter 6 – Simulation (`Chapters/06_Simulation.tex`)

**L1**
- From: `\chapter{Thermal Comfort Curve sample size estimation}`
- To: `\chapter{Thermal Comfort Curve Sample Size Estimation}`
- Fixes: capitalisation matches the other chapter titles.

**L2–3**
- From: `This chapter will present the feedback estimated per state for the model AR(1)-HMM($\beta$) and use this as the inital parameters to estimte the sample size determination.`
- To: `This chapter will present the feedback estimated per state for the model AR(1)-HMM($\beta$) and use this as the initial parameters for the sample size determination.`
- Fixes: inital → initial; "to estimte the sample size determination" → "for the sample size determination" (one cannot estimate a determination).

**L3–4**
- From: `Given a optimistic underlying model, we will determine how much data is needed before being able to make a estimation of the thermal comfort curve.`
- To: `Given an optimistic underlying model, it will be determined how much data is needed before being able to make an estimate of the thermal comfort curve.`
- Fixes: a → an (×2); removed "we"; estimation → estimate.

---

## 8. Appendix – Proof of the AR(1) representation (`Backmatter/Appendix.tex`)

**L4–5**
- From: `Given our model of the $\text{CO}_2$ dynamics with noise in \cref{eq:sde}, we now want to show that the process can be described as a discrete-time AR(1) process.`
- To: `Given the model of the $\text{CO}_2$ dynamics with noise in \cref{eq:sde}, it will now be shown that the process can be described as a discrete-time AR(1) process.`
- Fixes: removed "our/we".

**L6**
- From: `Firstly, we recognise the diffusion process as an Ornstein-Uhlenbeck process, and the solution`
- To: `Firstly, the diffusion process is recognised as an Ornstein-Uhlenbeck process, and the solution`
- Fixes: removed "we".

**L14**
- From: `\intertext{or, in the second parametrization,}`
- To: `\intertext{or, in the second parametrisation,}`
- Fixes: British spelling.

**L27**
- From: `If we then discretize the process with a time step $\Delta t$, we can write the process as`
- To: `If the process is then discretised with a time step $\Delta t$, it can be written as`
- Fixes: removed "we" (×2); discretize → discretised.

**L33**
- From: `\intertext{where we can split the integral into two parts as}`
- To: `\intertext{where the integral can be split into two parts as}`
- Fixes: removed "we".

**L38**
- From: `\intertext{We can then write out the process as}`
- To: `\intertext{The process can then be written out as}`
- Fixes: removed "we".

**L44**
- From: `\intertext{We see then that}`
- To: `\intertext{It is then seen that}`
- Fixes: removed "we".

**L54**
- From: `We have now shown that the diffusion process is dependent on the previous emission $\tilde{C}_t$.`
- To: `It has now been shown that the diffusion process is dependent on the previous emission $\tilde{C}_t$.`
- Fixes: removed "we".

**L55–56**
- From: `But for it to be an AR(1) process, we need to show that the drift term has mean 0, constant variance and is uncorrelated over time.`
- To: `But for it to be an AR(1) process, it needs to be shown that the drift term has mean 0 and constant variance and is uncorrelated over time.`
- Fixes: removed "we"; the list mixed "has … , … and is …" (now "has mean 0 and constant variance and is …").

**L57–58**
- From: `Let $\Delta t = c \in \mathbb{N}$ be a constant time step and given that $\alpha, t \in \mathbb{R}_{\geq 0}$, then from \cref{eq:ar1-recursion}, we can see that the drift term is given by`
- To: `Let $\Delta t = c \in \mathbb{N}$ be a constant time step, and given that $\alpha, t \in \mathbb{R}_{\geq 0}$, it can be seen from \cref{eq:ar1-recursion} that the drift term is given by`
- Fixes: comma; removed "then … we can see". Note: the equation right after (L60) is unfinished (it ends with `=`).

**L62–63**
- From: `We recognize $e^{-\alpha (t+\Delta t-u)} $ as our stochastic term, which is deterministic, meaning that it is Itô integrable as`
- To: `The function $e^{-\alpha (t+\Delta t-u)} $ is recognised as the stochastic term, which is deterministic, meaning that it is Itô integrable as`
- Fixes: removed "we/our"; recognize → recognised.

**L64–65**
- From: `Therefore, from \textcite[Thm.~1.9.1]{iacus2008}, we now know that the mean of the drift term is`
- To: `Therefore, from \textcite[Thm.~1.9.1]{iacus2008}, it is now known that the mean of the drift term is`
- Fixes: removed "we".

**L86–87**
- From: `We see that the variance is independent of $t$ and that it is constant over time.`
- To: `It is seen that the variance is independent of $t$ and that it is constant over time.`
- Fixes: removed "we".

**L88**
- From: `We now only need to show that the covariance of the drift is 0.`
- To: `It now only remains to show that the covariance of the drift is 0.`
- Fixes: removed "we".

**L89**
- From: `We define the time steps as $t_1, t_2 \in \mathbb{R}_{\geq 0}$ such that`
- To: `The time steps are defined as $t_1, t_2 \in \mathbb{R}_{\geq 0}$ such that`
- Fixes: removed "we".

**L91**
- From: `We then define $e_k$ as the drift term at time $t_k$ such that`
- To: `Then $e_k$ is defined as the drift term at time $t_k$ such that`
- Fixes: removed "we".

**L99–100**
- From: `We now see that the covariance of the drift term is given by, given that $j \neq k$,`
- To: `It is now seen that the covariance of the drift term is given by, for $j \neq k$,`
- Fixes: removed "we"; "given by, given that" → "given by, for" (avoids repeating "given").

**L110–111**
- From: `To compute $\text{Var}(e_k + e_j)$, we write both drift terms as integrals over the same interval $[0, T]$,`
- To: `To compute $\text{Var}(e_k + e_j)$, both drift terms are written as integrals over the same interval $[0, T]$,`
- Fixes: removed "we".

**L145**
- From: `and the discretized process is an AR(1) process.`
- To: `and the discretised process is an AR(1) process.`
- Fixes: British spelling.

---

## 9. Files checked with no changes needed

- `Frontmatter/Abstract.tex` and `Acknowledgements.tex`: still placeholder/template text.
- `Frontmatter/Copyright.tex`, `Frontpage.tex`, `Backmatter/Backpage.tex`: template text only.
- `Chapters/07_Discussion.tex`, `08_Conclusion.tex`, `09_Future_work.tex`: empty.
- Table and figure captions included in the thesis: fine apart from the two hyphen fixes in §0.1. They are script-generated, so their wording also lives in `drivers/`.
