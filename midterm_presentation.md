# Occupancy Detection with Hidden Markov Models: Midterm Progress

## 1. Motivation and question

Ventilation can save energy when a room is empty, but must keep the air fresh when people are there. Many buildings measure temperature and CO₂ but cannot tell directly whether anyone is present. We estimate, minute by minute, whether an office is occupied from sensor readings alone, and ask: **decide right away, or wait a few minutes for more readings?**

## 2. Data

[UCI Occupancy Detection](https://archive.ics.uci.edu/dataset/357/occupancy+detection) [4]: one office in Belgium, February 2015, one reading per minute of temperature, light and CO₂, labelled from time-stamped photos.

| Split | Source | Minutes | Period |
| --- | --- | ---: | --- |
| Fit | `datatraining.txt`, before the cutoff | 6,129 | 4 Feb 17:51 – 8 Feb 23:58 |
| Validation | `datatraining.txt`, from the cutoff | 2,014 | 9 Feb 00:00 – 10 Feb 09:33 |
| Final test | `datatest.txt`, `datatest2.txt` | held out | — |

We split by time because neighbouring minutes are nearly identical, and a random split would leak information. All readings are standardised with the fitting data's mean and standard deviation.

## 3. Related work

- Candanedo and Feldheim [2] built this dataset and compared standard classifiers (LDA, CART, random forests, GBM). They classify each minute from its own readings, and find light the most useful reading.
- Candanedo et al. [3] applied HMMs to occupancy detection in a residential building.
- Our recursions follow Rabiner's HMM tutorial [1].

Our contribution: add memory of earlier minutes, and measure how much waiting helps, especially at arrivals and departures.

## 4. Model and methods

The hidden state $X_t \in \{0 = \text{empty}, 1 = \text{occupied}\}$ follows a two-state Markov chain, because rooms rarely change state from one minute to the next. Given $X_t = i$, the readings follow a Gaussian distribution, $Y_t \mid X_t = i \sim N(\mu_i, \Sigma_i)$, because an occupied room is brighter, warmer and higher in CO₂.

We compare three methods on the same minutes:

| Method | Uses |
| --- | --- |
| Current reading only (IID Gaussian classifier) | this minute's readings |
| Decide now (HMM filtering) | + belief from the previous minute |
| Wait L minutes (HMM fixed-lag smoothing) | + the next L readings |

Methods are scored by the Brier score, $\frac{1}{n}\sum_t (\hat p_t - x_t)^2$, where lower is better.

## 5. Theory

| Topic | Result |
| --- | --- |
| Markov chain | $\pi_1 = p_{01}/(p_{01}+p_{10})$; occupied spells are geometric with mean $1/p_{10}$ |
| Filtering | $\alpha_t(j) \propto f_j(y_t)\sum_i \alpha_{t-1}(i)\,p_{ij}$, normalised each step |
| Fixed-lag smoothing | $P(X_t=i \mid y_{1:t+L}) \propto \alpha_t(i)\,\beta^{(L)}_t(i)$, where $\beta^{(L)}_t(i) = p(y_{t+1:t+L}\mid X_t=i)$; proved by induction |
| Odds form | waiting multiplies the filtered odds by $\beta^{(L)}_t(1)/\beta^{(L)}_t(0)$ |
| Estimation | $\hat p_{ij} = n_{ij}/n_{i\cdot}$ (Lagrange multiplier); Gaussian mean and covariance per state |
| Decision rule | say "occupied" when $p > c_{FP}/(c_{FP}+c_{FN})$ |

**Code check.** On a random 8-minute example we listed all 256 hidden paths. For L = 0, 1, 3, 5, the largest gap from our recursion is 1.7 × 10⁻¹⁶, which is rounding error. The worked example in the project brief (1/3, then 1/7) is reproduced exactly.

## 6. Results so far (temperature + light + CO₂)

**Fitted transitions** (6,129 minutes, pseudocount 0.5): $p_{01} = 0.00311$ and $p_{10} = 0.01445$. Occupied spells average 69 minutes and empty spells 322 minutes, and the room is occupied 17.7% of the time in the long run. The state is very persistent.

**Validation scores** (2,011 shared minutes):

| Method | Brier | Accuracy | Missed occupancy | False alarms | Brier near a change | Brier elsewhere |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current reading only | 0.0293 | 97.1% | 4 | 55 | 0.257 | 0.022 |
| Decide now | 0.0309 | 96.8% | 3 | 62 | 0.281 | 0.023 |
| Wait 3 minutes | 0.0299 | 97.0% | 2 | 59 | 0.267 | 0.023 |

"Near a change" means within 10 minutes after one of the 9 label changes, which is 60 minutes in all. These minutes are about 3% of the data but carry about a quarter of the squared error. With light available, the readings alone separate the states well, so memory mainly slows the model at changes. That is why "decide now" scores slightly worse here.

**Lag sweep** (first 2,004 minutes, so every lag has full look-ahead): the Brier score is 0.03103 at L = 0, 0.03033 at L = 1, 0.03004 at L = 3, 0.02995 at L = 5 and 0.02995 at L = 10. Waiting helps up to about 5 minutes, then levels off.

**Arrival: waiting helps.** People arrive at about 08:45 on 9 Feb. One reading later, P(occupied) is 0.78 from the current reading only, 0.05 if we decide now, and 0.69 if we wait 3 minutes. Filtering is held back by the prior that the room was empty. The same persistence hides a short absence at 08:48–08:50: the current-reading method drops below 0.5, but filtering and lag 3 do not.

![Arrival timeline](Data/validation_probability_timeline.png)

**Departure: waiting cannot help.** At 18:05 on 9 Feb people leave and the light goes to 0. CO₂ is still about 1,780 ppm and falls slowly. All three methods say "occupied" for 52 of the next 53 minutes, which accounts for 52 of the current-reading method's 55 false alarms. There are two causes:

- Under a Gaussian model, a CO₂ level far outside the empty-room range outweighs the lights being off.
- Readings are independent given the state, so the model cannot see that CO₂ is falling.

Waiting does not help, because the next readings also have high CO₂.

![Departure error](Data/departure_error.png)

## 7. Next steps

**Computation**

1. Main experiment with temperature + CO₂ only: L = 0, 1, 3, 5, 10 and full smoothing, on both sensor sets.
2. Arrivals and departures: error rate in the 10 minutes after each change, and detection delay (minutes until the change is noticed).
3. Ventilation rule "switch on fast, switch off slowly", compared with "switch off after k minutes in a row judged empty". The trade-off is plotted as under-ventilated minutes against idle-ventilation minutes.
4. Refit on the full training file and report final results on the two test files.
5. Optional: add the rate of change of CO₂ as an input, to address the departure error.

**Theory**

- Write out full derivations: forward recursion, the fixed-lag induction proof, full smoothing (forward–backward), estimation with Lagrange multipliers, and the Bayes decision threshold.
- State the model's limits: stay times are geometric, and readings are independent given the state, so trends such as falling CO₂ are invisible.

## References

1. L. R. Rabiner, "A tutorial on hidden Markov models and selected applications in speech recognition," *Proceedings of the IEEE*, vol. 77, no. 2, pp. 257–286, Feb. 1989, doi: 10.1109/5.18626.
2. L. M. Candanedo and V. Feldheim, "Accurate occupancy detection of an office room from light, temperature, humidity and CO₂ measurements using statistical learning models," *Energy and Buildings*, vol. 112, pp. 28–39, Jan. 2016, doi: 10.1016/j.enbuild.2015.11.071.
3. L. M. Candanedo, V. Feldheim, and D. Deramaix, "A methodology based on hidden Markov models for occupancy detection and a case study in a low energy residential building," *Energy and Buildings*, vol. 148, pp. 327–341, Aug. 2017, doi: 10.1016/j.enbuild.2017.05.031.
4. L. M. Candanedo, "Occupancy Detection," UCI Machine Learning Repository, 2016, doi: 10.24432/C5X01N.
