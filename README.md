# Hotel Overbooking with Reinforcement Learning

How many bookings should a hotel accept beyond its capacity? Some guests cancel, so accepting only as many
bookings as there are rooms leaves rooms empty; accepting too many forces the hotel to "walk" guests
(compensation plus lost revenue). This project frames it as a sequential decision problem on real booking
data, uses the cancellation probabilities of the ML model from
[Hotel-Booking-Demand](https://github.com/Jahan-Jahan/Hotel-Booking-Demand), and compares a **DQN agent written
from scratch in NumPy** against tuned business rules and a hindsight oracle.

## Result in three sentences

1. All risk-aware policies capture 93-94.5% of the profit of an unattainable hindsight oracle, and the DQN is
   statistically better than every baseline **except** the simple rule "accept while the *expected* number of guests
   fits" (+17 per day, 95% CI [-21, +57]).
2. Most of the gain comes from **better information, not a better algorithm**: correcting the ML probabilities with
   the recently observed cancellation rate is worth about +1% for both the rule (+71 per day) and the agent (+60), and
   without it the agent is no better than the strongest baseline.
3. A first version of the agent *lost badly* on the test period (4,851 vs 5,956 per day) because it used features
   that do not transfer across seasons; the diagnosis and fix are described below.

## Problem

One episode = one hotel and one arrival night. Booking requests arrive one at a time, earliest booking first. The
agent sees each request and decides **accept or reject**. Cancellations are only revealed on the arrival night.

```
profit = sum of ADR of the guests who stay  -  kappa * sum of ADR of the guests who are walked
```

If more guests show up than there are rooms, the hotel walks its cheapest guests (the C highest-paying stay).
`kappa = 2` by default: a walked guest costs twice their room rate (lost revenue plus compensation).

| MDP element | Definition |
|---|---|
| State (10 numbers) | time in the booking window, forecast demand still to come, accepted / expected guests / uncertainty (relative to capacity), show-up probability and relative price of the current request, projected load, price level already accepted, hotel |
| Action | accept / reject |
| Reward | profit / (capacity x reference ADR) at the end of the day (the real objective), plus potential-based shaping during the day (below) |

**Stylised assumptions (read these before the results):**
- *Capacity is not in the dataset.* It is set to the median number of guests who actually showed up per day in the
  validation period: 60 rooms (City Hotel) and 34 (Resort Hotel). Sensitivity to this choice is not yet analysed.
- The historical bookings are the demand. They are bookings the hotel *accepted*, so real demand is censored.
- One night per booking: only the arrival night is modelled; multi-night stays are ignored.
- The cost of a walked guest (`kappa`) is an assumption, not data.

## Data and protocol

- Same cleaning as the ML project (87,229 bookings). Periods: train < 2017-03, **validation** Mar-May 2017,
  **test** Jun-Aug 2017 (92 days x 2 hotels each).
- **The ML model's probabilities are in-sample for the training period** (AUC 0.91 there vs 0.87 on validation and
  0.845 on test), so using those days to train an agent would teach it to trust probabilities that are too good.
  The agent and every baseline are therefore **trained and tuned on bootstrapped validation days only** and
  evaluated once on the test period by replaying the real days exactly as they happened.
- The model also **under-predicts cancellations** (mean prediction 0.29 vs 0.353 actual on test).
- A demand forecaster (requests per day by month, lead-time distribution) uses only history before the validation
  period. Probabilities come from the ML project through its HTTP API, not by importing its code.

## Methods

| Policy | Idea |
|---|---|
| No overbooking | Accept until full |
| Accept everything | Upper limit of overbooking |
| Fixed limit | Accept up to C x (1 + rho) |
| Expected shows | Accept while the *expected* number of guests (using the ML probabilities) fits in C x (1 + delta) |
| Bid price | Expected shows plus price selectivity: when forecast demand exceeds capacity, accept only bookings whose expected value (1 - p) x ADR / typical ADR is high enough. Same information as the agent |
| **DQN agent** | Double DQN, 2x64 ReLU network, Adam, replay buffer, target network, written in NumPy with hand-derived backpropagation (checked against numerical gradients) |
| Oracle | Knows who will cancel and accepts exactly the best C guests. Not achievable; an upper bound |

Rigour: baseline parameters are tuned on validation; the "strongest baseline" is *chosen by validation profit*;
all policies see identical bootstrapped episodes (common random numbers); the agent is trained with **3 seeds** and
the best checkpoint per seed is selected on validation; test differences use a **paired bootstrap over days** (95%).

**Reward shaping.** Feedback arrives only after 50-150 decisions, each worth about 1/60 of the day's profit, which
made plain DQN too noisy to learn. The reward is shaped with a potential (the expected profit of the bookings
accepted so far, under a normal approximation), which is the form known to leave the optimal policy unchanged
(Ng, Harada and Russell, 1999). `tests/test_env.py` verifies that the shaped rewards sum exactly to profit / scale.

**Why NumPy and not PyTorch?** The state has 10 numbers and there are two actions, so a tiny network is enough.
Writing the algorithm out (and testing the gradients) makes every step visible. The environment follows the Gymnasium
API (`check_env` passes), so a library agent such as Stable-Baselines3 can be trained on it.

## Results

Test period, kappa = 2, 184 hotel-days. *Numbers are from my runs; re-run `make all` and check
`reports/summary.md` (generated) to reproduce them on your machine.*

![Profit by policy](reports/figures/k2_q0.5_profit.png)

| Policy | Profit/day | % of oracle | Walked/day | Empty rooms/day |
|---|---|---|---|---|
| No overbooking | 3,943 | 61.9% | 0.00 | 18.66 |
| Accept everything | 5,720 | 89.8% | 3.78 | 4.57 |
| Fixed limit (+70%) | 5,924 | 93.0% | 1.51 | 5.11 |
| Expected shows (delta = +0.05) | 6,003 | 94.2% | 0.91 | 5.06 |
| Bid price (delta = +0.10, theta = 1.5) | 5,958 | 93.5% | 1.01 | 5.41 |
| **DQN (mean of 3 seeds)** | **6,021** | **94.5%** | 0.74 | 5.69 |
| Oracle (hindsight, unattainable) | 6,371 | 100% | | |

DQN minus each baseline, profit per day (paired 95% CI): No overbooking +2077 [+1912, +2245]; Accept everything
+301 [+177, +435]; Fixed limit +97 [+43, +152]; **Expected shows +17 [-21, +57] (no clear difference, better in 2/3
seeds)**; Bid price (strongest on validation) +63 [+24, +102]. Per-seed test profit: 5,979 / 6,073 / 6,010
(sd 39). Against the best baseline the advantage is concentrated in the City Hotel (+116 vs +9 for the Resort).

### Ablation: correcting the probabilities with recent outcomes

The ML model under-predicts cancellations. A hotel learns the real rate days later, so each day's probabilities are
multiplied by the (actual / predicted) cancellation ratio of the previous 21 days of the same hotel, shrunk towards 1
(only past days are used; unit-tested).

| Policy | Without | With correction |
|---|---|---|
| Expected shows | 5,932 | 6,003 (+71) |
| Bid price | 5,956 | 5,958 (+2) |
| DQN (3 seeds) | 5,960 | 6,021 (+60) |

Without the correction the DQN is not distinguishable from the strongest baseline (+5, CI [-31, +38]).

### Sensitivity to the walking cost

| kappa | Seeds | DQN minus strongest baseline | DQN minus Expected shows |
|---|---|---|---|
| 1 | 1 | -17 [-58, +23] | -17 [-58, +23] |
| 2 | 3 | +63 [+24, +102] | +17 [-21, +57] |
| 4 | 1 | +59 [+8, +109] | +35 [-15, +90] |

When walking is cheap, overbooking is almost free and every rule does well. The agent's edge over the simple rule
grows with `kappa` but never becomes significant here. (kappa = 1 and 4 use one seed; at kappa = 1 the best
fixed limit, +90%, sits at the edge of the search grid.)

## What went wrong first (and what it taught)

The first agent used absolute features: the month as sin/cos and prices relative to a reference price. It matched
the best rule on validation but scored **4,851 per day on the test period against 5,956** for the best rule,
with 11 empty rooms per day. Validation covers March-May, so the encoding of June-August had never been seen and
test prices (149) were far above validation prices (108): the network extrapolated nonsense. Keeping only relative
features (price relative to the month's typical price, load relative to capacity) and adding reward shaping brought
it to 5,845; the probability correction above gave the final result.

## Honest limitations

- **The test period was inspected several times during development** (first agent, shaped agent, calibrated agent,
  then the final multi-seed runs), and design decisions for the agent followed what I saw. The agent's test numbers
  are therefore somewhat optimistic. The baselines' parameters were tuned only on validation and never redesigned
  after looking at test, but the probability correction is available to them too and was applied equally.
- One dataset, one year per season, two hotels; no second hotel chain or later year to confirm.
- Capacity, the walking cost and the one-night simplification are assumptions (see Problem). Capacity quantile was
  not varied.
- The strongest rules and the agent are within about 1% of each other; the differences that matter in practice
  (cost of mis-estimating demand, real capacity) are outside what this data can measure.
- Cancellation probabilities in my runs came from the ML model trained in my environment, so a retrained model gives
  slightly different numbers. To save time I built my score cache by calling the model directly; on 181 bookings
  (including missing country, agent and children) this matched the API within 5e-7. `make score` uses the API.

## Run it

```bash
pip install -r requirements-dev.txt
# 1. In Hotel-Booking-Demand:  make serve        (prediction API on :8000)
# 2. Here (set HOTEL_CSV in .env if the folders are not siblings):
make score        # probabilities for the 25,512 validation/test bookings, cached (about 10 minutes on one core)
make all          # tune baselines, train 3 seeds, evaluate on test, ablation, sensitivity, reports/summary.md
make test         # 36 tests, no real data needed
```

Stages can be run separately (`make tune`, `make train`, `make report`) and take `KAPPA`, `Q`, `SEEDS`, `STEPS`
and `FLAGS=--no-calibration`. One training run takes about two minutes on one CPU core.

## Project structure

```
overbooking/
  config.py       paths, split dates          scoring.py   cancellation probabilities via the ML API (cached)
  data.py         days, demand forecaster, capacity, calibration ratio
  env.py          Gymnasium environment (profit, shaping, no look-ahead)
  policies.py     rule-based baselines        dqn.py       DQN in NumPy (MLP, Adam, replay, target net)
  train.py        training loop               evaluate.py  replay, bootstrap, tuning, paired CIs
  experiment.py   tune / train / report       summary.md   generated results
tests/            36 tests: env invariants (no look-ahead, return = profit), DQN gradients, data leakage, pipeline
models/runs/      trained agents and training curves     reports/   figures, results_*.json, summary.md
```

## Next steps

Train a PyTorch/Stable-Baselines3 PPO on the same environment for comparison; model multi-night stays and
demand censoring; vary the capacity; use a second year as a true hold-out; make the agent robust to drift
by randomising the cancellation rate during training.
