# MH6832 Assignment 1
## Pengfei Yang, G2605304K

Code for Tasks 1-3 (portfolio choice in a binomial market). The market, wealth grid and portfolio menu are set up once in `market.py`, and the three notebooks import it.

## Setup

Python 3.10+.

```
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

Run these from this folder (the notebooks need `market.py` next to them):

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 task1_value_iteration.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 task2_policy_iteration.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 task3_monte_carlo.ipynb
```

Opening the notebook and doing Run All works too. Each notebook saves its figure into `figures/` and prints the numbers I used in the report. Tasks 1 and 2 run in a second or so, Task 3 needs about 2 minutes (I turned the cell timeout off in case it's slower).

## What each file does

`market.py`: not run on its own. It holds the stock parameters, wealth grid and portfolio menu, and builds the exact transition probabilities and expected rewards by going through all 2^10 up/down outcomes. It also has two small helpers the notebooks use: `q_values` (one Bellman step) and `evaluate` (exact value of a given policy).

`task1_value_iteration.ipynb`: value iteration starting from v0 = 0, stopping once the max change over the grid is <= 1e-10. Makes Figure 1 (`figures/value_iteration.pdf`). Should end after 325 sweeps with v(x0) = 14.142402, choosing D50 at x0.

`task2_policy_iteration.ipynb`: policy iteration, starting from the riskiest portfolio that is affordable at each wealth level. Each policy is evaluated exactly by solving the linear system, and a portfolio is only switched if the new one is strictly better. Makes Figure 2 (`figures/policy_iteration.pdf`) and prints Table 1. It takes 3 improvement rounds, v(x0) goes 3.153403, 11.572219, 13.919809, 14.142402, and the final policy matches the Task 1 policy everywhere (max |v_PI - v_VI| = 1.34e-09).

`task3_monte_carlo.ipynb`: first-visit MC control, one run with exploring starts and two eps-greedy runs (eps = 0.1 and 0.3), 300,000 episodes each, seeds 1, 2, 3. The top of the notebook has the episode-length pilot. Makes Figure 3 (`figures/exploration_sensitivity.pdf`) and prints Table 2 (10,000 test episodes, seeds 100 and 101). Gaps at the last checkpoint: 0.0000 / 1.5717 / 3.8137. Table 2 rows: 0.565 / 0.435 / 58.6 weeks (exploring starts) and 0.503 / 0.497 / 40.4 weeks (eps = 0.1).

All the random parts use fixed seeds, so rerunning should give exactly these numbers.

## Model

- 10 stocks with p_i = 0.60, 0.59, ..., 0.51. Weekly mean goes from 0.4% to 1.6% and weekly sd from 4% to 16% (linear in i); r+ and r- are solved from p, mean and sd.
- Wealth grid 90, 90.5, ..., 109.5, so L = 90, H = 110, x0 = 100.
- Menu: D = stocks 1-3, M = stocks 4-7, G = stocks 8-10, equal weights, with $50 or $100 put in (D50, M50, G50, D100, M100, G100). The $100 ones are only allowed when wealth >= 100.
- alpha = 0.02, gamma = 0.95.

`report/` has the LaTeX source and the PDF of the report.
