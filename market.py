# Market, wealth grid and portfolio menu shared by the three notebooks,
# plus the exact transition tables (all 2^d up/down outcomes enumerated).
import itertools
import numpy as np

d = 10
p_up = 0.60 - 0.01 * np.arange(d)              # 0.60, 0.59, ..., 0.51
mu = 0.004 + 0.012 * np.arange(d) / 9          # weekly mean 0.4% ... 1.6%
sd = 0.04 + 0.12 * np.arange(d) / 9            # weekly sd   4%   ... 16%
r_up = mu + sd * np.sqrt((1 - p_up) / p_up)
r_dn = mu - sd * np.sqrt(p_up / (1 - p_up))

L, x0, H = 90.0, 100.0, 110.0
step = 0.5
grid = np.arange(L, H, step)                   # 90.0, 90.5, ..., 109.5
m = len(grid)
i0 = int(np.where(grid == x0)[0][0])
alpha, gamma = 0.02, 0.95

# equal-weight groups: defensive = stocks 1-3, mid = 4-7, growth = 8-10
# number = dollars invested (50 keeps half of x0 in cash)
names = ["D50", "M50", "G50", "D100", "M100", "G100"]
groups = {"D": [0, 1, 2], "M": [3, 4, 5, 6], "G": [7, 8, 9]}
menu = np.zeros((len(names), d))
for j, s in enumerate(names):
    menu[j, groups[s[0]]] = int(s[1:]) / len(groups[s[0]])
n_act = len(names)
feasible = menu.sum(1)[None, :] <= grid[:, None]   # A(x) = {a : b(a) <= x}


def U(y):
    return 1 - np.exp(-alpha * y)


def to_state(y):
    # Phi_G as an index: grid point, m = Low, m + 1 = High
    j = np.floor((y - L) / step + 1e-9).astype(int)
    return np.where(y < L, m, np.where(y >= H, m + 1, j))


ups = np.array(list(itertools.product([False, True], repeat=d)))
prob = np.prod(np.where(ups, p_up, 1 - p_up), axis=1)
pnl = menu @ np.where(ups, r_up, r_dn).T          # dollar gain, portfolio x outcome

# r[x, a] = E[U(Y)], P[x, a, :] = distribution of the next state
r = np.zeros((m, n_act))
P = np.zeros((m, n_act, m + 2))
for k, x in enumerate(grid):
    for a in range(n_act):
        if feasible[k, a]:
            y = x + pnl[a]
            r[k, a] = U(y) @ prob
            np.add.at(P[k, a], to_state(y), prob)


def q_values(v):
    q = r + gamma * P[:, :, :m] @ v     # Low/High have value 0
    q[~feasible] = -np.inf
    return q


def evaluate(pi):
    # exact v_pi from (I - gamma P_pi) v = r_pi; pi[x, a] = probability of a at x
    P_pi = np.einsum("xa,xay->xy", pi, P[:, :, :m])
    r_pi = (pi * r).sum(1)
    return np.linalg.solve(np.eye(m) - gamma * P_pi, r_pi)
