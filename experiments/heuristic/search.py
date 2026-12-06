"""Black-box query strategies inside a range, vectorized over many ranges.

Every strategy works in unit space u in [0, 1]^4 (column order as common.PARAMS;
the flip column is a 0/1 bit) and spends exactly `budget` objective calls per
range. The objective maps u [n, 4] to one score per range [n]. Each strategy
returns the score of every query in order, shape [n, budget].
"""

import numpy as np

FLIP = 1  # column index of the flip bit


def random_u(n, rng, flip):
    u = rng.uniform(size=(n, 4))
    u[:, FLIP] = rng.integers(0, 2, n) if flip else 0
    return u


def perturb(u, sigma, p_flip, rng, flip):
    v = np.clip(u + rng.normal(0, sigma, u.shape), 0, 1)
    v[:, FLIP] = u[:, FLIP]
    if flip:
        toggle = rng.uniform(size=len(u)) < p_flip
        v[toggle, FLIP] = 1 - v[toggle, FLIP]
    return v


def random_search(objective, n, budget, rng, flip=True):
    return np.stack([objective(random_u(n, rng, flip)) for _ in range(budget)], 1)


def hill_climb(objective, n, budget, rng, flip=True, sigma=0.1, p_flip=0.2, patience=5):
    """First-improvement hill climbing; restarts from a random point after `patience` failures."""
    history = np.zeros((n, budget))
    cur_u = random_u(n, rng, flip)
    cur_s = objective(cur_u)
    history[:, 0] = cur_s
    fails = np.zeros(n, dtype=int)
    for t in range(1, budget):
        restart = fails >= patience
        prop = perturb(cur_u, sigma, p_flip, rng, flip)
        prop[restart] = random_u(restart.sum(), rng, flip)
        s = objective(prop)
        history[:, t] = s
        accept = restart | (s > cur_s)
        cur_u[accept], cur_s[accept] = prop[accept], s[accept]
        fails = np.where(accept, 0, fails + 1)
    return history


def simulated_annealing(objective, n, budget, rng, flip=True, sigma=0.1, p_flip=0.2,
                        t0=0.05, t_ratio=0.01):
    """Metropolis acceptance with a geometric temperature schedule t0 -> t0 * t_ratio."""
    history = np.zeros((n, budget))
    cur_u = random_u(n, rng, flip)
    cur_s = objective(cur_u)
    history[:, 0] = cur_s
    for t in range(1, budget):
        temp = t0 * t_ratio ** ((t - 1) / max(budget - 2, 1))
        prop = perturb(cur_u, sigma, p_flip, rng, flip)
        s = objective(prop)
        history[:, t] = s
        accept = (s > cur_s) | (rng.uniform(size=n) < np.exp(np.minimum(s - cur_s, 0) / temp))
        cur_u[accept], cur_s[accept] = prop[accept], s[accept]
    return history


def genetic(objective, n, budget, rng, flip=True, pop_size=None, sigma=0.1, p_flip=0.2):
    """(mu + lambda) GA: tournament selection, blend crossover, Gaussian mutation.

    Each generation creates pop_size children that are all evaluated, so the
    number of queries is exactly pop_size * (budget // pop_size) == budget.
    """
    pop_size = pop_size or (10 if budget >= 50 else 5)
    if budget % pop_size:
        raise ValueError(f"budget {budget} must be a multiple of pop_size {pop_size}")
    rows = np.arange(n)[:, None]
    pool_u = np.stack([random_u(n, rng, flip) for _ in range(pop_size)], 1)  # [n, P, 4]
    pool_s = np.stack([objective(pool_u[:, i]) for i in range(pop_size)], 1)
    history = [pool_s]
    for _ in range(budget // pop_size - 1):
        def tournament():
            a, b = rng.integers(0, pop_size, (2, n, pop_size))
            return np.where(pool_s[rows, a] >= pool_s[rows, b], a, b)

        p1, p2 = pool_u[rows, tournament()], pool_u[rows, tournament()]
        alpha = rng.uniform(size=(n, pop_size, 1))
        child = alpha * p1 + (1 - alpha) * p2
        child[..., FLIP] = np.where(rng.uniform(size=(n, pop_size)) < 0.5, p1[..., FLIP], p2[..., FLIP])
        child = np.stack([perturb(child[:, i], sigma, p_flip, rng, flip) for i in range(pop_size)], 1)
        child_s = np.stack([objective(child[:, i]) for i in range(pop_size)], 1)
        history.append(child_s)
        # Survivors: best pop_size of parents + children
        all_u, all_s = np.concatenate([pool_u, child], 1), np.concatenate([pool_s, child_s], 1)
        keep = np.argsort(-all_s, 1)[:, :pop_size]
        pool_u, pool_s = all_u[rows, keep], all_s[rows, keep]
    return np.concatenate(history, 1)


def surrogate_guided(objective, n, budget, rng, flip=True, n_candidates=500, refine_steps=200,
                     sigma=0.05, p_flip=0.1):
    """Search the range on the attacker's own models (free), then spend the target budget there.

    The surrogate objective (objective.surrogate) only queries reference models,
    so it costs no target queries. Random candidates are refined by hill climbing
    on the surrogate; the target model is then queried at the `budget` points
    with the highest surrogate value.
    """
    rows = np.arange(n)[:, None]
    cand_u = [random_u(n, rng, flip) for _ in range(n_candidates)]
    cand_g = [objective.surrogate(u) for u in cand_u]
    best = np.argmax(np.stack(cand_g, 1), 1)
    cur_u = np.stack(cand_u, 1)[np.arange(n), best]
    cur_g = np.stack(cand_g, 1)[np.arange(n), best]
    for _ in range(refine_steps):
        prop = perturb(cur_u, sigma, p_flip, rng, flip)
        g = objective.surrogate(prop)
        cand_u.append(prop)
        cand_g.append(g)
        better = g > cur_g
        cur_u[better], cur_g[better] = prop[better], g[better]
    all_u, all_g = np.stack(cand_u, 1), np.stack(cand_g, 1)
    top = np.argsort(-all_g, 1)[:, :budget]
    return np.stack([objective(all_u[rows[:, 0], top[:, t]]) for t in range(budget)], 1)


STRATEGIES = {
    "random": random_search,
    "hill_climb": hill_climb,
    "sim_anneal": simulated_annealing,
    "genetic": genetic,
    "surrogate": surrogate_guided,
}
