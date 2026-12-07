"""Equal-evaluation, seeded search over continuous bounded variables."""
from importlib.metadata import version

import numpy as np

MEALPY_VERSION = "3.0.3"


def geometric_mean_search(objective, start, lower, upper, generations, rng):
    """GMO update equations, Rezaei et al. (2023), doi:10.1007/s00500-023-08202-z."""
    positions = start.copy()
    velocity_bound = upper - lower
    velocity = rng.uniform(-velocity_bound, velocity_bound, size=positions.shape)
    personal_best = positions.copy()
    scores = np.array([objective(position) for position in positions])
    population = len(positions)
    total = generations + 1
    for generation in range(1, total):
        deviation = scores.std(ddof=1)
        if deviation:
            scaled = 4 * (scores - scores.mean()) / (deviation * np.sqrt(np.e))
        else:
            scaled = np.zeros_like(scores)
        log_sigmoid = -np.logaddexp(0, -scaled)
        weights = np.exp(log_sigmoid.sum() - log_sigmoid)
        count = int(np.floor(population - (population - 2) * (generation / total) + 0.5))
        elite = np.argsort(-weights, kind="stable")[:count]
        guide_weights = np.zeros_like(weights)
        guide_weights[elite] = weights[elite] / (weights[elite].sum() + np.finfo(float).eps)
        guide = guide_weights @ personal_best - guide_weights[:, None] * personal_best
        inertia = 1 - (generation + 1) / total
        spread = personal_best.std(axis=0, ddof=1)
        mutated = guide + inertia * rng.standard_normal(positions.shape) * (spread.max() - spread)
        velocity = inertia * velocity + (1 + rng.uniform(-1, 1, positions.shape) * inertia) * (
            mutated - positions)
        velocity = np.clip(velocity, -velocity_bound, velocity_bound)
        proposed = positions + velocity
        velocity[(proposed < lower) | (proposed > upper)] *= -1
        positions = np.clip(proposed, lower, upper)
        values = np.array([objective(position) for position in positions])
        improved = values < scores
        scores[improved] = values[improved]
        personal_best[improved] = positions[improved]


def search(algorithm, objective, lower, upper, *, population, blocks, seed, on_evaluation=None):
    """Each block is four population batches, including for MGO's four proposals per agent."""
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if (lower.ndim != 1 or lower.shape != upper.shape or not lower.size
            or not np.isfinite(lower).all() or not np.isfinite(upper).all()
            or not (lower < upper).all() or population < 5 or blocks < 1):
        raise ValueError("Invalid bounds or objective budget")
    rng = np.random.default_rng(seed)
    initial = rng.uniform(lower, upper, size=(population, lower.size))
    history = []
    budget = population * (1 + 4 * blocks)
    best = np.inf

    def counted(point):
        nonlocal best
        if len(history) >= budget:
            raise RuntimeError(f"{algorithm} attempted to exceed its evaluation budget")
        point = np.asarray(point, dtype=float).copy()
        if point.shape != lower.shape or not ((point >= lower) & (point <= upper)).all():
            raise ValueError("Optimizer returned an invalid candidate")
        score = float(objective(point))
        if not np.isfinite(score):
            raise ValueError("Objective returned a non-finite score")
        best = min(best, score)
        row = dict(evaluation=len(history) + 1, candidate=point.tolist(),
                   objective=score, best_objective=best)
        history.append(row)
        if on_evaluation is not None:
            on_evaluation(row)
        return score

    if algorithm == "GMO":
        implementation = "Rezaei et al. (2023), NumPy implementation"
        geometric_mean_search(counted, initial, lower, upper, 4 * blocks, rng)
    else:
        from mealpy import ALO, AOA, GOA, GWO, MFO, MGO, MVO, SCA, WOA, FloatVar, Problem
        if version("mealpy") != MEALPY_VERSION:
            raise RuntimeError(f"Expected MEALPY {MEALPY_VERSION}")
        algorithms = dict(ALO=ALO.OriginalALO, WOA=WOA.OriginalWOA, MGO=MGO.OriginalMGO,
                          GOA=GOA.OriginalGOA, GWO=GWO.OriginalGWO, MVO=MVO.OriginalMVO,
                          MFO=MFO.OriginalMFO, SCA=SCA.OriginalSCA, AOA=AOA.OriginalAOA)
        cls = algorithms[algorithm]
        implementation = f"MEALPY {MEALPY_VERSION} {cls.__name__}"

        class SingleObjective(Problem):
            @property
            def n_objs(self):
                return 1

        problem = SingleObjective(FloatVar(lb=tuple(lower), ub=tuple(upper)),
                                  obj_func=counted, obj_weights=np.ones(1), log_to=None)
        generations = blocks if algorithm == "MGO" else 4 * blocks
        cls(epoch=generations, pop_size=population).solve(
            problem, mode="swarm", starting_solutions=initial, seed=seed)
    if len(history) != budget:
        raise RuntimeError(f"{algorithm} used {len(history)} evaluations instead of {budget}")
    winner = min(history, key=lambda row: row["objective"])
    return dict(implementation=implementation, winner=winner, evaluations=history)
