"""Constrained scalarizations of measured deployment metrics and Pareto archives."""
from math import isfinite

from .optimizers import search


def nondominated(rows, metrics):
    feasible = [row for row in rows if row["feasible"]]
    vectors = [tuple(row["measurements"][metric] for metric in metrics) for row in feasible]
    frontier = []
    seen = set()
    for index, vector in enumerate(vectors):
        if vector in seen:
            continue
        seen.add(vector)
        dominated = any(other != vector and all(a <= b for a, b in zip(other, vector))
                        for other in vectors)
        if not dominated:
            frontier.append(feasible[index])
    return frontier


def deployment_search(algorithm, measure, lower, upper, *, population, blocks, seeds,
                      scales, ceilings, scalarizations):
    """Use identical scalarizations and hard-ceiling penalties across algorithms."""
    metrics = tuple(scales)
    seeds, scalarizations = tuple(seeds), tuple(scalarizations)
    if (not metrics or not seeds or len(set(seeds)) != len(seeds) or not scalarizations
            or set(ceilings) - scales.keys()
            or any(not isfinite(value) or value <= 0 for value in scales.values())
            or any(not isfinite(value) or value < 0 for value in ceilings.values())):
        raise ValueError("Invalid deployment metrics, constraints or repetition seeds")
    for weights in scalarizations:
        if (set(weights) != set(metrics) or any(not isfinite(x) or x <= 0 for x in weights.values())
                or not isfinite(sum(weights.values()))):
            raise ValueError("Every objective needs a positive scalarization weight")
    all_rows = []
    searches = []
    for seed in seeds:
        for index, weights in enumerate(scalarizations):
            rows = []
            weight_sum = sum(weights.values())

            def evaluate(point):
                measurements = measure(point, seed)
                values = {}
                for metric in metrics:
                    value = measurements.get(metric)
                    if value is None or not isfinite(value) or value < 0:
                        raise ValueError(f"Required measurement unavailable: {metric}")
                    values[metric] = float(value)
                score = sum((weights[key] / weight_sum) * (values[key] / scales[key])
                            for key in metrics)
                violation = sum(max(0, values[key] - ceiling) / scales[key]
                                for key, ceiling in ceilings.items())
                rows.append(dict(candidate=point.tolist(), seed=seed, scalarization=index,
                                 measurements=values, feasible=violation == 0))
                # Bound scores below one for feasible candidates, above one otherwise.
                return 1 + violation if violation > 0 else score / (1 + score)

            result = search(algorithm, evaluate, lower, upper, population=population,
                            blocks=blocks, seed=seed)
            all_rows.extend(rows)
            searches.append(dict(seed=seed, scalarization=index, **result))
    return dict(algorithm=algorithm, searches=searches, measurements=all_rows,
                pareto_front=nondominated(all_rows, metrics))
