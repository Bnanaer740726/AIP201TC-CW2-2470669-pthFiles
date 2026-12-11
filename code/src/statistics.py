"""Paired held-out classifier comparisons, separate from seed variation.

McNemar's exact conditional test uses only discordant correctness pairs.
The percentile bootstrap samples paired cases within each true-breed stratum.
"""
import math
import numpy as np


def exact_mcnemar(correct_a, correct_b):
    a, b = np.asarray(correct_a, dtype=bool), np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError('Expected two aligned one-dimensional correctness arrays.')
    a_only = int(np.sum(a & ~b))
    b_only = int(np.sum(~a & b))
    n, k = a_only + b_only, min(a_only, b_only)
    if n == 0:
        return {'a_only_correct': a_only, 'b_only_correct': b_only, 'p_two_sided': 1.0, 'log10_p': 0.0}
    terms = np.array([math.lgamma(n + 1) - math.lgamma(i + 1)
                      - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)])
    maximum = float(terms.max())
    log_p = min(0.0, math.log(2) + maximum + math.log(float(np.exp(terms - maximum).sum())))
    log10_p = log_p / math.log(10)
    numeric_p = math.exp(log_p)
    return {'a_only_correct': a_only, 'b_only_correct': b_only,
            'p_two_sided': numeric_p if numeric_p > 0 else None,
            'p_scientific': scientific_from_log10(log10_p), 'log10_p': log10_p}


def scientific_from_log10(value):
    exponent = math.floor(value)
    return f'{10**(value-exponent):.6f}e{exponent:+d}'


def holm_adjust_log10(log10_p_values):
    """Holm in log space, preserving very small exact-test probabilities."""
    values = np.asarray(log10_p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    previous = -float('inf')
    for rank, index in enumerate(order):
        previous = max(previous, min(0.0, values[index] + math.log10(len(values)-rank)))
        adjusted[index] = previous
    return adjusted.tolist()


def paired_stratified_bootstrap(correct_a, correct_b, labels, seed=2470669, repeats=10000):
    a, b = np.asarray(correct_a, dtype=float), np.asarray(correct_b, dtype=float)
    labels = np.asarray(labels)
    if a.shape != b.shape or a.shape != labels.shape:
        raise ValueError('Correctness and true-breed arrays must align.')
    differences = b - a
    rng = np.random.default_rng(seed)
    total = np.zeros(repeats, dtype=float)
    for label in np.unique(labels):
        values = differences[labels == label]
        sampled_indices = rng.integers(0, len(values), size=(repeats, len(values)))
        total += values[sampled_indices].sum(axis=1)
    deltas = total / len(labels)
    return {'difference_b_minus_a': float(differences.mean()),
            'ci95_percentile': np.percentile(deltas, [2.5, 97.5]).tolist(),
            'repeats': repeats, 'bootstrap_seed': seed, 'strata': 'true breed',
            'scope': 'Paired held-out cases conditional on trained seed-42 models and observed class counts.'}


def holm_adjust(p_values):
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    previous = 0.0
    for rank, index in enumerate(order):
        previous = max(previous, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = previous
    return adjusted.tolist()
