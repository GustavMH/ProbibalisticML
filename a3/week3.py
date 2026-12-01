#!/usr/bin/env python3
import math
import numpy as np
from warnings import warn

def rejection_sample(rng, target_density, proposal, k=1, n=100):
    prop_density, prop_sampler = proposal
    prop_samples = prop_sampler(rng, n)
    likelihood_ratio = target_density(prop_samples) / (k * prop_density(prop_samples))
    if np.max(likelihood_ratio) > 1.0:
        warn("likehood_ratio > 1 for some values, k might be too small")
    return prop_samples[likelihood_ratio > rng.uniform(0, 1, n)]

def rejection_sample_till(rng, target_density, proposal, k, n):
    res = []
    while sum(len(x) for x in res) < n:
        i = sum(len(x) for x in res)
        res.append(rejection_sample(rng, target_density, proposal, k, n=n-i+1000))
    return np.concat(res)[:n]

def p_tilde(x):
    s1 = np.exp(-(x**2) / 2)
    s2 = np.sin(x) ** 2 + 3 * np.cos(x) ** 2 * np.sin(7 * x) ** 2 + 1
    return s1 * s2


def p_uniform(x, lo, hi):
    assert lo < hi
    return 1 / (hi-lo)


def p_normal(x, mu=0, sigma=1):
    norm = 1 / np.sqrt(np.pi * 2 * sigma**2)
    return norm * np.exp(-((x - mu) ** 2) / (2 * sigma**2))

rng = np.random.default_rng()
S1 = rejection_sample(
    rng,
    p_tilde,
    (lambda x: p_uniform(x, -3, 3), lambda rng, n: rng.uniform(-3, 3, n)),
    k=24,
    n=10000000,
)
S2 = rejection_sample(
    rng,
    p_tilde,
    (lambda x: p_normal(x), lambda rng, n: rng.normal(size=n)),
    k=10,
    n=10000000,
)

from matplotlib import pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, layout="constrained")
ax1.hist(S1, bins=1000)
ax1.set(xlim=(-3, 3), title=f"Uniform n={len(S1)}")
ax2.hist(S2, bins=1000)
ax2.set(xlim=(-3, 3), title=f"Gaussian n={len(S2)}")
plt.show()

def importance_sample_unnormalized(rng, target_density, proposal, n, f=None):
    f = f if f else lambda x: x
    prop_density, prop_sampler = proposal
    prop_samples = prop_sampler(rng, n)
    weights = target_density(prop_samples) / prop_density(prop_samples)
    return np.sum(weights*f(prop_samples)) / np.sum(weights)

U3 = importance_sample_unnormalized(
    rng,
    p_tilde,
    (lambda x: p_normal(x), lambda rng, n: rng.normal(size=n)),
    n=10000,
    f = lambda x: x*x
)
