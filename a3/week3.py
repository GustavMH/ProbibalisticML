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
    total_samples = 0
    while sum(len(x) for x in res) < n:
        i = sum(len(x) for x in res)
        sample_n = n - i
        total_samples += sample_n
        res.append(rejection_sample(rng, target_density, proposal, k, n=sample_n))
    return np.concat(res)[:n], n / total_samples


def p_tilde(x):
    s1 = np.exp(-(x**2) / 2)
    s2 = np.sin(x) ** 2 + 3 * np.cos(x) ** 2 * np.sin(7 * x) ** 2 + 1
    return s1 * s2


def p_uniform(x, lo, hi):
    assert lo < hi
    return 1 / (hi - lo)


def p_normal(x, mu=0, sigma=1):
    norm = 1 / np.sqrt(np.pi * 2 * sigma**2)
    return norm * np.exp(-((x - mu) ** 2) / (2 * sigma**2))


rng = np.random.default_rng()


def plot_hists():
    S1, rate1 = rejection_sample_till(
        rng,
        p_tilde,
        (lambda x: p_uniform(x, -3, 3), lambda rng, n: rng.uniform(-3, 3, n)),
        k=24,
        n=1000000,
    )
    second_moment_1 = np.mean(S1 * S1)
    S2, rate2 = rejection_sample_till(
        rng,
        p_tilde,
        (lambda x: p_normal(x), lambda rng, n: rng.normal(size=n)),
        k=10,
        n=1000000,
    )
    second_moment_2 = np.mean(S2 * S2)

    from matplotlib import pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, layout="constrained")
    ax1.hist(S1, bins=1000)
    ax1.set(
        xlim=(-3, 3),
        title=f"Uniform, accept rate = {100*rate1:.2f}%,\n E[x**2] = {second_moment_1:.4f}",
    )
    ax2.hist(S2, bins=1000)
    ax2.set(
        xlim=(-3, 3),
        title=f"Gaussian, accept rate = {100*rate2:.2f}%,\n E[x**2] = {second_moment_2:.4f}",
    )
    plt.show()


def importance_sample_unnormalized(rng, target_density, proposal, n, f=None):
    f = f if f else lambda x: x
    prop_density, prop_sampler = proposal
    prop_samples = prop_sampler(rng, n)
    weights = target_density(prop_samples) / prop_density(prop_samples)
    return np.sum(weights * f(prop_samples)) / np.sum(weights)


def calc_moments(n=10):
    S1, rate1 = rejection_sample_till(
        rng,
        p_tilde,
        (lambda x: p_uniform(x, -3, 3), lambda rng, n: rng.uniform(-3, 3, n)),
        k=24,
        n=n,
    )
    second_moment_1 = np.mean(S1 * S1)
    S2, rate2 = rejection_sample_till(
        rng,
        p_tilde,
        (lambda x: p_normal(x), lambda rng, n: rng.normal(size=n)),
        k=10,
        n=n,
    )
    second_moment_2 = np.mean(S2 * S2)
    U3 = importance_sample_unnormalized(
        rng,
        p_tilde,
        (lambda x: p_normal(x), lambda rng, n: rng.normal(size=n)),
        n=n,
        f=lambda x: x * x,
    )

    return ((second_moment_1, rate1), (second_moment_2, rate2), (U3, 1))


# res = np.array([[calc_moments(10**d) for d in range(1,3+1)] for _ in range(1000)])

plt.rcParams.update({"text.usetex": True, "font.family": "serif"})

handles = []
fig, (ax1, ax2) = plt.subplots(1, 2, layout="constrained", figsize=(6.375,2.5))
for d, c in enumerate(["tab:blue", "tab:orange", "tab:green"]):
    x = np.array([10**d for d in range(1, 4)])
    µ = res[:, :, d, 0].mean(0)
    s = res[:, :, d, 0].std(0, ddof=1)
    line = ax1.plot(x, µ, marker="o", color=c)
    handles.append(line[0])
    #ax1.fill_between(x, µ - s, µ + s, alpha=0.2, color=c)
    ax1.plot(x, µ + s, linestyle="dashed", alpha=0.5, color=c)
    ax1.plot(x, µ - s, linestyle="dashed", alpha=0.5, color=c)
    ax1.set(xscale="log", ylabel="${E}[X^2]$", xlabel="No. of samples")
    µ = res[:, :, d, 1].mean(0)
    s = res[:, :, d, 1].std(0, ddof=1)
    ax2.plot(x, µ, marker="o", color=c)
    #ax2.fill_between(x, µ - s, µ + s, alpha=0.2, color=c)
    ax2.plot(x, µ + s, linestyle="dashed", alpha=0.5, color=c)
    ax2.plot(x, µ - s, linestyle="dashed", alpha=0.5, color=c)
    ax2.set(xscale="log", ylabel="Sample acceptance rate", xlabel="No. of samples")

handles.append(ax1.plot([], [], marker="o", color="grey")[0])
handles.append(ax1.fill_between([], [], [], alpha=0.2, color="grey"))
ax1.legend(
    labels=[
        "Reject, uniform",
        "Reject, Gaussian",
        "Importance",
    ],
    handles=handles,
)
plt.savefig("./rejection_sampling.pdf")
plt.close()
