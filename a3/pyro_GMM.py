import torch
import pyro
import pyro.distributions as dist
import matplotlib.pyplot as plt

def plot_gmm(X1, X2):
    plt.figure(figsize=(8, 6))
    plt.scatter(X1[:, 0], X1[:, 1], alpha=0.6, label="Component 1")
    plt.scatter(X2[:, 0], X2[:, 1], alpha=0.6, label="Component 2")
    plt.xlabel("$x_1$")
    plt.ylabel("$x_2$")
    plt.title("Samples from Gaussian Mixture Model (Pyro)")
    plt.axis("equal")
    plt.legend()
    plt.savefig("gmm_samples.png")
    plt.close()

pyro.set_rng_seed(42)
mu1 = torch.tensor([1.0, 1.0])
mu2 = torch.tensor([3.0, 5.0])
cov = torch.eye(2)
pi = torch.tensor([0.5, 0.5])


def gmm(n_samples):
    # Number of samples from each component
    n1 = int(pyro.sample("n1", dist.Binomial(n_samples, pi[0])))
    n2 = n_samples - n1

    # Sample from component 1
    with pyro.plate("component1", n1):
        X1 = pyro.sample("X1", dist.MultivariateNormal(mu1, cov))

    # Sample from component 2
    with pyro.plate("component2", n2):
        X2 = pyro.sample("X2", dist.MultivariateNormal(mu2, cov))

    return X1, X2



X1, X2 = gmm(500)
plot_gmm(X1, X2)



def plot_conditional(x1, mu1, mu2, cov, pi):
    x1 = torch.tensor(float(x1))

    # Marginal densities p(x1 | k) for each component k
    p_x1_k1 = torch.exp(dist.Normal(mu1[0], torch.sqrt(cov[0, 0])).log_prob(x1))
    p_x1_k2 = torch.exp(dist.Normal(mu2[0], torch.sqrt(cov[0, 0])).log_prob(x1))

    # Marginal density p(x1)
    p_x1 = pi[0] * p_x1_k1 + pi[1] * p_x1_k2

    # Updated mixing coefficients
    pi1 = pi[0] * p_x1_k1 / p_x1
    pi2 = pi[1] * p_x1_k2 / p_x1

    # Values of x2 to evaluate the density at
    x2 = torch.linspace(-4, 10, 500)

    # Component densities p(x2 | k)
    p_x2_k1 = torch.exp(dist.Normal(mu1[1], torch.sqrt(cov[1, 1])).log_prob(x2))
    p_x2_k2 = torch.exp(dist.Normal(mu2[1], torch.sqrt(cov[1, 1])).log_prob(x2))

    # Conditional mixture density p(x2 | x1)
    p_cond = pi1 * p_x2_k1 + pi2 * p_x2_k2

    # Plot conditional density
    plt.figure(figsize=(8, 6))
    plt.plot(x2, p_cond)
    plt.xlabel("$x_2$")
    plt.ylabel(f"$p(x_2 \\mid x_1={x1.item():g})$")
    plt.title(f"Conditional density given $x_1={x1.item():g}$")
    plt.savefig(f"conditional_x1_{x1.item():g}.png")
    plt.close()


plot_conditional(2, mu1, mu2, cov, pi)
plot_conditional(3, mu1, mu2, cov, pi)