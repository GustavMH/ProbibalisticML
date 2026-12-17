#!/usr/bin/env python3

import torch
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


def sample_q_D(n=1000):
    Xs = np.random.randn(n, 2)
    Xs[:, 1] -= 2 * Xs[:, 0] ** 2
    # it is alweays a good idea for diffusion to normalize data to zero mean, unit variance
    Xs = (Xs - np.mean(Xs, axis=0).reshape(1, -1)) / np.std(Xs, axis=0).reshape(1, -1)
    return Xs


def plot_example_dist():
    Xs = sample_q_D(1000)
    plt.figure()
    plt.scatter(Xs[:, 0], Xs[:, 1])
    plt.show()


# neural network to learn epsilon(x_t,t). you can play around with it, but we added it for convenience
# note that this networks expects normalized values of t in 0 to 1. so divide your time index by T.
class Net(nn.Module):
    def __init__(self, num_latent_features=32, num_embedding_features=16):
        super().__init__()
        self.num_embedding_features = num_embedding_features
        self.num_latent_features = num_latent_features
        self.fc_in = nn.Linear(2, num_latent_features)
        self.fc_emb = nn.Linear(num_embedding_features, num_latent_features)
        self.fc1 = nn.Linear(num_latent_features, num_latent_features)
        self.fc2 = nn.Linear(num_latent_features, num_latent_features)
        self.fc_out = nn.Linear(num_latent_features, 2)

    def embedding(self, t):
        # We assume that t is a n-dimensional vector with values in [0,1]
        # each element in t gives the time for each element in the batch
        num_frequencies = self.num_embedding_features // 2
        frequencies = torch.logspace(
            0, 3, num_frequencies, device=t.device, dtype=t.dtype
        )
        cos_feats = torch.cos(2 * np.pi * frequencies.unsqueeze(0) * t.unsqueeze(1))
        sin_feats = torch.sin(2 * np.pi * frequencies.unsqueeze(0) * t.unsqueeze(1))
        return torch.hstack([cos_feats, sin_feats])

    def forward(self, x, t):
        t_embedding = self.embedding(t)
        # Create sinusoidal features and apply the silu activation
        t_embedding = torch.nn.functional.silu(self.embedding(t))

        # linear combination of space and time features
        x = F.silu(self.fc_in(x) + self.fc_emb(t_embedding))
        # now apply a simple feed forward network with relu activations.
        # note: we skip dropout for simplicity.
        x = F.silu(self.fc1(x))
        x = F.silu(self.fc2(x))
        # transform back
        x = self.fc_out(x)
        return x


def gen_betas(ts = np.linspace(0, 1, 101)):
    ts = np.array(ts)
    s = 0.08
    gs = np.cos(np.pi / 2 * ((ts + s) / (1 + s))) ** 2
    betas = np.minimum(1 - gs[1:] / gs[:-1], 0.999)
    return betas

def gen_alphas(ts = np.linspace(0, 1, 101)):
    ts = np.array(ts)
    betas = gen_betas(ts)
    alphas = np.array([1, *np.cumprod(1 - betas)])
    # simpler scheme with fixed beta for comparison
    # betas = 0.05*np.ones(T)
    return alphas


def task1_plot_Xt():
    # Task 1: for the given set of T and beta plot the generating distribution q(X_t) for different t=0,30,60,100
    # As beta we use the scheme proposed in the lecture
    n = 1000
    Xs = sample_q_D(n)
    eps = np.random.randn(n, 2)

    plt.rcParams.update({"text.usetex": True, "font.family": "serif"})
    fig, axs = plt.subplots(
        1, 4, layout="constrained", figsize=(6.375, 1.8), sharex=True, sharey=True
    )
    for a, ax in zip(alphas[[0, 30, 60, 100]], axs):
        Ys = np.sqrt(a) * Xs + np.sqrt(1 - a) * eps
        ax.scatter(*Ys.T, c="black", s=2)
    plt.show()


# Task 2: implement the loss function for gradient descent (eq 76 in th script, or L_simple in the background material)
# implement by sampling a random time step t in 0,..,T
# params:
#    Xs: a batch of samples from the dataset.
#    model: the model for learning epsilon.
def loss(Xs, model):
    eta = torch.randn_like(Xs)
    alphas = torch.tensor(gen_alphas())
    ts = torch.randint(len(alphas), len(Xs))
    eta_pred = model(torch.sqrt(alphas[ts]) * Xs + torch.sqrt(1 - alphas[ts]) * eta, t)
    return F.mse_loss(eta, eta_pred)


# train loop. added for your convenience.
train_loader = torch.utils.data.DataLoader(
    torch.tensor(sample_q_D(), dtype=torch.float32), batch_size=10
)
model = Net()
optimizer = optim.Adam(model.parameters(), lr=0.001)
model.train()
num_epochs = 0
for e in range(num_epochs):
    if e % (num_epochs // 10) == 0:
        print("epoch:", e)
    for data in train_loader:
        optimizer.zero_grad()
        l = loss(data, model)
        l.backward()
        optimizer.step()


# Task 3: generate samples from the learned model
# num: number of samples to generate
# model: the trained model
def generate_samples(model, n):
    ts = np.linspace(0,1,101)[:-1]
    alphas = torch.flip(torch.tensor(gen_alphas(ts), dtype=torch.float32), [0])[:-1]
    betas = torch.flip(torch.tensor(gen_betas(ts), dtype=torch.float32), [0])
    ts = torch.flip(torch.tensor(ts, dtype=torch.float32), [0])
    print(alphas, betas, ts)
    Xs = torch.randn(n, 2)
    for t, a, b in zip(torch.tensor(ts), alphas, betas):
        Xs = (1/(torch.sqrt(1-b))) * (
            Xs - (b/torch.sqrt(1-a)*model(Xs, torch.tensor([t])))
        )
    return Xs


samples = generate_samples(model, 500).detach().numpy()

plt.figure()
plt.scatter(Xs[:, 0], Xs[:, 1], label="truth")
plt.scatter(samples[:, 0], samples[:, 1], label="generated")
plt.legend()
plt.show()
