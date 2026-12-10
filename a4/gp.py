import numpy as np
import matplotlib.pyplot as plt

def k(x, xp, gamma):
    return np.exp(-gamma*(x-xp)**2)

m = np.zeros(101)
S = np.arange(0,1.01,0.01)
cov = k(S[None,:], S[:,None], 10)

rng = np.random.default_rng()

plt.rcParams.update({"text.usetex": True, "font.family": "serif"})
fig, ax = plt.subplots(1,1, layout="constrained")
for _ in range(10):
    y = rng.multivariate_normal(m, cov)
    ax.plot(S,y)
ax.set(xlabel = "S", ylabel = "f")
plt.show()
