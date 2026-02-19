import numpy as np
import pymc3 as pm
import matplotlib.pyplot as plt

# Generate synthetic data
np.random.seed(42)
n = 100
d = 2
k = 1

X = np.random.normal(size=(n, d))
X[:, 1] = X[:, 0] + np.random.normal(scale=0.1, size=n)

# Probabilistic PCA model
with pm.Model() as pca_model:
    W = pm.Normal('W', 0, 1, shape=(d, k))
    Z = pm.Normal('Z', 0, 1, shape=(n, k))
    sigma = pm.HalfNormal('sigma', 1)

    X_obs = pm.Normal('X_obs', mu=pm.math.dot(Z, W.T), sigma=sigma, observed=X)

    trace = pm.sample(1000, return_inferencedata=False)

# Plot the results
plt.figure(figsize=(7, 7))
plt.scatter(X[:, 0], X[:, 1], c='b', label='True data')
plt.scatter(trace['Z'][:, :, 0].mean(axis=0), trace['Z'][:, :, 0].mean(axis=0) * trace['W'][:, 0, 0].mean(), c='r', label='Inferred latent variables')
plt.xlabel('X1')
plt.ylabel('X2')
plt.legend()
plt.title('Probabilistic PCA')
plt.show()
