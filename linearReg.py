import numpy as np

np.random.seed(43)
n = 10000

true_w, true_b = 3.0, -2.0

X = np.random.uniform(-5, 5, size=(n, 1))
y = true_w * X[:, 0] + true_b + np.random.normal(0, 1, size=n)

X1 = np.column_stack((X, np.ones(n)))
result = np.linalg.solve(X1.T @ X1, X1.T @ y)

print(result)