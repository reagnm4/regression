import numpy as np

np.random.seed(43)
n = 100

true_w, true_b = 3.0, -2.0

X = np.random.uniform(-5, 5, size=(n, 1))
y = true_w * X[:, 0] + true_b + np.random.normal(0, 1, size=n)

w = 0.0
b = 0.0
lr = 0.01
epochs = 1000
x = X[:, 0]

for epoch in range(epochs):
    y_pred = (w * x) + b

    residuals = y - y_pred
    dw = -2 * np.mean(residuals * x)
    db = -1 * np.mean(residuals * x)

    w = w - lr * dw
    b = b - lr * db
    
    if epoch % 100 == 0:
        print(epoch, np.mean(residuals ** 2), w, b)