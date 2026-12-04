import numpy as np


class Linear:
    """dL/dX = (dL/dY) @ W
    dL/dW[i, j] = sum((dL/dY)[..., i] * X[..., j])
    dL/db[i] = sum((dL/dY)[..., i])
    """

    def __init__(self, in_features, out_features, rng, dtype=np.float32):
        bound = in_features ** -0.5
        self.weight = rng.uniform(-bound, bound, (out_features, in_features)).astype(dtype)
        self.bias = np.zeros(out_features, dtype=dtype)

    def forward(self, x):
        self.x = x
        return x @ self.weight.T + self.bias

    def backward(self, grad_output):
        rows = self.x.reshape(-1, self.weight.shape[1])
        grad_rows = grad_output.reshape(-1, self.weight.shape[0])
        self.dweight = grad_rows.T @ rows
        self.dbias = grad_rows.sum(axis=0)
        return grad_output @ self.weight


class ReLU:
    """dL/dX = (dL/dY) * 1[X > 0]"""

    def forward(self, x):
        self.positive = x > 0
        return np.maximum(x, 0)

    def backward(self, grad_output):
        return grad_output * self.positive


class MSELoss:
    """dL/dY = 2 * (Y - T) / Y.size"""

    def forward(self, prediction, target):
        if prediction.shape != target.shape:
            raise ValueError("Prediction and target must have the same shape")
        self.error = prediction - target
        return np.mean(self.error ** 2)

    def backward(self, grad_output=1.0):
        return (2.0 * grad_output / self.error.size) * self.error


class MLP:
    def __init__(self, in_features=784, hidden_features=128, out_features=10,
                 *, seed=42, dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.linear1 = Linear(in_features, hidden_features, rng, dtype)
        self.relu = ReLU()
        self.linear2 = Linear(hidden_features, out_features, rng, dtype)

    def forward(self, x):
        hidden = self.relu.forward(self.linear1.forward(x))
        return self.linear2.forward(hidden)

    def backward(self, grad_output):
        grad_hidden = self.linear2.backward(grad_output)
        return self.linear1.backward(self.relu.backward(grad_hidden))

    def step(self, learning_rate):
        for layer in (self.linear1, self.linear2):
            layer.weight -= learning_rate * layer.dweight
            layer.bias -= learning_rate * layer.dbias
