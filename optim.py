import numpy as np

class Optimizer:
    def __init__(self, name, lr, beta=0.9):
        self.name, self.lr, self.beta, self.t, self.s = name, lr, beta, 0, {}

    def step(self, params, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            if self.name in ("bgd", "sgd", "minibatch"):
                p -= self.lr * g
                continue
            m, v = self.s.setdefault(i, [np.zeros_like(p), np.zeros_like(p)])
            if self.name == "momentum":
                m[:] = self.beta * m + g
                p -= self.lr * m
            elif self.name == "rmsprop":
                v[:] = 0.9 * v + 0.1 * g * g
                p -= self.lr * g / (np.sqrt(v) + 1e-8)
            else:
                m[:] = 0.9 * m + 0.1 * g
                v[:] = 0.999 * v + 0.001 * g * g
                p -= self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)
