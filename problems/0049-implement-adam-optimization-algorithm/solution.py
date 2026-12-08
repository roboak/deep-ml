import numpy as np

def adam_optimizer(f, grad, x0, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, num_iterations=10):
    # Note: `f` is accepted only for interface parity with the PyTorch/Tinygrad
    # variants, which derive gradients from it via autograd. This version uses
    # `grad` only — the objective value `f` is never evaluated.
    # Your code here
    x = x0
    m1, m2 = np.zeros_like(x), np.zeros_like(x)
    for t in range(1, num_iterations+1):
        g = grad(x)
        m1 = beta1*m1 + (1-beta1)*g
        m2 = beta2*m2 + (1-beta2)*(g**2)
        m1_hat = m1 / (1 - beta1**t)
        m2_hat = m2 / (1 - beta2**t)

        delta = m1_hat/(np.sqrt(m2_hat) + epsilon)
        x = x - learning_rate*delta
        # print (m1_hat, m2_hat)

    return x