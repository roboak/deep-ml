import numpy as np
def linear_regression_normal_equation(X: list[list[float]], y: list[float]) -> list[float]:
    # Your code here, make sure to round
    n_examples, d = len(X), len(X[0])
    X = np.array(X)
    # X = np.concatenate((X, np.ones((n_examples, 1))), axis = 1)
    # print (X.shape)
    y = np.array(y).reshape(n_examples, 1)
    # print(y.shape)
    theta = np.round((np.linalg.inv(X.T @ X) @ X.T @ y).flatten(), 4)
    
    return theta