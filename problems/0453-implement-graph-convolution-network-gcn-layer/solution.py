import numpy as np

def relu(X):
    return np.where(X>0, X, 0)

def gcn_layer(A: np.ndarray, X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    Perform a single GCN layer forward pass.
    
    Args:
        A: Adjacency matrix of shape (N, N)
        X: Node feature matrix of shape (N, F_in)
        W: Weight matrix of shape (F_in, F_out)
        
    Returns:
        Output feature matrix of shape (N, F_out)
    """
    D = np.eye(A.shape[0])
    A_eye = A + np.eye(A.shape[0])
    D = np.sum(A_eye, axis=1)[:, None]*np.eye(A.shape[0])
    D1 = np.sqrt(np.linalg.inv(D))
    A1 = D1@A_eye@D1
    res = relu(A1@X@W)
    return res
    