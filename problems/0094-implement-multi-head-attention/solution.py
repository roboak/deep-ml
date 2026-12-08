import numpy as np
from typing import Tuple

def softmax(x):
    # seq_len, seq_len
    max_val= np.max(x, axis = 1, keepdims=True)
    val = np.exp(x - max_val)
    return val / np.sum(val, axis = 1, keepdims=True)


def compute_qkv(X: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Query, Key, and Value matrices.
    
    Args:
        X: Input matrix of shape (seq_len, d_model)
        W_q, W_k, W_v: Weight matrices of shape (d_model, d_model)
    
    Returns:
        Q, K, V matrices each of shape (seq_len, d_model)
    """
    # Your code here
    return X@W_q, X@W_k, X@W_v
    

def self_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """
    Compute scaled dot-product self-attention.
    
    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_k)
    
    Returns:
        Attention output of shape (seq_len, d_k)
    """
    # Your code here
    return softmax((Q@K.T)/np.sqrt(Q.shape[1]))@V

def multi_head_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, n_heads: int) -> np.ndarray:
    """
    Compute multi-head attention.
    
    Args:
        Q, K, V: Matrices of shape (seq_len, d_model)
        n_heads: Number of attention heads
    
    Returns:
        Attention output of shape (seq_len, d_model)
    """
    # Your code here
    seq_len, d_model = Q.shape
    d_per_head = d_model // n_heads

    def split_data(X):
        return X.reshape(n_heads, seq_len, d_per_head)
    
    Q1 = Q.reshape(seq_len, n_heads, d_per_head).transpose(1, 0, 2)
    K1 = K.reshape(seq_len, n_heads, d_per_head).transpose(1, 0, 2)
    V1 = V.reshape(seq_len, n_heads, d_per_head).transpose(1, 0, 2)


    # print ("head in shape: ", K1.shape)
    out = []
    for head in range(n_heads):
        res = self_attention(Q1[head], K1[head], V1[head])
        # print ("head out shape: ", res.shape)
        out.append(res)
    
    out_numpy = np.stack(out)
    # n_heads, seq_len, d
    # print ("before reshape:", out_numpy.shape)

    # seq_len, n_heads, d
    out_numpy  = np.transpose(out_numpy, (1,0,2))
    out_numpy = out_numpy.reshape(seq_len, d_model)

    # print (out_numpy.shape)
    return out_numpy