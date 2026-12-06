# --- cell 2 ---
# K = np.random.randn(4, 8, 32)
# Q = np.random.randn(4, 8, 32)
# val = Q@np.transpose(K, (0, 2, 1))
# print(val.shape)

# --- cell 1 ---
import numpy as np

def softmax(x):
    # x dimension = B, seq_len, seq_len
    max_val = np.max(x, axis = 2, keepdims = True)
    exp_val = np.exp(x - max_val)
    return exp_val / np.sum(exp_val, axis = 2, keepdims = True)
    

def attention(Q, K, V):
    """
    Compute attention over a sequence.
    
    Args:
        Q: Query matrix, shape (batch_size, query_len, dim)
        K: Key matrix, shape (batch_size, key_len, dim)
        V: Value matrix, shape (batch_size, key_len, dim)
    
    Returns:
        output: Attended values, shape (batch_size, query_len, dim)
    
    The attention mechanism should:
    1. Compute compatibility between queries and keys
    2. Convert to attention weights (non-negative, sum to 1)
    3. Use weights to compute weighted sum of values
    """
    batch_size, query_len, dim = Q.shape
    _, key_len, _ = K.shape
    
    # Your implementation here
    # Hint: Think about how queries "ask questions" and keys "provide answers"
    return softmax(Q@np.transpose(K, (0, 2, 1)) / np.sqrt(dim))@V