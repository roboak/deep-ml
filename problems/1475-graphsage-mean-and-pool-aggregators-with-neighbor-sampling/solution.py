import numpy as np

def ReLU(x):
    return np.where(x>0, x, 0)

def sample_neighbors(neighbors, num_samples, rng):
    # TODO: all neighbours (sorted) if few enough, else rng.choice without replacement, sorted
    if num_samples is None or len(neighbors) <= num_samples:
        return np.sort(neighbors)
    else:
        return sorted(rng.choice(neighbors, num_samples,replace=False))
    


def sampled_neighbor_lists(adj_list, num_samples, rng):
    neighbor_lists = [sample_neighbors(neighbors, num_samples, rng) for neighbors in adj_list]
    return neighbor_lists


def mean_aggregator(X, neighbor_lists):
    # TODO: mean of neighbour rows, zeros when empty
    res = np.zeros(X.shape)
    for i in range(X.shape[0]):
        if len(neighbor_lists[i]) > 0:
            res[i,:] = np.mean(X[neighbor_lists[i]], axis=0)
    return res

def pool_aggregator(X, neighbor_lists, W_pool, b_pool):
    output_dim = W_pool.shape[1]
    res = np.zeros((X.shape[0], output_dim))

    for i in range(X.shape[0]):
        if len(neighbor_lists[i]) > 0:
            neighbors = X[neighbor_lists[i]]

            transformed = ReLU(neighbors @ W_pool + b_pool)

            res[i] = np.max(transformed, axis=0)

    return res


def sage_layer(X, neighbor_lists, W_self, W_neigh,
               aggregator="mean", W_pool=None,
               b_pool=None, normalize=True):

    if aggregator == "mean":
        N = mean_aggregator(X, neighbor_lists)

    elif aggregator == "pool":
        N = pool_aggregator(X, neighbor_lists, W_pool, b_pool)

    else:
        raise ValueError("Unknown aggregator")

    H = ReLU(X @ W_self + N @ W_neigh)

    if normalize:
        norms = np.linalg.norm(H, axis=1, keepdims=True)

        H = np.divide(
            H,
            norms,
            out=np.zeros_like(H, dtype=float),
            where=norms != 0
        )

    return H

