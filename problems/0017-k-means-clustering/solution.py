
import math 
import numpy as np

def k_means_clustering(points: list[tuple[float, ...]], k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:
    # Your code here

    # n, d
    points = np.array(points)
    final_centroids = initial_centroids

    # k, d
    final_centroids = np.array(initial_centroids, dtype=np.float64)
    for _ in range(max_iterations):
        # n, k
        distances = np.linalg.norm(points[:, None, :] - final_centroids[None, :, :],axis=2)
        clusters = np.argmin(distances, axis=1)

        # n, k
        mask = np.eye(k)[clusters]    
        
        # k, 1
        counts = np.sum(mask, axis = 0, dtype=np.float32)[:, None]

        # final_centroids = (mask.T @ points)/counts
        final_centroids =np.divide(
            mask.T @ points,
            counts,
            out=final_centroids.copy(),
            where=counts != 0
        )
    
    return [tuple(x) for x in final_centroids.tolist()]
