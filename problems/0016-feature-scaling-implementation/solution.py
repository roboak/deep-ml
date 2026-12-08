import numpy as np

def feature_scaling(data: np.ndarray) -> (np.ndarray, np.ndarray):
    # Your code here
    # data =  n, d
    mean = np.mean(data, axis = 0, keepdims = True)
    std = np.std(data, axis = 0, keepdims = True)
    # print (std)
    standardized_data = (data - mean)/std

    min_data = np.min(data, axis = 0, keepdims = True)
    max_data = np.max(data, axis = 0, keepdims = True)
    normalized_data = (data - min_data )/ (max_data - min_data)
    return standardized_data, normalized_data