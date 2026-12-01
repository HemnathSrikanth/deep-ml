import numpy as np
def matrix_dot_vector(a: list[list[int|float]], b: list[int|float]) -> list[int|float]:
    # Return a list where each element is the dot product of a row of 'a' with 'b'.
    # If the number of columns in 'a' does not match the length of 'b', return -1.
    a = np.array(a)
    b = np.array(b)
    a_dim = a.shape
    b_dim = b.shape
    if a_dim[-1] != b_dim[0]:
        return -1
    return np.matmul(a,b)
