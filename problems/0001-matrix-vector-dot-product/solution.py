import torch

def matrix_dot_vector(a, b) -> torch.Tensor:
    """
    Compute the product of matrix `a` and vector `b` using PyTorch.
    Inputs can be Python lists, NumPy arrays, or torch Tensors.
    Returns a 1-D tensor of length m, or tensor(-1) if dimensions mismatch.
    """
    # Your implementation here
    dim_a = a.shape
    dim_b = b.shape
    if dim_a[-1] != dim_b[0]:
        return torch.tensor(-1)
    return torch.matmul(a,b)
