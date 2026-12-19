import torch

# The test models are tiny: one thread is faster than many, and keeps results machine-independent.
torch.set_num_threads(1)
