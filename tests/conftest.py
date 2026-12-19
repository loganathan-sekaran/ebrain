import pytest
import torch

# The test models are tiny: one thread is faster than many, and keeps results machine-independent.
torch.set_num_threads(1)


@pytest.fixture(autouse=True)
def _seed_global_rng() -> None:
    """PyTorch seeds its default generator randomly in each process. Runs seed it themselves, but
    tests that call a training step directly would otherwise see different dropout every time."""
    torch.manual_seed(0)
