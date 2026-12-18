import pytest
import torch

from ebrain.cl.replay import ReservoirBuffer


def _offer(buffer: ReservoirBuffer, n: int, chunk: int = 32) -> None:
    ids = torch.arange(n)
    for part in ids.split(chunk):
        buffer.add(part.view(-1, 1, 1, 1).to(torch.int32), part)


def test_keeps_everything_until_full_then_stays_at_capacity() -> None:
    buffer = ReservoirBuffer(50, seed=0)
    _offer(buffer, 40)
    assert sorted(buffer.labels.tolist()) == list(range(40))
    _offer(buffer, 100)
    assert len(buffer) == 50
    assert buffer.offered == 140


def test_images_and_labels_stay_aligned() -> None:
    buffer = ReservoirBuffer(20, seed=1)
    _offer(buffer, 500)
    x, y = buffer.sample(20)
    assert torch.equal(x.flatten().long(), y)


def test_every_item_is_kept_with_equal_probability() -> None:
    capacity, offered, trials = 20, 100, 600
    counts = torch.zeros(offered)
    for seed in range(trials):
        buffer = ReservoirBuffer(capacity, seed)
        _offer(buffer, offered)
        counts[buffer.labels] += 1
    # Kept with p = 0.2: early, middle and late items alike (standard error of each mean < 0.005).
    for part in (counts / trials).split(20):
        assert float(part.mean()) == pytest.approx(0.2, abs=0.02)


def test_sample_has_no_repeats_and_is_capped_by_the_content() -> None:
    buffer = ReservoirBuffer(50, seed=0)
    _offer(buffer, 10)
    _, y = buffer.sample(32)
    assert sorted(y.tolist()) == list(range(10))


def test_bytes_are_the_budget_not_the_fill_level() -> None:
    buffer = ReservoirBuffer(2000, seed=0)
    buffer.add(torch.zeros(1, 3, 32, 32, dtype=torch.uint8), torch.zeros(1, dtype=torch.long))
    assert buffer.nbytes == 2000 * (3 * 32 * 32 + 8)


def test_empty_buffer_cannot_be_sampled() -> None:
    with pytest.raises(RuntimeError, match="empty"):
        ReservoirBuffer(5, seed=0).sample(1)
