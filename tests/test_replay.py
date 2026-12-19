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
    x, y, _ = buffer.sample(20)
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
    _, y, _ = buffer.sample(32)
    assert sorted(y.tolist()) == list(range(10))


def test_bytes_are_the_budget_not_the_fill_level() -> None:
    buffer = ReservoirBuffer(2000, seed=0)
    buffer.add(torch.zeros(1, 3, 32, 32, dtype=torch.uint8), torch.zeros(1, dtype=torch.long))
    assert buffer.nbytes == 2000 * (3 * 32 * 32 + 8)


def test_sampling_below_a_label_returns_only_earlier_classes() -> None:
    buffer = ReservoirBuffer(50, seed=0)
    _offer(buffer, 40)
    assert sorted(buffer.sample(32, below_label=10).y.tolist()) == list(range(10))


def test_stored_logits_stay_with_their_sample_and_mark_missing_outputs() -> None:
    buffer = ReservoirBuffer(5, seed=0, logit_width=4)
    ids = torch.arange(60)
    for part in ids.split(10):
        # Narrow logits first, wide ones later: an overwritten slot must not keep old values.
        width = 4 if int(part[0]) < 20 else 2
        logits = part.float().unsqueeze(1).expand(-1, width)
        buffer.add(part.view(-1, 1, 1, 1), part, logits)
    _, y, stored = buffer.sample(5)
    assert stored is not None
    assert (y >= 20).any()
    for label, row in zip(y.tolist(), stored, strict=True):
        width = 4 if label < 20 else 2
        assert row[:width].tolist() == [label] * width
        assert row[width:].isnan().all()
    assert buffer.logit_nbytes == 5 * 4 * 4


def test_logits_are_required_exactly_when_stored() -> None:
    x, y = torch.zeros(1, 1, 2, 2), torch.zeros(1, dtype=torch.long)
    with pytest.raises(ValueError, match="logits"):
        ReservoirBuffer(5, seed=0, logit_width=2).add(x, y)
    with pytest.raises(ValueError, match="logits"):
        ReservoirBuffer(5, seed=0).add(x, y, torch.zeros(1, 2))


def test_empty_buffer_cannot_be_sampled() -> None:
    with pytest.raises(RuntimeError, match="empty"):
        ReservoirBuffer(5, seed=0).sample(1)
