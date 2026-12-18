import pytest
import torch

from ebrain.cl.streams import RawData, batch_indices, crop_flip, make_stream


def _raw(classes: int = 6, per_class: int = 20) -> RawData:
    """Every image holds its own unique id, so samples can be tracked through the split."""
    n = classes * per_class
    y = torch.arange(n) % classes
    x = torch.arange(n).view(-1, 1, 1, 1).expand(n, 1, 4, 4).to(torch.int32).contiguous()
    return RawData(x, y, x[: classes * 5], y[: classes * 5])


def test_tasks_partition_the_training_data() -> None:
    raw = _raw()
    stream = make_stream("split_mnist", raw, 3, 2, 0.1, seed=0)
    ids = [t.train_x[:, 0, 0, 0] for t in stream.tasks] + [
        t.val_x[:, 0, 0, 0] for t in stream.tasks
    ]
    assert sorted(torch.cat(ids).tolist()) == list(range(120))
    for task in stream.tasks:
        assert (len(task.train_x), len(task.val_x), len(task.test_x)) == (36, 4, 10)


def test_labels_are_positions_in_the_class_order() -> None:
    raw = _raw()
    stream = make_stream("split_mnist", raw, 3, 2, 0.1, seed=3)
    for task in stream.tasks:
        for x, y in ((task.train_x, task.train_y), (task.test_x, task.test_y)):
            original = raw.train_y[x[:, 0, 0, 0].long()]
            expected = torch.tensor([task.classes[p - 2 * task.index] for p in y.tolist()])
            assert torch.equal(original, expected)


def test_seed_fixes_the_stream() -> None:
    a, b, c = (make_stream("split_mnist", _raw(), 3, 2, 0.1, seed=s) for s in (1, 1, 2))
    assert [t.classes for t in a.tasks] == [t.classes for t in b.tasks]
    assert torch.equal(a.tasks[0].train_x, b.tasks[0].train_x)
    assert [t.classes for t in a.tasks] != [t.classes for t in c.tasks]


def test_class_count_must_match_the_benchmark() -> None:
    with pytest.raises(ValueError, match="cannot form"):
        make_stream("split_mnist", _raw(), 5, 2, 0.1, seed=0)


def test_batches_reshuffle_every_epoch_and_drop_the_partial_batch() -> None:
    batches = list(batch_indices(70, 32, 2, torch.Generator().manual_seed(0)))
    assert [epoch for epoch, _ in batches] == [0, 0, 1, 1]
    first, second = (torch.cat([i for e, i in batches if e == k]) for k in (0, 1))
    assert len(set(first.tolist())) == 64
    assert not torch.equal(first, second)


def test_crop_flip_only_shifts_and_mirrors() -> None:
    x = torch.arange(1, 1 + 3 * 32 * 32).view(1, 3, 32, 32).repeat(64, 1, 1, 1)
    out = crop_flip(x, torch.Generator().manual_seed(0))
    assert out.shape == x.shape
    padded = torch.nn.functional.pad(x[0], (4, 4, 4, 4))
    windows = [padded[:, t : t + 32, s : s + 32] for t in range(9) for s in range(9)]
    flipped = 0
    for image in out:
        plain = any(torch.equal(image, w) for w in windows)
        mirrored = any(torch.equal(image.flip(-1), w) for w in windows)
        assert plain != mirrored
        flipped += mirrored
    assert 16 < flipped < 48
