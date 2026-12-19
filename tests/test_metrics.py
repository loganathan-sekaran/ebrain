"""Metric functions against a hand-computed accuracy matrix (spec §3.2)."""

import math

import pytest
import torch

from ebrain.cl import metrics

NAN = math.nan
# Rows: after training task j. Columns: test accuracy on task i.
R = torch.tensor(
    [
        [0.9, NAN, NAN],
        [0.6, 0.8, NAN],
        [0.7, 0.5, 1.0],
    ],
    dtype=torch.float64,
)


def test_hand_computed_values() -> None:
    s = metrics.summarize(R)
    assert s["acc"] == pytest.approx((0.7 + 0.5 + 1.0) / 3)
    assert s["bwt"] == pytest.approx(((0.7 - 0.9) + (0.5 - 0.8)) / 2)
    assert s["forgetting"] == pytest.approx(((0.9 - 0.7) + (0.8 - 0.5)) / 2)
    assert s["learning_accuracy"] == pytest.approx((0.9 + 0.8 + 1.0) / 3)


def test_forgetting_uses_the_best_earlier_accuracy_not_the_diagonal() -> None:
    r = R.clone()
    r[1, 0] = 0.95  # task 0 improved while learning task 1
    assert metrics.forgetting(r) == pytest.approx(((0.95 - 0.7) + (0.8 - 0.5)) / 2)
    assert metrics.backward_transfer(r) == pytest.approx(metrics.backward_transfer(R))


def test_forward_transfer_skips_the_first_task() -> None:
    single = torch.tensor([0.1, 0.7, 0.9], dtype=torch.float64)
    assert metrics.forward_transfer_st(R, single) == pytest.approx(((0.8 - 0.7) + (1.0 - 0.9)) / 2)


def test_missing_entries_are_rejected() -> None:
    r = R.clone()
    r[2, 1] = NAN
    with pytest.raises(ValueError, match="missing"):
        metrics.summarize(r)


def test_confidence_interval_uses_student_t() -> None:
    ci = metrics.mean_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    # sd = sqrt(2.5), t(0.975, 4) = 2.776445
    assert ci.mean == pytest.approx(3.0)
    assert ci.high - ci.mean == pytest.approx(2.776445 * math.sqrt(2.5) / math.sqrt(5), rel=1e-5)
    assert ci.mean - ci.low == pytest.approx(ci.high - ci.mean)


def test_confidence_interval_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        metrics.mean_ci([1.0])
    with pytest.raises(ValueError, match="NaN"):
        metrics.mean_ci([1.0, NAN])
