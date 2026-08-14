import torch

from qgan.metrics import mean_std_distance


def test_mean_std_distance_is_zero_for_identical_samples():
    samples = torch.tensor([[0.0, 1.0], [1.0, 0.0]])

    assert mean_std_distance(samples, samples).item() == 0.0


def test_mean_std_distance_rejects_shape_mismatch():
    real = torch.zeros(2, 2)
    generated = torch.zeros(2, 3)

    try:
        mean_std_distance(real, generated)
    except ValueError as exc:
        assert "same shape" in str(exc)
    else:
        raise AssertionError("Expected shape mismatch to raise ValueError")
