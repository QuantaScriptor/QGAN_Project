import torch

from qgan.data import make_dataloader, make_target_distribution


def test_target_distribution_is_deterministic():
    first = make_target_distribution(num_samples=8, n_qubits=2, seed=11)
    second = make_target_distribution(num_samples=8, n_qubits=2, seed=11)

    assert first.shape == (8, 2)
    assert torch.equal(first, second)
    assert torch.all(first <= 1.0)
    assert torch.all(first >= -1.0)


def test_dataloader_batches_samples():
    samples = make_target_distribution(num_samples=8, n_qubits=2, seed=11)
    dataloader = make_dataloader(samples, batch_size=4, seed=11)
    batch = next(iter(dataloader))[0]

    assert batch.shape == (4, 2)
