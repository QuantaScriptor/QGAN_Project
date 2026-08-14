import torch

from qgan.models import QuantumDiscriminator, QuantumGenerator


def test_generator_output_shape_and_gradients():
    generator = QuantumGenerator(n_qubits=2, latent_dim=2, n_layers=1)
    latent = torch.randn(3, 2)

    generated = generator(latent)
    loss = generated.mean()
    loss.backward()

    assert generated.shape == (3, 2)
    assert any(parameter.grad is not None for parameter in generator.parameters())


def test_discriminator_output_shape_and_range():
    discriminator = QuantumDiscriminator(n_qubits=2, n_layers=1)
    samples = torch.randn(3, 2)

    scores = discriminator(samples)

    assert scores.shape == (3, 1)
    assert torch.all(scores >= 0.0)
    assert torch.all(scores <= 1.0)


def test_models_validate_input_shapes():
    generator = QuantumGenerator(n_qubits=2, latent_dim=2)
    discriminator = QuantumDiscriminator(n_qubits=2)

    for model, bad_input in (
        (generator, torch.randn(2, 3)),
        (discriminator, torch.randn(2, 3)),
    ):
        try:
            model(bad_input)
        except ValueError as exc:
            assert "shape" in str(exc)
        else:
            raise AssertionError("Expected invalid shape to raise ValueError")
