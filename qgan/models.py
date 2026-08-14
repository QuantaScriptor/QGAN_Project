"""Trainable quantum circuit modules for the QGAN baseline."""

from __future__ import annotations

from collections.abc import Iterable

import pennylane as qml
import torch
from torch import nn


def _stack_qnode_result(result: torch.Tensor | Iterable[torch.Tensor]) -> torch.Tensor:
    if isinstance(result, torch.Tensor):
        return result.float()

    values = [
        value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
        for value in result
    ]
    return torch.stack(values).float()


class QuantumGenerator(nn.Module):
    """Hybrid generator that maps latent vectors to quantum expectation values."""

    def __init__(
        self,
        n_qubits: int = 2,
        latent_dim: int = 2,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        if n_qubits < 1:
            raise ValueError("n_qubits must be at least 1")
        if latent_dim < 1:
            raise ValueError("latent_dim must be at least 1")
        if n_layers < 1:
            raise ValueError("n_layers must be at least 1")

        self.n_qubits = n_qubits
        self.latent_dim = latent_dim
        self.n_layers = n_layers
        self.input_projection = nn.Linear(latent_dim, n_qubits)
        self.weights = nn.Parameter(0.05 * torch.randn(n_layers, n_qubits, 3))
        self._device = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(self._device, interface="torch", diff_method="backprop")
        def circuit(features: torch.Tensor, weights: torch.Tensor) -> list[torch.Tensor]:
            for wire in range(n_qubits):
                qml.RY(features[wire], wires=wire)

            for layer in range(n_layers):
                for wire in range(n_qubits):
                    qml.Rot(*weights[layer, wire], wires=wire)
                for wire in range(n_qubits):
                    qml.CNOT(wires=[wire, (wire + 1) % n_qubits])

            return [qml.expval(qml.PauliZ(wire)) for wire in range(n_qubits)]

        self._circuit = circuit

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 2 or latent.shape[1] != self.latent_dim:
            raise ValueError(
                f"latent must have shape (batch_size, {self.latent_dim})"
            )

        features = torch.tanh(self.input_projection(latent))
        samples = [
            _stack_qnode_result(self._circuit(sample, self.weights))
            for sample in features
        ]
        return torch.stack(samples, dim=0)


class QuantumDiscriminator(nn.Module):
    """Hybrid discriminator that scores samples as real or generated."""

    def __init__(self, n_qubits: int = 2, n_layers: int = 2) -> None:
        super().__init__()
        if n_qubits < 1:
            raise ValueError("n_qubits must be at least 1")
        if n_layers < 1:
            raise ValueError("n_layers must be at least 1")

        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.weights = nn.Parameter(0.05 * torch.randn(n_layers, n_qubits, 3))
        self.readout = nn.Linear(n_qubits, 1)
        self._device = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(self._device, interface="torch", diff_method="backprop")
        def circuit(sample: torch.Tensor, weights: torch.Tensor) -> list[torch.Tensor]:
            for wire in range(n_qubits):
                qml.RY(sample[wire], wires=wire)

            for layer in range(n_layers):
                for wire in range(n_qubits):
                    qml.Rot(*weights[layer, wire], wires=wire)
                for wire in range(n_qubits):
                    qml.CNOT(wires=[wire, (wire + 1) % n_qubits])

            return [qml.expval(qml.PauliZ(wire)) for wire in range(n_qubits)]

        self._circuit = circuit

    def forward(self, samples: torch.Tensor) -> torch.Tensor:
        if samples.ndim != 2 or samples.shape[1] != self.n_qubits:
            raise ValueError(f"samples must have shape (batch_size, {self.n_qubits})")

        quantum_features = [
            _stack_qnode_result(self._circuit(sample, self.weights))
            for sample in samples
        ]
        logits = self.readout(torch.stack(quantum_features, dim=0))
        return torch.sigmoid(logits)


DiscriminatorQuantumCircuit = QuantumDiscriminator
GeneratorQuantumCircuit = QuantumGenerator
