import subprocess
import sys

from qgan.train import TrainingConfig, train


def test_train_returns_epoch_metrics():
    history = train(
        TrainingConfig(
            n_qubits=2,
            latent_dim=2,
            n_layers=1,
            epochs=1,
            batch_size=4,
            steps_per_epoch=1,
            dataset_size=8,
            seed=13,
        )
    )

    assert len(history) == 1
    assert history[0].epoch == 1
    assert history[0].generator_loss > 0
    assert history[0].discriminator_loss > 0


def test_training_cli_smoke():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "qgan.train",
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--steps-per-epoch",
            "1",
            "--dataset-size",
            "8",
            "--n-layers",
            "1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert "Training QGAN baseline" in result.stdout
    assert "Epoch 1:" in result.stdout
