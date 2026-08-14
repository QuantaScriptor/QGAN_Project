"""Utilities and optional chemistry helpers."""

from __future__ import annotations


_MOLECULES = {
    "H2O": (
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.0, -0.757, 0.587], [0.0, 0.757, 0.587]],
    ),
    "CH4": (
        ["C", "H", "H", "H", "H"],
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.089],
            [1.026, 0.0, -0.363],
            [-0.513, -0.889, -0.363],
            [-0.513, 0.889, -0.363],
        ],
    ),
}


def interact_with_user_for_problem_definition() -> dict[str, str]:
    print("Enter the geometry of the molecule (e.g., H2O, CH4):")
    geometry = input("Geometry: ")
    return {"geometry": geometry}


def molecule(geometry: str):
    """Create a PennyLane molecule for supported demo geometries."""

    try:
        import pennylane as qml
    except ImportError as exc:
        raise ImportError("Install qgan-project dependencies to use molecule helpers.") from exc

    try:
        symbols, coordinates = _MOLECULES[geometry.upper()]
    except KeyError as exc:
        supported = ", ".join(sorted(_MOLECULES))
        raise ValueError(f"Unsupported molecule geometry. Supported: {supported}") from exc

    return qml.qchem.Molecule(symbols=symbols, coordinates=coordinates)


Molecule = molecule
