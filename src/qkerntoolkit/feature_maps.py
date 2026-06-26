"""Registry of quantum feature maps selectable by `QuantumKernelClassifier`.

Each entry returns a (circuit, trainable_parameters) pair:
  - circuit:              a qiskit QuantumCircuit acting on `num_qubits` qubits
  - trainable_parameters: list of Parameter objects inside `circuit` that the
                           classifier is allowed to optimize via kernel-target
                           alignment (empty list = fixed, untrained map)

"qsm" reproduces the trainable feature map from the original notebook:
a ZZFeatureMap data-encoding layer composed with a RealAmplitudes ansatz,
whose ansatz weights are tuned by COBYLA against kernel-target alignment loss.
"""

from qiskit.circuit.library import zz_feature_map, z_feature_map, pauli_feature_map, RealAmplitudes
from qiskit import QuantumCircuit


def _qsm(num_qubits, reps=1, entanglement="linear", ansatz_reps=1):
    data_map = zz_feature_map(feature_dimension=num_qubits, reps=reps, entanglement=entanglement)
    ansatz = RealAmplitudes(num_qubits, reps=ansatz_reps, entanglement=entanglement)
    circuit = data_map.compose(ansatz)
    return circuit, list(ansatz.parameters)


def _zz(num_qubits, reps=2, entanglement="linear", **_):
    circuit = zz_feature_map(feature_dimension=num_qubits, reps=reps, entanglement=entanglement)
    return circuit, []


def _z(num_qubits, reps=2, **_):
    circuit = z_feature_map(feature_dimension=num_qubits, reps=reps)
    return circuit, []


def _pauli(num_qubits, reps=2, entanglement="linear", paulis=None, **_):
    paulis = paulis or ["Z", "ZZ"]
    circuit = pauli_feature_map(
        feature_dimension=num_qubits, reps=reps, entanglement=entanglement, paulis=paulis
    )
    return circuit, []


_REGISTRY = {
    "qsm": _qsm,
    "zz": _zz,
    "z": _z,
    "pauli": _pauli,
}


def available_feature_maps():
    """Names of feature maps built into the registry."""
    return list(_REGISTRY.keys())


def get_feature_map(feature_map, num_qubits, **kwargs):
    """Resolve `feature_map` into a (QuantumCircuit, trainable_parameters) pair.

    feature_map may be:
      - a string key in the registry ("qsm", "zz", "z", "pauli")
      - a tuple (QuantumCircuit, trainable_parameters) supplied directly
      - a bare QuantumCircuit (treated as fixed, no trainable parameters)
    """
    if isinstance(feature_map, str):
        key = feature_map.lower()
        if key not in _REGISTRY:
            raise ValueError(
                f"Unknown feature_map '{feature_map}'. "
                f"Available: {available_feature_maps()}, or pass your own QuantumCircuit."
            )
        return _REGISTRY[key](num_qubits, **kwargs)

    if isinstance(feature_map, tuple) and len(feature_map) == 2:
        circuit, trainable_parameters = feature_map
        return circuit, list(trainable_parameters)

    if isinstance(feature_map, QuantumCircuit):
        return feature_map, []

    raise TypeError(
        "feature_map must be a registry name (str), a QuantumCircuit, "
        "or a (QuantumCircuit, trainable_parameters) tuple."
    )
