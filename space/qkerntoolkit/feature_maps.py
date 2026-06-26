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
from qiskit.circuit import ParameterVector
from qiskit import QuantumCircuit


_DATA_MAP_BUILDERS = {
    "zz": zz_feature_map,
    "z": lambda feature_dimension, reps, entanglement=None: z_feature_map(
        feature_dimension=feature_dimension, reps=reps
    ),
}


def _qsm(num_qubits, reps=1, entanglement="linear", ansatz_reps=1, data_map="zz"):
    builder = _DATA_MAP_BUILDERS.get(data_map)
    if builder is None:
        raise ValueError(f"Unknown data_map '{data_map}'. Use 'zz' or 'z'.")
    base = builder(feature_dimension=num_qubits, reps=reps, entanglement=entanglement)
    ansatz = RealAmplitudes(num_qubits, reps=ansatz_reps, entanglement=entanglement)
    circuit = base.compose(ansatz)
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


def _rz_ry_cz(num_qubits, reps=1, **_):
    """Data and trainable weight share a layer: H, RZ(data), RY(weight) per
    qubit, then a linear CZ entangling chain. Matches:

        for i in range(num_qubits):
            circuit.h(i)
            circuit.rz(data_params[i], i)
            circuit.ry(weight_params[i], i)
        for i in range(num_qubits - 1):
            circuit.cz(i, i + 1)
    """
    data_params = ParameterVector("x_data", num_qubits)
    weight_params = ParameterVector("theta_weights", num_qubits)
    circuit = QuantumCircuit(num_qubits, name="rz_ry_cz")
    for _ in range(reps):
        for i in range(num_qubits):
            circuit.h(i)
            circuit.rz(data_params[i], i)
            circuit.ry(weight_params[i], i)
        for i in range(num_qubits - 1):
            circuit.cz(i, i + 1)
    return circuit, list(weight_params)


def _zz_prescaled(num_qubits, reps=1, entanglement="linear", **_):
    """Trainable RZ(theta) scaling layer applied BEFORE the (fixed) data
    encoding, rather than an ansatz composed after it:

        scaling_layer: RZ(theta_j) on each qubit
        trainable_fm = scaling_layer.compose(zz_feature_map(...))
    """
    training_params = ParameterVector("theta", num_qubits)
    scaling_layer = QuantumCircuit(num_qubits)
    for j in range(num_qubits):
        scaling_layer.rz(training_params[j], j)
    base_fm = zz_feature_map(feature_dimension=num_qubits, reps=reps, entanglement=entanglement)
    circuit = scaling_layer.compose(base_fm)
    return circuit, list(training_params)


_ROTATION_GATES = {"rx": QuantumCircuit.rx, "ry": QuantumCircuit.ry, "rz": QuantumCircuit.rz}
_ENTANGLER_GATES = {"cx": QuantumCircuit.cx, "cy": QuantumCircuit.cy, "cz": QuantumCircuit.cz}


def _rotation_map(num_qubits, rotation, entangler=None, reps=1, **_):
    """H + single-qubit rotation per qubit, optionally followed by a linear
    nearest-neighbor entangling layer, repeated `reps` times. Matches:

        for i in range(num_qubits):
            circuit.h(i)
            circuit.<rotation>(x[i], i)
        for i in range(num_qubits - 1):
            circuit.<entangler>(i, i + 1)
    """
    x = ParameterVector("x", num_qubits)
    name = rotation if entangler is None else f"{rotation}_{entangler}"
    circuit = QuantumCircuit(num_qubits, name=name)
    rot_gate = _ROTATION_GATES[rotation]
    ent_gate = _ENTANGLER_GATES[entangler] if entangler else None

    for _ in range(reps):
        for i in range(num_qubits):
            circuit.h(i)
            rot_gate(circuit, x[i], i)
        if ent_gate is not None:
            for i in range(num_qubits - 1):
                ent_gate(circuit, i, i + 1)
    return circuit, []


_REGISTRY = {
    "qsm": _qsm,
    "zz": _zz,
    "z": _z,
    "pauli": _pauli,
    "rx": lambda num_qubits, reps=1, **kw: _rotation_map(num_qubits, "rx", None, reps),
    "ry": lambda num_qubits, reps=1, **kw: _rotation_map(num_qubits, "ry", None, reps),
    "rz": lambda num_qubits, reps=1, **kw: _rotation_map(num_qubits, "rz", None, reps),
    "rx_cx": lambda num_qubits, reps=1, **kw: _rotation_map(num_qubits, "rx", "cx", reps),
    "ry_cy": lambda num_qubits, reps=1, **kw: _rotation_map(num_qubits, "ry", "cy", reps),
    "rz_cz": lambda num_qubits, reps=1, **kw: _rotation_map(num_qubits, "rz", "cz", reps),
    "rz_ry_cz": _rz_ry_cz,
    "zz_prescaled": _zz_prescaled,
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
