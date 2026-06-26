"""Small shared helpers used by the reducers and classifier."""

import math
import numpy as np


def num_qubits_for_features(num_features: int) -> int:
    """Smallest number of qubits whose basis states can index `num_features` amplitudes."""
    next_power_of_2 = 2 ** math.ceil(np.log2(max(num_features, 1)))
    return int(np.log2(next_power_of_2))


def pad_to_power_of_two(X: np.ndarray, num_qubits: int = None):
    """Zero-pad the feature axis of X out to 2**num_qubits columns.

    If num_qubits is None, it is computed from X's current width.
    Returns (X_padded, num_qubits).
    """
    X = np.asarray(X, dtype=float)
    n_features = X.shape[1]
    if num_qubits is None:
        num_qubits = num_qubits_for_features(n_features)
    width = 2 ** num_qubits
    if width < n_features:
        raise ValueError(
            f"num_qubits={num_qubits} can only address {width} amplitudes, "
            f"but X has {n_features} features."
        )
    X_padded = np.zeros((X.shape[0], width))
    X_padded[:, :n_features] = X
    return X_padded, num_qubits
