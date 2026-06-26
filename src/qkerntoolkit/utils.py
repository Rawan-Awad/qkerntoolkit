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


def scale_to_angles(X_train, X_test=None, feature_range=(0, 2 * np.pi)):
    """MinMax-scale features into an angle range, fit on X_train.

    Rotation-gate feature maps ("rx", "ry", "rz", and their entangled
    variants) encode each feature directly as a gate angle. Raw
    standardized or L2-normalized data doesn't land in a meaningful
    angular range, so scale into `feature_range` (default [0, 2*pi])
    first. Returns the scaled X_train (and X_test, if given) plus the
    fitted scaler in case you need to transform more data later.

    >>> X_train_scaled, X_test_scaled, scaler = scale_to_angles(X_train, X_test)
    """
    from sklearn.preprocessing import MinMaxScaler

    scaler = MinMaxScaler(feature_range=feature_range)
    X_train_scaled = scaler.fit_transform(X_train)
    if X_test is None:
        return X_train_scaled, scaler
    return X_train_scaled, scaler.transform(X_test), scaler
