"""QuantumKernelClassifier: a scikit-learn-style estimator that lets you
swap the quantum feature map and the dimensionality reducer independently.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from scipy.optimize import minimize

from qiskit_machine_learning.kernels import (
    FidelityQuantumKernel,
    TrainableFidelityQuantumKernel,
    FidelityStatevectorKernel,
    TrainableFidelityStatevectorKernel,
)
from qiskit_machine_learning.state_fidelities import ComputeUncompute
from qiskit_machine_learning.utils.loss_functions import SVCLoss
from qiskit.primitives import StatevectorSampler

from .feature_maps import get_feature_map
from .qpca import QuantumPCA


class QuantumKernelClassifier(BaseEstimator, ClassifierMixin):
    """Quantum-kernel SVM classifier with a pluggable feature map and a
    pluggable dimensionality reducer.

    Parameters
    ----------
    feature_map : str, QuantumCircuit, or (QuantumCircuit, params) tuple
        Which quantum feature map to encode data with. Built-in registry
        names: "qsm" (trainable ZZFeatureMap + RealAmplitudes, optimized via
        kernel-target alignment -- this is the map from the original
        notebook), "zz", "z", "pauli" (fixed, untrained encodings). You can
        also pass your own QuantumCircuit, optionally paired with a list of
        its trainable Parameter objects.
    reducer : {"qpca", "pca", None} or a fitted-compatible transformer
        Dimensionality reduction applied before the feature map.
        "qpca" uses the QuantumPCA class in this package (swap-test-style
        QPE simulation); "pca" uses scikit-learn's classical PCA; None
        skips reduction (your data must already be qubit-sized).
        You can also pass any object implementing fit/transform.
    n_components : int
        Output dimensionality of the reducer == number of feature-map qubits.
    feature_map_kwargs : dict
        Extra keyword arguments forwarded to the feature map registry
        (e.g. reps, entanglement, paulis).
    reducer_kwargs : dict
        Extra keyword arguments forwarded to the reducer's constructor.
    optimizer : str
        scipy.optimize.minimize method used to tune trainable feature-map
        parameters via kernel-target alignment. Ignored if the feature map
        has no trainable parameters.
    maxiter : int
        Optimizer iteration cap.
    kernel_backend : {"sampler", "statevector"}
        How kernel fidelities are evaluated. "sampler" (default) goes
        through ComputeUncompute + a Sampler primitive -- this is the
        original notebook's behavior, and is what you want if you intend
        to swap in a shot-based or hardware sampler later. "statevector"
        computes fidelities as an exact statevector inner product (no
        sampling step), which removes the finite-shot noise the sampler
        path carries even in simulation -- useful as a noise-free baseline
        to compare against.
    alignment : {"svc_loss", "kta"}
        Objective used to tune trainable feature-map parameters.
        "svc_loss" (default) uses qiskit-machine-learning's SVCLoss.
        "kta" uses kernel-target alignment directly: the normalized
        Frobenius inner product between the kernel matrix and the label
        outer-product matrix, maximized (i.e. minimized as its negative).
        Ignored if the feature map has no trainable parameters.
    svc_kwargs : dict
        Extra keyword arguments forwarded to sklearn's SVC (e.g. `C`,
        `class_weight`) -- the underlying classifier is always
        `SVC(kernel="precomputed", **svc_kwargs)`.
    random_state : int or None
        Seed for reducers/optimizers that accept one.
    verbose : bool
        Print progress.

    Example
    -------
    >>> model = QuantumKernelClassifier(feature_map="qsm", reducer="qpca", n_components=5)
    >>> model.fit(X_train, y_train)
    >>> model.score(X_test, y_test)
    """

    def __init__(
        self,
        feature_map="qsm",
        reducer="qpca",
        n_components=5,
        feature_map_kwargs=None,
        reducer_kwargs=None,
        optimizer="COBYLA",
        maxiter=30,
        kernel_backend="sampler",
        alignment="svc_loss",
        svc_kwargs=None,
        random_state=None,
        verbose=False,
    ):
        self.feature_map = feature_map
        self.reducer = reducer
        self.n_components = n_components
        self.feature_map_kwargs = feature_map_kwargs
        self.reducer_kwargs = reducer_kwargs
        self.optimizer = optimizer
        self.maxiter = maxiter
        self.kernel_backend = kernel_backend
        self.alignment = alignment
        self.svc_kwargs = svc_kwargs
        self.random_state = random_state
        self.verbose = verbose

    # ------------------------------------------------------------------
    def _build_reducer(self):
        kwargs = dict(self.reducer_kwargs or {})
        if self.reducer is None:
            return None
        if self.reducer == "pca":
            return PCA(n_components=self.n_components, random_state=self.random_state, **kwargs)
        if self.reducer == "qpca":
            kwargs.setdefault("random_state", self.random_state)
            kwargs.setdefault("verbose", self.verbose)
            return QuantumPCA(n_components=self.n_components, **kwargs)
        if hasattr(self.reducer, "fit") and hasattr(self.reducer, "transform"):
            return self.reducer
        raise ValueError(
            f"Unknown reducer '{self.reducer}'. Use 'qpca', 'pca', None, "
            "or pass an object with fit/transform."
        )

    def _reduce(self, X, fitting):
        if self._reducer_ is None:
            return np.asarray(X, dtype=float)
        if fitting:
            return self._reducer_.fit_transform(X)
        return self._reducer_.transform(X)

    def _make_kernels(self, circuit, trainable_params):
        """Returns (trainable_kernel_or_None, kernel_factory) for the chosen
        kernel_backend, where kernel_factory(bound_circuit) builds the final
        (non-trainable, weights-bound) kernel used for fit/predict."""
        if self.kernel_backend == "sampler":
            sampler = StatevectorSampler()
            fidelity = ComputeUncompute(sampler=sampler)
            trainable_kernel = None
            if trainable_params:
                trainable_kernel = TrainableFidelityQuantumKernel(
                    fidelity=fidelity, feature_map=circuit, training_parameters=trainable_params
                )
            kernel_factory = lambda bound: FidelityQuantumKernel(fidelity=fidelity, feature_map=bound)
            return trainable_kernel, kernel_factory

        if self.kernel_backend == "statevector":
            trainable_kernel = None
            if trainable_params:
                trainable_kernel = TrainableFidelityStatevectorKernel(
                    feature_map=circuit, training_parameters=trainable_params
                )
            kernel_factory = lambda bound: FidelityStatevectorKernel(feature_map=bound)
            return trainable_kernel, kernel_factory

        raise ValueError(
            f"Unknown kernel_backend '{self.kernel_backend}'. Use 'sampler' or 'statevector'."
        )

    # ------------------------------------------------------------------
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self._reducer_ = self._build_reducer()
        X_reduced = self._reduce(X, fitting=True)
        self.num_qubits_ = X_reduced.shape[1]

        fm_kwargs = dict(self.feature_map_kwargs or {})
        circuit, trainable_params = get_feature_map(self.feature_map, self.num_qubits_, **fm_kwargs)
        self.trainable_parameters_ = trainable_params

        tunable_kernel, kernel_factory = self._make_kernels(circuit, trainable_params)

        if trainable_params:
            rng = np.random.default_rng(self.random_state)
            initial_weights = rng.uniform(0, 2 * np.pi, len(trainable_params))

            y_alignment = np.where(y == np.unique(y)[0], -1, 1)

            if self.alignment == "svc_loss":
                svc_loss = SVCLoss()

                def objective(weights):
                    return svc_loss.evaluate(
                        parameter_values=weights,
                        quantum_kernel=tunable_kernel,
                        data=X_reduced,
                        labels=y_alignment,
                    )
            elif self.alignment == "kta":
                T = np.outer(y_alignment, y_alignment).astype(float)
                T_norm = np.linalg.norm(T, "fro")

                def objective(weights):
                    tunable_kernel.assign_training_parameters(weights)
                    K = tunable_kernel.evaluate(x_vec=X_reduced)
                    K_norm = np.linalg.norm(K, "fro")
                    if K_norm < 1e-12 or T_norm < 1e-12:
                        return 0.0
                    return -np.sum(K * T) / (K_norm * T_norm)
            else:
                raise ValueError(f"Unknown alignment '{self.alignment}'. Use 'svc_loss' or 'kta'.")

            if self.verbose:
                print(f"[QuantumKernelClassifier] tuning {len(trainable_params)} feature-map "
                      f"parameters via {self.optimizer} ({self.kernel_backend} backend, "
                      f"{self.alignment} objective)...")

            result = minimize(
                objective, x0=initial_weights, method=self.optimizer,
                options={"maxiter": self.maxiter},
            )
            self.optimal_weights_ = result.x
            bound_circuit = circuit.assign_parameters(dict(zip(trainable_params, result.x)))
        else:
            self.optimal_weights_ = None
            bound_circuit = circuit

        self.fitted_feature_map_ = bound_circuit
        self.kernel_ = kernel_factory(bound_circuit)

        self._X_train_reduced_ = X_reduced
        kernel_matrix_train = self.kernel_.evaluate(x_vec=X_reduced)

        self.svc_ = SVC(kernel="precomputed", **(self.svc_kwargs or {}))
        self.svc_.fit(kernel_matrix_train, y)
        self.classes_ = self.svc_.classes_
        return self

    def _kernel_matrix_test(self, X):
        X = np.asarray(X, dtype=float)
        X_reduced = self._reduce(X, fitting=False)
        return self.kernel_.evaluate(x_vec=X_reduced, y_vec=self._X_train_reduced_)

    def predict(self, X):
        return self.svc_.predict(self._kernel_matrix_test(X))

    def decision_function(self, X):
        return self.svc_.decision_function(self._kernel_matrix_test(X))

    def score(self, X, y):
        return self.svc_.score(self._kernel_matrix_test(X), y)
