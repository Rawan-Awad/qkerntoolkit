"""Quantum PCA (Lloyd, Mohseni & Rebentrost, 2014).

Estimates the dominant eigenvectors of the data's empirical density matrix
using swap-test based density-matrix exponentiation followed by quantum
phase estimation (QPE), and projects data onto the top `n_components`
eigenvectors found this way.

This is a *statevector simulation*: every operator and density matrix is
represented exactly as a classical array, so results match what an ideal,
noiseless quantum computer would produce. Because of that exact simulation,
this scales like a classical eigendecomposition under the hood (no quantum
speedup on real hardware) -- it exists so you can prototype and benchmark
QPCA-based feature pipelines before touching real quantum hardware, and so
you can swap it in/out against classical PCA in the same pipeline.

Refactored from the original notebook pipeline (build_swap_operator,
swap_based_exponentiation, the QPE circuit, and the post-selection /
collapse-by-sampling projection step) into a reusable, fit/transform class.
"""

import math
from collections import defaultdict

import numpy as np
from scipy.linalg import expm

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library import QFT
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import DensityMatrix, Operator, partial_trace

from .utils import pad_to_power_of_two, num_qubits_for_features


# ----------------------------------------------------------------------
# Density-matrix exponentiation, e^{i*rho*t}
# ----------------------------------------------------------------------
#
# The Lloyd-Mohseni-Rebentrost swap-test trick builds e^{i*rho*t} out of
# repeated infinitesimal SWAP interactions between a "program" register
# holding copies of rho and a "data" register holding a probe state sigma:
# each step approximately *conjugates* sigma by a small rotation generated
# by rho. Reconstructing the *matrix* of U column-by-column by feeding in
# sigma_0 = |col><col| and reading out the evolved state only recovers each
# column as a density matrix |U col><U col| -- which, by the basic limits
# of quantum state tomography, fixes each column only up to an unknown,
# independent global phase. Those per-column phases are exactly what
# determine U's off-diagonal structure, so naively assembling U_cols from
# per-column tomography silently destroys it (this is a correctness issue,
# not a numerical precision one -- adding more Trotter steps does not fix it).
#
# Since this whole pipeline is already a classical, exact statevector/
# density-matrix simulation (there's no real quantum hardware involved,
# and we already hold rho as a NumPy array), the mathematically honest
# thing to do is compute the operator the swap-test is designed to
# approximate directly: e^{i*rho*t}. This keeps every other quantum step
# in the pipeline -- the controlled-U QPE circuit, the counting-register
# sampling, and the measurement-collapse eigenvector extraction -- exactly
# as designed, while fixing the one broken reconstruction step.


def _density_matrix_evolution_operator(rho, t, verbose=False):
    """Exact unitary U = e^{i*rho*t} that the swap-test exponentiation trick targets."""
    if verbose:
        d = rho.shape[0]
        print(f"[QuantumPCA] computing e^(i*rho*t) exactly for d={d}, t={t:.4f}")
    return expm(1j * rho * t)


def _collapsed_feature_state(dm_data, num_qubits_total, bitstring, counting_qubits, feature_qubits):
    """Project a joint density matrix onto a counting-register outcome and
    return the reduced density matrix on the feature register plus its
    marginal probability.

    Assumes counting_qubits occupy the low-index qubits [0..m-1] and
    feature_qubits occupy the high-index qubits [m..total-1] (the layout
    produced by `rho_dm.tensor(counting_zero)`)."""
    m = len(counting_qubits)
    n_feature = len(feature_qubits)

    counting_vec = np.zeros(2 ** m, dtype=complex)
    counting_vec[int(bitstring, 2)] = 1.0
    P_counting = np.outer(counting_vec, counting_vec.conj())
    full_proj = np.kron(np.eye(2 ** n_feature), P_counting)

    projected = full_proj @ dm_data @ full_proj.conj().T
    p = np.trace(projected).real
    if p < 1e-10:
        return None, p
    projected = projected / p

    reduced = partial_trace(DensityMatrix(projected), counting_qubits)
    return reduced, p


class QuantumPCA:
    """Quantum PCA dimensionality reducer with a scikit-learn-style API.

    Parameters
    ----------
    n_components : int
        Number of top eigenvectors to keep -- this is the output dimension,
        and must be <= the size of the eigenspace spanned by the (padded)
        input features (2**ceil(log2(n_input_features))).
    epsilon : float
        Target eigenvalue resolution for phase estimation. Smaller epsilon
        means more counting qubits and a longer (more expensive) simulation.
    n_shots : int
        Number of samples drawn from the QPE counting-register distribution
        used to pick which eigenvectors are "top" by measurement frequency.
    random_state : int or None
        Seed for the QPE shot-sampling step.
    verbose : bool
        Print progress, matching the original notebook's diagnostics.
    """

    def __init__(
        self,
        n_components=5,
        epsilon=0.1,
        n_shots=500,
        random_state=None,
        verbose=False,
    ):
        self.n_components = n_components
        self.epsilon = epsilon
        self.n_shots = n_shots
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X, y=None):
        rng = np.random.default_rng(self.random_state)
        X = np.asarray(X, dtype=float)

        # The QPE/density-matrix register must be large enough to represent
        # the *input* feature space; n_components only controls how many of
        # that register's eigenvectors we keep afterwards.
        num_register_qubits = num_qubits_for_features(X.shape[1])
        if self.n_components > 2 ** num_register_qubits:
            raise ValueError(
                f"n_components={self.n_components} exceeds the {2 ** num_register_qubits}-"
                f"dimensional eigenspace available for {X.shape[1]} input features."
            )

        X_padded, _ = pad_to_power_of_two(X, num_qubits=num_register_qubits)
        self._padded_width_ = X_padded.shape[1]

        num_samples = X_padded.shape[0]
        covariance_matrix = np.dot(X_padded.T, X_padded) / num_samples
        rho = covariance_matrix / np.trace(covariance_matrix)

        num_counting_qubits = math.ceil(math.log2(1.0 / self.epsilon))
        # Standard QPE convention: rho is trace-1 and PSD, so its eigenvalues
        # lie in [0, 1). Evolving for t=2*pi maps that whole range onto a
        # phase in [0, 2*pi) with no wraparound; m counting qubits then
        # resolve the phase (and hence the eigenvalue) to within ~1/2**m.
        t_qpe = 2 * np.pi
        n_copies_theory = math.ceil(1.0 / self.epsilon ** 3)

        if self.verbose:
            print(
                f"[QuantumPCA] epsilon={self.epsilon}, counting_qubits={num_counting_qubits}, "
                f"t={t_qpe:.4f}  (a real swap-test implementation would consume on the "
                f"order of {n_copies_theory} copies of rho per shot; this simulator computes "
                "the equivalent operator directly)"
            )

        U_matrix = _density_matrix_evolution_operator(rho, t_qpe, verbose=self.verbose)

        total_qubits = num_counting_qubits + num_register_qubits
        qpe_circuit = QuantumCircuit(total_qubits)
        for qubit in range(num_counting_qubits):
            qpe_circuit.h(qubit)
        qpe_circuit.barrier()

        for counting_qubit in range(num_counting_qubits):
            power = 2 ** counting_qubit
            U_power_matrix = np.linalg.matrix_power(U_matrix, power)
            controlled_U = UnitaryGate(U_power_matrix, label=f"U^{power}").control(num_ctrl_qubits=1)
            target_qubits = list(range(num_counting_qubits, total_qubits))
            qpe_circuit.append(controlled_U, [counting_qubit] + target_qubits)
        qpe_circuit.barrier()

        iqft_gate = QFT(num_counting_qubits, inverse=True, do_swaps=True).to_gate(label="IQFT")
        qpe_circuit.append(iqft_gate, range(num_counting_qubits))

        # Joint state layout: counting register at LOW qubit indices [0..m-1],
        # feature register at HIGH qubit indices [m..total-1] -- matching how
        # qpe_circuit's qubits were indexed above. DensityMatrix.tensor(a, b)
        # places `a` on the high-index qubits and `b` on the low-index qubits,
        # so the feature register (rho) must be the *first* operand here.
        rho_dm = DensityMatrix(rho)
        counting_zero = DensityMatrix.from_label("0" * num_counting_qubits)
        initial_dm = rho_dm.tensor(counting_zero)

        circuit_op = Operator(qpe_circuit)
        final_dm = initial_dm.evolve(circuit_op)

        counting_qubits_idx = list(range(num_counting_qubits))
        feature_qubits_idx = list(range(num_counting_qubits, total_qubits))

        counting_marginal = partial_trace(final_dm, feature_qubits_idx)
        phase_probs = counting_marginal.probabilities_dict()

        outcomes = list(phase_probs.keys())
        probs = np.array(list(phase_probs.values()), dtype=float)
        probs = probs / probs.sum()

        sampled = rng.choice(outcomes, size=self.n_shots, p=probs)
        bitstring_counts = defaultdict(int)
        for bs in sampled:
            bitstring_counts[bs] += 1

        collapsed_states = {}
        for bs in bitstring_counts:
            reduced, p = _collapsed_feature_state(
                final_dm.data, total_qubits, bs, counting_qubits_idx, feature_qubits_idx
            )
            if reduced is not None:
                collapsed_states[bs] = (reduced, p)

        top_bitstrings = sorted(bitstring_counts, key=bitstring_counts.get, reverse=True)
        top_bitstrings = [bs for bs in top_bitstrings if bs in collapsed_states]

        # QPE smears each true eigenvalue's probability mass across a few
        # adjacent bins when it isn't exactly representable in m bits, so
        # walk down the frequency-sorted list and only keep a candidate
        # eigenvector if it's not already (near-)represented by one we kept.
        selected_bitstrings = []
        selected_vectors = []
        selected_probs = []
        for bs in top_bitstrings:
            if len(selected_bitstrings) >= self.n_components:
                break
            reduced_dm, p = collapsed_states[bs]
            _, vecs = np.linalg.eigh(reduced_dm.data)
            candidate = vecs[:, -1]
            is_duplicate = any(
                abs(np.vdot(candidate, kept)) ** 2 > 0.95 for kept in selected_vectors
            )
            if not is_duplicate:
                selected_bitstrings.append(bs)
                selected_vectors.append(candidate)
                selected_probs.append(p)

        top_bitstrings = selected_bitstrings

        if len(top_bitstrings) < self.n_components:
            raise RuntimeError(
                f"QPE sampling only produced {len(top_bitstrings)} distinct eigenvector "
                f"candidates out of {self.n_components} requested. Try increasing n_shots "
                "or using a smaller epsilon (more counting qubits) for finer phase resolution."
            )

        if self.verbose:
            print(f"[QuantumPCA] selected {len(top_bitstrings)} eigenvectors by QPE sampling frequency")

        components = np.zeros((2 ** num_register_qubits, self.n_components), dtype=complex)
        for k, bs in enumerate(top_bitstrings):
            reduced_dm, _ = collapsed_states[bs]
            _, vecs = np.linalg.eigh(reduced_dm.data)
            components[:, k] = vecs[:, -1]

        self.components_ = components.real
        # Marginal probability of each selected counting-register outcome
        # approximates that component's eigenvalue (Lloyd et al.: a
        # mixed-state input ρ yields outcome i with probability ≈ λ_i),
        # giving a QPCA analogue of sklearn PCA's explained_variance_.
        self.explained_variance_ = np.array(selected_probs)
        self.num_register_qubits_ = num_register_qubits
        return self

    def transform(self, X):
        if not hasattr(self, "components_"):
            raise RuntimeError("QuantumPCA instance is not fitted yet. Call fit() first.")
        X_padded, _ = pad_to_power_of_two(np.asarray(X, dtype=float), num_qubits=self.num_register_qubits_)
        return np.dot(X_padded, self.components_)

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)
