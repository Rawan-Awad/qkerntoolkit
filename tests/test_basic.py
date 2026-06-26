import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from qkerntoolkit import QuantumKernelClassifier, QuantumPCA, available_feature_maps


@pytest.fixture
def small_dataset():
    X, y = make_classification(
        n_samples=24, n_features=6, n_informative=4, n_redundant=0, random_state=0
    )
    return train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)


def test_available_feature_maps():
    names = available_feature_maps()
    assert "qsm" in names
    assert "zz" in names


@pytest.mark.parametrize("feature_map", ["zz", "z", "pauli"])
def test_fixed_feature_maps_with_classical_pca(small_dataset, feature_map):
    X_train, X_test, y_train, y_test = small_dataset
    model = QuantumKernelClassifier(
        feature_map=feature_map, reducer="pca", n_components=3, random_state=0
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    assert preds.shape == y_test.shape
    assert set(np.unique(preds)).issubset(set(np.unique(y_train)))


def test_reducer_none_skips_reduction(small_dataset):
    X_train, X_test, y_train, y_test = small_dataset
    model = QuantumKernelClassifier(feature_map="zz", reducer=None, random_state=0)
    model.fit(X_train, y_train)
    assert model.num_qubits_ == X_train.shape[1]
    model.predict(X_test)


def test_quantum_pca_recovers_classical_pca_on_separated_spectrum():
    rng = np.random.default_rng(3)
    n, d_true, d_features = 40, 3, 8
    latent = rng.normal(size=(n, d_true)) * np.array([6, 4, 2.2])
    mixing = rng.normal(size=(d_true, d_features))
    X = latent @ mixing + 0.15 * rng.normal(size=(n, d_features))

    qpca = QuantumPCA(n_components=3, epsilon=0.1, n_shots=3000, random_state=3)
    X_quantum = qpca.fit_transform(X)
    assert X_quantum.shape == (n, 3)

    X_padded = np.zeros((n, 8))
    X_padded[:, :d_features] = X
    cov = X_padded.T @ X_padded / n
    rho = cov / np.trace(cov)
    eigvals, eigvecs = np.linalg.eigh(rho)
    order = np.argsort(eigvals)[::-1][:3]
    overlap = eigvecs[:, order].T @ qpca.components_
    # each row should have one entry with |overlap| close to 1 (matched eigenvector)
    assert np.all(np.max(np.abs(overlap), axis=1) > 0.9)


def test_quantum_kernel_classifier_with_qpca(small_dataset):
    X_train, X_test, y_train, y_test = small_dataset
    model = QuantumKernelClassifier(
        feature_map="zz",
        reducer="qpca",
        n_components=2,
        reducer_kwargs={"epsilon": 0.1, "n_shots": 1500},
        random_state=0,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    assert preds.shape == y_test.shape


def test_qsm_trainable_feature_map_runs(small_dataset):
    X_train, X_test, y_train, y_test = small_dataset
    model = QuantumKernelClassifier(
        feature_map="qsm", reducer="pca", n_components=3, maxiter=5, random_state=0
    )
    model.fit(X_train, y_train)
    assert model.optimal_weights_ is not None
    model.predict(X_test)


@pytest.mark.parametrize("feature_map", ["rx", "ry", "rz", "rx_cx", "ry_cy", "rz_cz"])
def test_rotation_entangler_feature_maps(small_dataset, feature_map):
    X_train, X_test, y_train, y_test = small_dataset
    model = QuantumKernelClassifier(
        feature_map=feature_map, reducer="pca", n_components=3, random_state=0
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    assert preds.shape == y_test.shape


def test_rz_cz_circuit_structure_matches_spec():
    from qkerntoolkit.feature_maps import get_feature_map

    circuit, trainable_params = get_feature_map("rz_cz", 4)
    assert trainable_params == []
    assert circuit.num_parameters == 4
    gate_names = [instr.operation.name for instr in circuit.data]
    # h, rz per qubit (4 + 4), then 3 linear cz couplings
    assert gate_names.count("h") == 4
    assert gate_names.count("rz") == 4
    assert gate_names.count("cz") == 3


@pytest.mark.parametrize("backend", ["sampler", "statevector"])
def test_kernel_backend_switch(small_dataset, backend):
    X_train, X_test, y_train, y_test = small_dataset
    model = QuantumKernelClassifier(
        feature_map="zz", reducer="pca", n_components=3,
        kernel_backend=backend, random_state=0,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    assert preds.shape == y_test.shape


def test_statevector_backend_has_no_shot_noise():
    from qkerntoolkit.feature_maps import get_feature_map
    from qiskit_machine_learning.kernels import FidelityStatevectorKernel

    circuit, _ = get_feature_map("zz", 3)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, 3))

    kernel = FidelityStatevectorKernel(feature_map=circuit)
    K1 = kernel.evaluate(x_vec=X)
    K2 = kernel.evaluate(x_vec=X)
    assert np.allclose(K1, K2)


def test_rz_ry_cz_circuit_structure():
    from qkerntoolkit.feature_maps import get_feature_map

    circuit, trainable_params = get_feature_map("rz_ry_cz", 4)
    assert len(trainable_params) == 4
    assert circuit.num_parameters == 8  # 4 data + 4 trainable
    gate_names = [instr.operation.name for instr in circuit.data]
    assert gate_names.count("h") == 4
    assert gate_names.count("rz") == 4
    assert gate_names.count("ry") == 4
    assert gate_names.count("cz") == 3


def test_zz_prescaled_has_trainable_layer_first():
    from qkerntoolkit.feature_maps import get_feature_map

    circuit, trainable_params = get_feature_map("zz_prescaled", 3)
    assert len(trainable_params) == 3
    first_three_gates = [circuit.data[i].operation.name for i in range(3)]
    assert first_three_gates == ["rz", "rz", "rz"]


def test_qsm_accepts_data_map_choice():
    from qkerntoolkit.feature_maps import get_feature_map

    circuit_z, params_z = get_feature_map("qsm", 3, data_map="z")
    circuit_zz, params_zz = get_feature_map("qsm", 3, data_map="zz")
    assert len(params_z) == len(params_zz) == 6  # same RealAmplitudes ansatz either way
    # zz's pairwise coupling terms use cx gates that z's data map doesn't have
    gate_names_z = [instr.operation.name for instr in circuit_z.data]
    gate_names_zz = [instr.operation.name for instr in circuit_zz.data]
    assert "cx" not in gate_names_z
    assert "cx" in gate_names_zz


def test_svc_kwargs_forwarded(small_dataset):
    X_train, X_test, y_train, y_test = small_dataset
    model = QuantumKernelClassifier(
        feature_map="zz", reducer="pca", n_components=3,
        svc_kwargs={"C": 5.0, "class_weight": "balanced"}, random_state=0,
    )
    model.fit(X_train, y_train)
    assert model.svc_.C == 5.0
    model.predict(X_test)


def test_kta_alignment_runs(small_dataset):
    X_train, X_test, y_train, y_test = small_dataset
    model = QuantumKernelClassifier(
        feature_map="qsm", reducer="pca", n_components=3,
        alignment="kta", maxiter=5, random_state=0,
    )
    model.fit(X_train, y_train)
    assert model.optimal_weights_ is not None
    model.predict(X_test)


def test_quantum_pca_explained_variance():
    rng = np.random.default_rng(3)
    n, d_true, d_features = 40, 3, 8
    latent = rng.normal(size=(n, d_true)) * np.array([6, 4, 2.2])
    mixing = rng.normal(size=(d_true, d_features))
    X = latent @ mixing + 0.15 * rng.normal(size=(n, d_features))

    qpca = QuantumPCA(n_components=3, epsilon=0.1, n_shots=3000, random_state=3)
    qpca.fit(X)
    assert qpca.explained_variance_.shape == (3,)
    # should be roughly decreasing and each a valid probability
    assert np.all(qpca.explained_variance_ >= 0)
    assert np.all(qpca.explained_variance_ <= 1)


def test_scale_to_angles():
    from qkerntoolkit import scale_to_angles

    rng = np.random.default_rng(0)
    X_train = rng.normal(loc=5, scale=10, size=(20, 4))
    X_test = rng.normal(loc=5, scale=10, size=(5, 4))

    X_train_scaled, X_test_scaled, scaler = scale_to_angles(X_train, X_test)
    assert X_train_scaled.min() >= -1e-9
    assert X_train_scaled.max() <= 2 * np.pi + 1e-9
