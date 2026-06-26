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
