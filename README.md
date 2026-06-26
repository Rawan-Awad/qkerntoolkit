# qkerntoolkit

A scikit-learn-style quantum-kernel classifier where the **feature map** and
the **dimensionality reducer** are both swappable at construction time:

```python
from qkerntoolkit import QuantumKernelClassifier

model = QuantumKernelClassifier(feature_map="qsm", reducer="qpca", n_components=5)
model.fit(X_train, y_train)
model.score(X_test, y_test)
```

Built from a quantum-PCA + trainable-quantum-kernel notebook pipeline,
refactored into a reusable package.

## Install

No PyPI package yet -- install straight from this repo:

```bash
pip install git+https://github.com/YOUR_GITHUB_USERNAME/qkerntoolkit.git
```

or for local development:

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/qkerntoolkit.git
cd qkerntoolkit
pip install -e ".[dev]"
pytest tests/
```

Requires Python >= 3.10. Dependencies: `numpy`, `scipy`, `scikit-learn`,
`qiskit`, `qiskit-aer`, `qiskit-machine-learning`.

## What you can swap

**`feature_map`** -- how classical data is encoded into a quantum kernel:

| name | description | trainable? |
|---|---|---|
| `"qsm"` | ZZFeatureMap + RealAmplitudes ansatz, weights tuned via kernel-target alignment (COBYLA) | yes |
| `"zz"` | fixed ZZFeatureMap | no |
| `"z"` | fixed ZFeatureMap | no |
| `"pauli"` | fixed Pauli feature map (configurable Pauli strings) | no |

You can also pass your own `QuantumCircuit`, or a `(QuantumCircuit, trainable_parameters)` tuple.

**`reducer`** -- dimensionality reduction applied before the feature map:

| name | description |
|---|---|
| `"qpca"` | `QuantumPCA`: swap-test-style density-matrix exponentiation + quantum phase estimation (QPE), simulated exactly |
| `"pca"` | scikit-learn's classical `PCA` |
| `None` | skip reduction (your data must already be feature-map-sized) |

You can also pass any object implementing `fit`/`transform`.

## Quick start

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, Normalizer
from qkerntoolkit import QuantumKernelClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

X_train = Normalizer().fit_transform(StandardScaler().fit_transform(X_train))
X_test = Normalizer().fit_transform(StandardScaler().fit_transform(X_test))

model = QuantumKernelClassifier(feature_map="qsm", reducer="pca", n_components=3, maxiter=15)
model.fit(X_train, y_train)
print(model.score(X_test, y_test))
```

See `examples/breast_cancer_demo.py` for the full original pipeline (with `kagglehub`).

## Performance, honestly

This is a **classical simulator** of a quantum pipeline -- there's no quantum
hardware involved, and no quantum speedup to expect. Two things to know
before you scale this up:

- **Quantum-kernel fitting is O(n² × maxiter) circuit evaluations.** A single
  60x60 kernel matrix with a 5-qubit trainable map takes roughly 15 seconds
  on a laptop. Training set size and `maxiter` are the two knobs that matter
  most for runtime; the example script subsamples to ~80 rows for this reason.
- **`QuantumPCA` is a full statevector/density-matrix simulation**, so cost
  grows exponentially with qubit count (`n_components` + counting qubits from
  `epsilon`). It's meant for prototyping small feature spaces (think: tens of
  features, a handful of components), not production-scale data. It also
  needs enough phase resolution (`epsilon`, `n_shots`) to tell close
  eigenvalues apart -- if two principal directions have eigenvalues much
  closer together than `epsilon`, expect a `RuntimeError` asking you to
  refine those settings, or to drop `n_components`.

## Notes on the original notebook

This package started from a notebook implementing Lloyd-Mohseni-Rebentrost
QPCA (swap test + QPE) and a trainable quantum kernel ("QSM" in this repo).
While refactoring it into `QuantumPCA`, testing against classical PCA on
synthetic data with a known ground truth surfaced three real bugs that are
fixed here:

1. **Phase-losing tomography.** The original per-column swap-test
   reconstruction of `U = e^(i·ρ·t)` only recovers each eigenvector up to an
   independent global phase (a basic limit of state tomography), which
   silently destroyed `U`'s off-diagonal structure. Fixed by computing the
   operator the swap test targets directly (`scipy.linalg.expm`) -- valid
   since this is an exact classical simulation with `ρ` already in hand.
2. **Phase wraparound in the QPE evolution time.** `t = 2π/ε` was used,
   but since a normalized density matrix's eigenvalues lie in `[0, 1)`, the
   standard QPE convention is a *fixed* `t = 2π`; the original formula made
   `t` roughly `1/ε` times too large, aliasing every eigenvalue's phase many
   times over.
3. **Swapped qubit registers.** `DensityMatrix.tensor(a, b)` places `a` on
   the high-index qubits and `b` on the low-index qubits -- the opposite of
   what the circuit construction assumed for the counting vs. feature
   registers, so gates were being applied to the wrong register entirely.

All three combined to make the original QPCA step return computational
basis vectors instead of real principal components. Each is covered by a
regression test in `tests/test_basic.py`.

## License

MIT, see `LICENSE`.
