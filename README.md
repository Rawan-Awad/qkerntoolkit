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
pip install git+https://github.com/rawan-awad/qkerntoolkit.git
```

or for local development:

```bash
git clone https://github.com/rawan-awad/qkerntoolkit.git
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
| `"qsm"` | data map (`data_map="zz"` default or `"z"`) composed with a RealAmplitudes ansatz, weights tuned via kernel-target alignment | yes |
| `"zz"` | fixed ZZFeatureMap | no |
| `"z"` | fixed ZFeatureMap | no |
| `"pauli"` | fixed Pauli feature map (configurable Pauli strings) | no |
| `"rx"` / `"ry"` / `"rz"` | H + single-qubit rotation per qubit, no entangler | no |
| `"rx_cx"` / `"ry_cy"` / `"rz_cz"` | H + rotation per qubit, then a linear nearest-neighbor entangling layer (`CX`/`CY`/`CZ` respectively) | no |
| `"rz_ry_cz"` | data and trainable weight share one layer: H, `RZ(data)`, `RY(weight)` per qubit, then a linear CZ chain | yes |
| `"zz_prescaled"` | trainable `RZ(theta)` layer *prepended before* a fixed ZZFeatureMap, rather than an ansatz composed after it | yes |

You can also pass your own `QuantumCircuit`, or a `(QuantumCircuit, trainable_parameters)` tuple.

**`alignment`** -- objective used to tune trainable feature-map parameters (ignored for fixed maps):

| name | description |
|---|---|
| `"svc_loss"` (default) | qiskit-machine-learning's `SVCLoss` |
| `"kta"` | kernel-target alignment: normalized Frobenius inner product between the kernel matrix and the label outer-product matrix, maximized |

**`svc_kwargs`** -- forwarded straight to `SVC(kernel="precomputed", **svc_kwargs)`, e.g. `svc_kwargs={"C": 5.0, "class_weight": "balanced"}`.

**`scale_to_angles(X_train, X_test)`** -- a MinMax-to-`[0, 2*pi]` scaler (thin `sklearn` wrapper), exported from the package root. Worth using ahead of the `rx`/`ry`/`rz` family specifically: those encode each feature directly as a rotation angle, so raw standardized/normalized data won't land anywhere meaningful on the circle.

**`kernel_backend`** -- how kernel fidelities are evaluated:

| name | description |
|---|---|
| `"sampler"` (default) | `ComputeUncompute` + a `Sampler` primitive. Carries genuine finite-shot noise even in simulation -- this is the original notebook's behavior, and what you want if you plan to swap in a real shot-based or hardware sampler later. |
| `"statevector"` | Exact statevector inner product, no sampling step. Useful as a noise-free baseline to compare against, or when you specifically want reproducible, deterministic kernel values. |

The two give measurably different kernel matrices in practice (the sampler backend's run-to-run variation is on the order of ~1% per entry by default) -- if you're seeing noisier or less stable results with `"sampler"`, that's expected, not a bug; switch to `"statevector"` if you want determinism.

**`reducer`** -- dimensionality reduction applied before the feature map:

| name | description |
|---|---|
| `"qpca"` | `QuantumPCA`: swap-test-style density-matrix exponentiation + quantum phase estimation (QPE), simulated exactly |
| `"pca"` | scikit-learn's classical `PCA` |
| `None` | skip reduction (your data must already be feature-map-sized) |

You can also pass any object implementing `fit`/`transform`.

`QuantumPCA` exposes `components_` (the recovered eigenvectors) and
`explained_variance_` (each selected component's QPE-sampled marginal
probability, which approximates its eigenvalue -- same role as sklearn
PCA's `explained_variance_`, for building loadings/variance tables).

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


All three combined to make the original QPCA step return computational
basis vectors instead of real principal components. Each is covered by a
regression test in `tests/test_basic.py`.

## License

MIT, see `LICENSE`.
