"""Hugging Face Space demo for qkerntoolkit's QuantumKernelClassifier.

Lets visitors pick a feature map and a dimensionality reducer, train on a
small subsample of a toy dataset, and see train/test accuracy plus a 2D
projection of the reduced features. Kept deliberately small (subsampled
data, capped optimizer iterations) since quantum-kernel fitting is
O(n^2 * maxiter) circuit evaluations on a free-tier CPU Space.
"""

import time

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import Normalizer, StandardScaler

from qkerntoolkit import QuantumKernelClassifier

MAX_TRAIN = 60  # keep circuit-evaluation cost bounded on shared CPU


def _load_dataset(name, random_state):
    if name == "Breast Cancer (real data)":
        X, y = load_breast_cancer(return_X_y=True)
    else:
        X, y = make_classification(
            n_samples=160, n_features=12, n_informative=6, n_redundant=0,
            random_state=random_state,
        )
    return X, y


def run_demo(dataset_name, feature_map, reducer, n_components, maxiter, epsilon, n_shots, kernel_backend, seed):
    seed = int(seed)
    X, y = _load_dataset(dataset_name, seed)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=seed
    )
    if len(X_train) > MAX_TRAIN:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_train), size=MAX_TRAIN, replace=False)
        X_train, y_train = X_train[idx], y_train[idx]

    X_train = Normalizer().fit_transform(StandardScaler().fit_transform(X_train))
    X_test = Normalizer().fit_transform(StandardScaler().fit_transform(X_test))

    reducer_kwargs = {}
    if reducer == "qpca":
        reducer_kwargs = {"epsilon": float(epsilon), "n_shots": int(n_shots)}
    reducer_arg = None if reducer == "none" else reducer

    model = QuantumKernelClassifier(
        feature_map=feature_map,
        reducer=reducer_arg,
        n_components=int(n_components),
        reducer_kwargs=reducer_kwargs,
        maxiter=int(maxiter),
        kernel_backend=kernel_backend,
        random_state=seed,
    )

    t0 = time.time()
    try:
        model.fit(X_train, y_train)
    except Exception as exc:  # surface QPCA resolution errors etc. directly
        return f"Training failed: {exc}", None
    fit_time = time.time() - t0

    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)

    summary = (
        f"**Train accuracy:** {train_acc:.3f}\n\n"
        f"**Test accuracy:** {test_acc:.3f}\n\n"
        f"**Fit time:** {fit_time:.1f}s "
        f"(n_train={len(X_train)}, n_qubits={model.num_qubits_})\n\n"
        f"**Trainable feature-map parameters:** "
        f"{len(model.trainable_parameters_) if model.trainable_parameters_ else 0}"
    )

    fig, ax = plt.subplots(figsize=(5, 4))
    X_train_reduced = model._X_train_reduced_
    if X_train_reduced.shape[1] >= 2:
        scatter = ax.scatter(
            X_train_reduced[:, 0], X_train_reduced[:, 1],
            c=y_train, cmap="coolwarm", edgecolor="k", s=40,
        )
        ax.set_xlabel("component 1")
        ax.set_ylabel("component 2")
        ax.set_title(f"Reduced features ({reducer or 'none'})")
        plt.colorbar(scatter, ax=ax, label="class")
    else:
        ax.text(0.5, 0.5, "Need >=2 components to plot", ha="center")
    plt.tight_layout()

    return summary, fig


with gr.Blocks(title="qkerntoolkit demo") as demo:
    gr.Markdown(
        "# qkerntoolkit: switchable quantum feature maps + PCA/QPCA\n"
        "Pick a feature map and a reducer, hit **Train**, and compare. "
        "Training is capped to a small subsample so it finishes in well "
        "under a minute on shared CPU -- see the "
        "[GitHub repo](https://github.com/YOUR_GITHUB_USERNAME/qkerntoolkit) "
        "for the full package and a more thorough example."
    )

    with gr.Row():
        with gr.Column():
            dataset_name = gr.Dropdown(
                ["Breast Cancer (real data)", "Synthetic classification"],
                value="Breast Cancer (real data)", label="Dataset",
            )
            feature_map = gr.Dropdown(
                ["qsm", "zz", "z", "pauli", "rx", "ry", "rz", "rx_cx", "ry_cy", "rz_cz",
                 "rz_ry_cz", "zz_prescaled"],
                value="qsm", label="Feature map",
                info="'qsm', 'rz_ry_cz', and 'zz_prescaled' are trainable; the rest are fixed encodings.",
            )
            reducer = gr.Dropdown(
                ["pca", "qpca", "none"], value="pca", label="Dimensionality reducer",
            )
            n_components = gr.Slider(2, 6, value=3, step=1, label="n_components")
            kernel_backend = gr.Radio(
                ["sampler", "statevector"], value="sampler", label="Kernel backend",
                info="'sampler' carries real finite-shot noise; 'statevector' is exact/deterministic.",
            )
        with gr.Column():
            maxiter = gr.Slider(1, 40, value=15, step=1, label="Optimizer iterations (qsm only)")
            epsilon = gr.Slider(0.05, 0.3, value=0.1, step=0.01, label="QPE epsilon (qpca only)")
            n_shots = gr.Slider(200, 4000, value=1500, step=100, label="QPE shots (qpca only)")
            seed = gr.Number(value=0, label="Random seed", precision=0)

    run_button = gr.Button("Train", variant="primary")
    output_text = gr.Markdown()
    output_plot = gr.Plot()

    run_button.click(
        run_demo,
        inputs=[dataset_name, feature_map, reducer, n_components, maxiter, epsilon, n_shots, kernel_backend, seed],
        outputs=[output_text, output_plot],
    )

if __name__ == "__main__":
    demo.launch()
