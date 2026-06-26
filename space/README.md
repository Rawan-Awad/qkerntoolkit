---
title: qkerntoolkit Demo
emoji: 🧪
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: false
license: mit
---

# qkerntoolkit demo

Interactive demo for [qkerntoolkit](https://github.com/rawan-awad/qkerntoolkit):
swap quantum feature maps (`qsm`, `zz`, `z`, `pauli`) and dimensionality
reducers (`pca`, `qpca`, `none`) and compare train/test accuracy on a small
subsample of a toy dataset.

Training is capped (subsampled rows, optimizer iterations) so it runs
comfortably on a free-tier CPU Space. See the GitHub repo for the full
package, tests, and a more thorough example.
