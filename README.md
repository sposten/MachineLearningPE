# MachineLearningPE — The "Pro Enough" Guide to Machine Learning Fundamentals

A friendly, practical, zero-gatekeeping guide to machine learning for students, young engineers and curious spreadsheet people: how a computer learns a rule from examples, how to tell a good rule from a lucky one, and how to put one to work honestly. It's the step before *The "Pro Enough" Guide to Building LLMs*.

## Files in This Repository

- **[`pro-enough-machine-learning-guide.md`](pro-enough-machine-learning-guide.md)** — Full Markdown source (with Mermaid diagrams, math, tables and exercises).
- **[`pro-enough-machine-learning-guide.html`](pro-enough-machine-learning-guide.html)** — Standalone, offline, print-ready HTML handout.
- **[`pro-enough-machine-learning-guide.pdf`](pro-enough-machine-learning-guide.pdf)** — Ready-to-share PDF version.
- **[`code/`](code/)** — Every Python listing (`listings/`), the output it printed (`outputs/`), the synthetic pump data generator (`pumps/`), and tests.
- **[`figures/`](figures/)** — SVG figures and `make_figures.py`, the script that regenerates them.

## What's Inside

1. **Part 1: Foundations** — What machine learning is (and a 90-second history), when a spreadsheet wins, setup and a first model, framing a problem and picking the metric first, data and splits, leakage, baselines.
2. **Part 2: The Classic Models** — Linear regression, gradient descent and logistic regression from scratch; overfitting and regularization; cross-validation; k-NN, naive Bayes and SVMs; trees, forests and gradient boosting.
3. **Part 3: The Everyday Toolbelt** — Features and pipelines, classification metrics by hand, ROC and precision-recall, thresholds from costs, calibration, regression metrics, tuning, clustering, PCA, t-SNE and UMAP, anomalies, recommenders and time series.
4. **Part 4: Which Pumps Need a Visit?** — A complete project on synthetic data with known truth: costs, a baseline, a realistic leak found and fixed, honest splits, calibration, one final test, a model card, and drift monitoring.
5. **Part 5: Neural Networks** — A network in plain NumPy with checked gradients, the same thing in PyTorch, convolutional networks, transfer learning and embeddings, attention, and a small reinforcement learning maze.
6. **Part 6: The Real World** — Explaining models, fairness, privacy and law, shipping and monitoring, reading papers, and the "great in the notebook, useless in real life" playbook.
7. **Appendices** — Cheat sheet, A–Z glossary, where to learn more, and answers to every exercise.

## Run the Code

```bash
uv venv --python 3.13 && uv pip install numpy scipy pandas scikit-learn==1.10.0 xgboost torch umap-learn matplotlib joblib pytest
.venv/bin/python code/run_listings.py        # run every listing and compare with the saved output
.venv/bin/python code/run_listings.py s30    # just Section 30
.venv/bin/python -m pytest code/tests
```

The saved outputs came from an Apple silicon Mac with Python 3.13, scikit-learn 1.10.0, NumPy 2.5.5, pandas 3.1.2, XGBoost 3.5.0 and PyTorch 2.16.0. Other versions or processors may differ in the last digits, especially for the neural networks.

## Build

```bash
~/Claude/pe-guides-kit/.venv/bin/python ~/Claude/pe-guides-kit/build_guide.py pro-enough-machine-learning-guide.md
```

Regenerate the figures with `.venv/bin/python figures/make_figures.py`.

## Read It Online

The latest edition of every guide in the series is at **[proenough.com/guides](https://proenough.com/guides/)**.

## Suggest a Change

Corrections and improvements are welcome. [Open an issue](../../issues/new/choose) to flag a mistake, or send a pull request that edits `pro-enough-machine-learning-guide.md` (the HTML and PDF are rebuilt after merging). See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the details.

## License

© 2026 Sam Posten, ProEnough LLC. Licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (see [`LICENSE`](LICENSE)). You're free to read, print, share, and adapt it, including for classes and workshops, as long as you credit "Sam Posten, ProEnough LLC (proenough.com)" and share adapted versions under the same license.

The handwritten digits used in some examples ship with scikit-learn and come from the UCI Machine Learning Repository (E. Alpaydin and C. Kaynak, CC BY 4.0).
