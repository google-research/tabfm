# TabFM: Tabular Foundation Models

TabFM (Tabular Foundation Model) is a scikit-learn compatible tabular foundation model. It allows you to perform zero-shot classification and regression on tabular datasets with mixed column types out-of-the-box.

At inference time, TabFM does not require training parameters on your dataset; instead, it leverages in-context learning by reading your training data as "context" to make instant predictions on new test samples.

*This is not an officially supported Google product.*

---

## Installation

To install TabFM, clone the repository and install it locally with the backend of your choice:

**JAX (CPU):**
```bash
git clone https://github.com/google-research/tabfm.git
cd tabfm
pip install -e ".[jax]"
```

**JAX (GPU):**
```bash
git clone https://github.com/google-research/tabfm.git
cd tabfm
pip install -e ".[jax,cuda]"
```

**PyTorch (CPU/GPU):**
```bash
git clone https://github.com/google-research/tabfm.git
cd tabfm
pip install -e ".[pytorch]"
```
*Note: For PyTorch with GPU support, ensure you have the appropriate PyTorch version installed for your CUDA version before installing TabFM.*

**MLX (Apple silicon):**
```bash
git clone https://github.com/google-research/tabfm.git
cd tabfm
pip install -e .[mlx]
```
*Note: MLX runs on the GPU of Apple silicon Macs (M-series) and is not available on other platforms. No PyTorch or JAX installation is required to use this backend.*

### Requirements
For a complete list of pinned dependencies and versions, please see [requirements.txt](requirements.txt). The core requirements depend on the backend you choose:
*   Python >= 3.11
*   Hugging Face Hub (for downloading pre-trained weights)
*   **JAX Backend:**
    *   JAX (specifically `jax==0.10.1`)
    *   Flax (specifically `flax==0.12.7`, using the modern `flax.nnx` API)
*   **PyTorch Backend:**
    *   PyTorch (specifically `torch==2.12.1+cpu` or a GPU version)
*   **MLX Backend (Apple silicon only):**
    *   MLX (`mlx`) and `safetensors` (used to convert the released checkpoint)

---

## License notice for pretrained weights

> **Important:** The TabFM source code in this repository is licensed under
> Apache-2.0. However, the default Quick Start calls `tabfm_v1_0_0.load()`,
> which automatically downloads pretrained weights from Hugging Face. Those
> pretrained weights are distributed under the separate
> `tabfm-non-commercial-v1.0` license and are restricted to non-commercial,
> non-production use. Commercial or production use of the default pretrained
> weights is **not permitted**.

---

## Quick Start (TabFM v1.0.0)

We provide pre-trained weights for the **TabFM v1.0.0** release. The library handles downloading and loading these weights automatically from Hugging Face. These default weights are governed by the separate `tabfm-non-commercial-v1.0` license described above.
### 1. Classification Example

```python
import numpy as np
import pandas as pd
from tabfm import TabFMClassifier

# Choose your backend:

# OPTION A: JAX Backend
from tabfm import tabfm_v1_0_0_jax as tabfm_v1_0_0
model = tabfm_v1_0_0.load()

# OPTION B: PyTorch Backend
# from tabfm import tabfm_v1_0_0_pytorch as tabfm_v1_0_0
# model = tabfm_v1_0_0.load()

# OPTION C: MLX Backend (Apple silicon)
# from tabfm import tabfm_v1_0_0_mlx as tabfm_v1_0_0
# model = tabfm_v1_0_0.load()

# Initialize scikit-learn compatible classifier (works with any backend model)
clf = TabFMClassifier(model=model)

# Optional: enable context KV caching for prediction (PyTorch backend only).
# clf = TabFMClassifier(
#     model=model,
#     cache_context=True,
#     maybe_quantize_kv_cache=True,  # Default: int8 KV cache; False preserves cache precision
#     keep_cache_on_device=True,    # Default: model device; False stores cache on CPU
# )

# Prepare your dataset (supports mixed numerical and categorical features)
X_train = pd.DataFrame({
    "age": [25.0, 45.0, 35.0, 50.0],
    "job": ["engineer", "manager", "engineer", "manager"],
    "income": [80000, 120000, 90000, 130000]
})
y_train = np.array(["low_risk", "high_risk", "low_risk", "high_risk"])

X_test = pd.DataFrame({
    "age": [30.0, 48.0],
    "job": ["engineer", "manager"],
    "income": [85000, 125000]
})

# Fit classifier (prepares ordinal encoders and numerical scalers)
clf.fit(X_train, y_train)

# Predict classes and probabilities
predictions = clf.predict(X_test)
probabilities = clf.predict_proba(X_test)

print("Predictions:", predictions)
print("Class Probabilities:\n", probabilities)
```

For reproducible checkpoint loading, pass the Hugging Face commit SHA as
`tabfm_v1_0_0.load(revision="your-commit-sha")` on either backend. The
process-wide model cache distinguishes revisions; omitting `revision` retains
the default Hugging Face revision.

### 2. Regression Example

```python
import numpy as np
import pandas as pd
from tabfm import TabFMRegressor

# Choose your backend:

# OPTION A: JAX Backend
from tabfm import tabfm_v1_0_0_jax as tabfm_v1_0_0
model = tabfm_v1_0_0.load(model_type="regression")

# OPTION B: PyTorch Backend
# from tabfm import tabfm_v1_0_0_pytorch as tabfm_v1_0_0
# model = tabfm_v1_0_0.load(model_type="regression")

# Initialize scikit-learn compatible regressor (works with any backend model)
reg = TabFMRegressor(model=model)

# Optional: enable context KV caching for prediction (PyTorch backend only).
# reg = TabFMRegressor(
#     model=model,
#     cache_context=True,
#     maybe_quantize_kv_cache=True,  # Default: int8 KV cache; False preserves cache precision
#     keep_cache_on_device=True,    # Default: model device; False stores cache on CPU
# )

# Prepare your dataset
X_train = pd.DataFrame({
    "sqft": [1200, 2500, 1500, 3000],
    "neighborhood": ["A", "B", "A", "C"]
})
y_train = np.array([250000, 550000, 310000, 620000])

X_test = pd.DataFrame({
    "sqft": [1800, 2800],
    "neighborhood": ["A", "B"]
})

# Fit and Predict
reg.fit(X_train, y_train)
predictions = reg.predict(X_test)

print("Predicted Prices:", predictions)
```

> **Note:** Context caching is disabled by default. When enabled, predictions reuse the in-context learning cache built during `fit()` to avoid repeated computation. The JAX backend does not yet support `cache_context=True`; enabling it raises `NotImplementedError` during `fit()`.

### 3. Synthetic Data Generation

TabFM can also act as a generative model: `TabFMDataGenerator` samples
entirely new rows that mimic a reference dataset. It factorizes the joint
distribution over columns with the chain rule and samples each column from a
TabFM classifier's predictive distribution. Numerical columns are sampled at
fine resolution via hierarchical quantile refinement (`n_bins ** n_levels`
equal-mass bins — 100 by default, 1000 with `n_levels=3`), with the value
drawn uniformly within the sampled bin. Values that repeat in the reference
data (for example the zeros of a zero-inflated column) are reproduced exactly,
and missing values are sampled at their conditional rate.

```python
import pandas as pd
from tabfm import TabFMDataGenerator

# Choose your backend:

# OPTION A: JAX Backend
from tabfm import tabfm_v1_0_0_jax as tabfm_v1_0_0

# OPTION B: PyTorch Backend
# from tabfm import tabfm_v1_0_0_pytorch as tabfm_v1_0_0

# Generation only needs the classification model.
model = tabfm_v1_0_0.load()

X = pd.DataFrame({
    "age": [25.0, 45.0, 35.0, 50.0, 28.0, 41.0],
    "job": ["engineer", "manager", "engineer", "manager", "analyst", "analyst"],
    "income": [80000, 120000, 90000, 130000, 70000, 100000],
})

gen = TabFMDataGenerator(model=model, random_state=42)
gen.fit(X, categorical_features=["job"])
synthetic = gen.sample(n_samples=100, t=1.0)  # t < 1 => closer to the modes
print(synthetic.head())
```

Categorical columns support up to the model's `max_classes` distinct values
directly (rarer values are merged and re-sampled empirically). Generated rows
mimic the reference distribution but carry no formal privacy guarantee.

---

## Examples Directory

You can find runnable scripts for classification, regression and synthetic
data generation under the [examples/](examples/) folder:
*   [classification_example.py](examples/classification_example.py)
*   [regression_example.py](examples/regression_example.py)
*   [synthetic_data_example.py](examples/synthetic_data_example.py)

To run them, simply execute:
```bash
python examples/classification_example.py
```
*(You can edit these files to switch between JAX and PyTorch backends as shown in the comments inside them).*

---

## Evaluation Results

Our model evaluation results can be found in [results/](results/).

---

## FAQ

### Is there a maximum table size for TabFM inputs?

There is no fixed cap on the number of rows; the practical limit is the memory
of your accelerator, since the training rows are passed to the model as
context. The scikit-learn estimators expose the main size controls:

*   `max_num_features` (default `500`): each ensemble member uses a random
    subset of at most this many features.
*   `max_num_rows` (default `None`): by default every training row is used as
    context. Set it to an integer to subsample at most this many context rows
    per ensemble member, which bounds memory and runtime on large tables.
*   `n_estimators` (default `32`): number of ensemble members, each with its
    own sampled features and rows.
*   `batch_size` (default `1`): number of ensemble members run through the
    model at once; lower values use less memory.

### Is there a TabFM technical report or paper?

Yes. The architecture, training pipeline, datasets, and evaluation methodology
are described in
[TabFM: A Zero-Shot Foundation Model for Tabular Data](https://arxiv.org/abs/2609.37959).
See [Citation](#citation) below for a BibTeX entry.

---
## Running Tests

You can run the unit tests directly using Python's `unittest` module:

```bash
# Run all tests (requires both JAX and PyTorch installed)
PYTHONPATH=. python3 -m unittest discover -s tabfm/src/ -p "*_test.py"

# Or run specific test files:
PYTHONPATH=. python3 -m unittest tabfm/src/pytorch/model_test.py
PYTHONPATH=. python3 -m unittest tabfm/src/classifier_and_regressor_pytorch_test.py
```

Alternatively, if you have Bazel installed, you can run tests with:

```bash
bazel test //...
```

---

## Citation

If you use TabFM in your research, please cite:

```bibtex
@misc{kong2026tabfmzeroshotfoundationmodel,
      title={TabFM: A Zero-Shot Foundation Model for Tabular Data},
      author={Weihao Kong and Erez Louidor Ilan and Shuxin Nie and Taman Narayan and Rajat Sen and Yichen Zhou and Deqing Fu and Samet Oymak and Abhimanyu Das},
      year={2026},
      eprint={2609.37959},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2609.37959},
}
```
