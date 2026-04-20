# Temporal and Causal Analysis of Freddie Mac Mortgage Default Dynamics

This repository is a technical public release of a research-grade notebook for horizon-specific mortgage default modeling.

The project addresses three practical modeling constraints at once:

1. severe class imbalance,
2. time-varying risk behavior across forecast horizons,
3. relational effects across geography, lender identity, and borrower context.

The notebook is intentionally comprehensive and captures full experimental depth rather than a minimal production script.

## Repository Artifact

- `Temporal_and_Causal_Analysis_of Freddie_Mac_Dataset.ipynb`

## Quick Links

- Dataset (Freddie Mac Single-Family Loan-Level): https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset
- Paper (DOI): https://doi.org/10.52756/ijeim.2025.v01.i04.002

## Research Objective

Build a temporally aware default prediction pipeline that combines:

- representation learning for high-cardinality features,
- horizon-conditioned synthetic data generation,
- graph-based relational modeling,
- tabular and sequence-model baselines,
- feature-level interpretability across time windows.

## End-to-End Technical Pipeline

### 1) Temporal Framing and Data Preparation

- Multi-window framing with explicit `Time_Window` segmentation.
- Null diagnostics, targeted imputation, normalization, and schema consolidation.
- Temporal feature derivation from loan identifiers, including origination year/quarter and time-since-origination features.

### 2) High-Cardinality Feature Engineering

- Condensation of wide one-hot blocks into model-usable categorical or compact representations.
- Stable numeric transformation of loan, leverage, and affordability ratios.
- Parallel feature-space preparation for tree, graph, and sequence pipelines.

## Architecture-Level Highlights

### A) MSA Autoencoder (Dimensionality Reduction)

MSA features are compressed into dense latent vectors for downstream modeling.

- Preprocessing: `StandardScaler` and `train_test_split(test_size=0.2, random_state=42)`.
- Architecture:
  - `Input(shape=(input_dim,))`
  - `Dense(20, activation='relu')` (latent bottleneck)
  - `Dense(input_dim, activation='sigmoid')` (decoder)
- Training:
  - optimizer: `adam`
  - loss: `mse`
  - epochs: `50`
  - batch size: `256`
- Output embeddings: `MSA_Embedding_1 ... MSA_Embedding_20`.

### B) Horizon-Conditioned CGAN (Minority-Class Synthesis)

The CGAN is conditioned on discrete horizon labels to synthesize window-aware minority samples.

Generator (`noise_dim = 100`):

- label embedding via `Embedding(num_classes, noise_dim)`
- concatenation with Gaussian noise
- `Dense(128)` + `LeakyReLU(0.2)`
- `Dense(256)` + `LeakyReLU(0.2)`
- `Dense(feature_dim, activation='tanh')`

Discriminator (conditional):

- feature input + label embedding (`Embedding(num_classes, feature_dim)`)
- `Dense(256)` + `LeakyReLU(0.2)`
- `Dense(128)` + `LeakyReLU(0.2)`
- `Dense(1, activation='sigmoid')`

Training strategy:

- normalized `target_ratios` for horizon-proportional batch allocation,
- adversarial updates with `train_on_batch`,
- configured training call: `epochs=200`, `batch_size=64`, `noise_dim=100`.

The synthesis flow includes scaling-space generation and inverse transformation back to original feature space.

### C) Graph Convolutional Network (GCN)

The GCN branch models inter-loan dependencies through similarity-based graph structure.

Graph features:

- standardized numerical block,
- 20-dimensional MSA embedding block,
- selected indicator/categorical groups.

Adjacency construction:

- cosine similarity over embedding space,
- threshold-based edge creation (`threshold=0.8`),
- explicit self-loop addition,
- normalized sparse propagation matrix (`D^-1/2 A D^-1/2`).

Core GCN architecture:

- `GCNConv(input_dim, 64)`
- `GCNConv(64, 2)`
- `ReLU` + dropout in forward path
- `log_softmax` output for binary node classification.

Training configuration:

- explicit train/validation/test masks,
- optimizer: `Adam(lr=0.01, weight_decay=5e-4)`,
- `200` training epochs with periodic validation checks.

### D) CatBoost and XGBoost Branches

The notebook contains both global and per-horizon tree-model experiments.

- Categorical handling is explicitly engineered through one-hot condensation and categorical casting.
- CatBoost branches include weighted and horizon-specific setups.
- Representative CatBoost configuration present in notebook experiments:
  - `iterations=1000`
  - `learning_rate=0.05`
  - `depth=6`
  - `random_seed=42`
  - class-weighted variants for imbalance-focused runs.
- XGBoost is evaluated in per-window loops for comparative behavior.

### E) LSTM Sequence Modeling Branches

Multiple LSTM tracks are implemented, including full-feature and feature-selected temporal pipelines.

Sequence preparation pattern:

- sort by temporal key,
- `MinMaxScaler` over non-target features,
- sequence length: `12`,
- chronological split (`shuffle=False`) in temporal branches.

Representative architecture:

- `LSTM(128, activation='relu', return_sequences=True)`
- `Dropout(0.3)`
- `LSTM(64, activation='relu')`
- `Dropout(0.3)`
- `Dense(32, activation='relu')`
- `Dense(1, activation='sigmoid')`.

Additional LSTM variants are included for alternative feature subsets, class handling, and explanation workflows.

## Evaluation and Interpretability Coverage

The notebook includes an extensive analysis layer beyond model fitting:

- horizon-wise feature-importance evolution,
- class-wise confusion and classification diagnostics,
- SHAP-based analyses (including kernel/deep exploratory branches),
- LIME local explanations for sequence branches,
- synthetic-data diagnostics including distribution checks, PCA/t-SNE projections, and clustering analyses.

## Engineering Depth

This release reflects iterative research development and broad experimental coverage.

It includes:

- multiple architecture families,
- repeated per-horizon experiments,
- ablation-style branch exploration,
- integrated interpretability and visualization workflows.

Overall, the notebook serves as a complete experimental record demonstrating technical depth in applied credit-risk ML.

## Stack Overview

- Python, NumPy, Pandas, SciPy
- Scikit-learn
- TensorFlow / Keras
- CatBoost, XGBoost, LightGBM
- PyTorch + Torch Geometric
- Matplotlib, Seaborn
- SHAP, LIME

## Intended Audience

- Researchers and practitioners in temporal credit-risk modeling,
- teams evaluating combined generative + graph + tabular + sequence approaches,
- reviewers assessing full-cycle applied ML research execution.
