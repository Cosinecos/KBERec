# KBERec

KBERec is a PyTorch implementation of the method described in the paper *KBERec: Wavelet-Based Burstiness Diagnosis with Adaptive Routing for Sequential Recommendation*.

The repository is built around burstiness-aware conditional computation for sequential recommendation. The key idea is to first diagnose bursty short-term behavioral dynamics through position-preserving wavelet decomposition, and then use the resulting burstiness signal to adaptively allocate modeling capacity, enabling a better balance between stable preference modeling and rapid response to short-term intent shifts.

The implementation includes the following components:

- position-preserving wavelet decomposition over interaction sequences
- WSKB-based burstiness diagnosis on detail-band magnitudes
- burstiness-controlled routing temperature and active expert budget
- band-wise low-rank experts
- burst-triggered local refinement at the position level
- wavelet reconstruction followed by residual update
- full-softmax next-item prediction with routing consistency regularization

## Overview

The overall KBERec pipeline is as follows:

1. Map the user interaction sequence into the sum of item embeddings and positional embeddings, followed by LayerNorm and Dropout
2. Perform multi-level position-preserving wavelet decomposition to obtain one approximation band and multiple detail bands
3. Compute activity, mean, variance, and excess kurtosis for each detail band
4. Aggregate them into a global burstiness score `rho`
5. Construct a position-aligned burst map `beta[t]`
6. Use `rho` to dynamically control the routing temperature `tau(rho)` and the active expert budget `m(rho)`
7. Apply low-rank expert transformation on each detail band, while using `beta[t]` to determine where local refinement should be activated
8. Reconstruct the updated sub-bands back into the sequence representation and use it for next-item prediction

## Paper–Code Correspondence

### 1. WSKB

The paper defines:

- `x_i[t] = ||D_i[t]||_2^2`
- `kappa_i = E[(x_i - mu_i)^4] / (sigma_i^2 + eps)^2 - 3`
- `rho = SoftPlus(sum_i w_i * kappa_i)`
- `beta[t] = sigmoid(lambda * sum_i alpha_i * (x_i[t] - mu_i) / sqrt(sigma_i^2 + eps))`

Code:

- `src/kberec/modules/wskb.py`

### 2. Conditional Expert Routing

The routing logic in the paper is implemented as:

- `b_i = Pool(D_i)`
- `s = Pool(E_{N-l+1:N})`
- `z_i = u_r^T tanh(W_b b_i + W_s s + c_r)`
- `g_soft = softmax(z / tau(rho))`
- `m(rho) = clip(floor(m_min + (m_max - m_min) * sigmoid(a rho + b)), m_min, m_max)`
- Top-K sparsification is applied during inference

Code:

- `src/kberec/modules/routing.py`

### 3. Band Experts and Local Execution

The execution module follows the paper formulation:

- `phi_i(D) = D + D U_i V_i`
- `L_i(X) = X + PWConv(GELU(DWConv(X)))`
- `D_i_out[t] = beta[t] * L_i(D_i_tilde)[t] + (1 - beta[t]) * D_i_tilde[t]`

Code:

- `src/kberec/modules/experts.py`
- `src/kberec/model.py`

### 4. Wavelet Decomposition and Reconstruction

This implementation adopts a position-preserving wavelet analysis design:

- fixed wavelet filters are used for undecimated multi-level analysis
- each detail band and approximation band keeps the original sequence length
- since the transform is length-preserving, the alignment operator `A(D_i)` can be treated as identity in practice
- the refined detail bands are merged back through synthesis-style reconstruction

Code:

- `src/kberec/modules/wavelet.py`

## Repository Structure

```text
KBERec/
├── configs/
│   ├── default.yaml
│   └── sports.yaml
├── scripts/
│   ├── evaluate.py
│   ├── make_toy_data.py
│   ├── preprocess.py
│   └── train.py
├── src/
│   └── kberec/
│       ├── __init__.py
│       ├── data.py
│       ├── losses.py
│       ├── metrics.py
│       ├── model.py
│       ├── trainer.py
│       ├── utils.py
│       └── modules/
│           ├── __init__.py
│           ├── experts.py
│           ├── routing.py
│           ├── wavelet.py
│           └── wskb.py
├── tests/
│   └── smoke_test.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation

Python 3.10 or above is recommended.

### Option 1: Install as a package

```bash
cd KBERec
pip install -e .
```

### Option 2: Install dependencies directly

```bash
pip install -r requirements.txt
export PYTHONPATH=./src
```

For Windows PowerShell:

```powershell
$env:PYTHONPATH="./src"
```

## Input Data Format

The preprocessing script expects a CSV file with at least the following three columns:

- `user_id`
- `item_id`
- `timestamp`

Example:

```csv
user_id,item_id,timestamp
u1,i15,1700000001
u1,i28,1700000005
u1,i41,1700000010
u2,i7,1700000002
```

## Data Preprocessing

The default preprocessing protocol follows chronological leave-one-out:

- the last item is used as the test target
- the second-to-last item is used as the validation target
- training samples are constructed by expanding prefixes before the last two items
- all sequences are truncated to `max_len=50`

Run:

```bash
python scripts/preprocess.py \
  --input_csv data/raw/interactions.csv \
  --output_path data/processed/sample.pt \
  --user_col user_id \
  --item_col item_id \
  --time_col timestamp \
  --min_user_interactions 5 \
  --min_item_interactions 5 \
  --max_len 50
```

The output is a `.pt` file containing:

- `train`
- `val`
- `test`
- `meta`

The `meta` section stores `num_users`, `num_items`, `max_len`, and ID mappings.

## Training

The default configuration is:

- embedding dimension: `64`
- wavelet levels: `3`
- recent window: `5`
- low-rank factor: `8`
- `m_min=1`
- `m_max=3`
- batch size: `256`
- optimizer: `AdamW`
- early stopping metric: `NDCG@10`

To start training:

```bash
python scripts/train.py --config configs/default.yaml
```

Training outputs are saved to `train.output_dir`:

- `best_model.pt`
- `history.json`
- `summary.json`

## Evaluation

```bash
python scripts/evaluate.py \
  --config configs/default.yaml \
  --checkpoint outputs/default/best_model.pt \
  --split test
```

The evaluation script returns the following metrics:

- `HR@5`
- `HR@10`
- `HR@20`
- `NDCG@5`
- `NDCG@10`
- `NDCG@20`

## Quick Smoke Test

### 1. Generate toy data

```bash
python scripts/make_toy_data.py --output_csv data/raw/toy.csv
```

### 2. Preprocess

```bash
python scripts/preprocess.py \
  --input_csv data/raw/toy.csv \
  --output_path data/processed/sample.pt \
  --user_col user_id \
  --item_col item_id \
  --time_col timestamp \
  --min_user_interactions 5 \
  --min_item_interactions 1 \
  --max_len 10
```

### 3. Train

```bash
python scripts/train.py --config configs/default.yaml
```

### 4. Run the smoke test

```bash
python tests/smoke_test.py
```

## Configuration

`configs/default.yaml`:

```yaml
data:
  processed_path: data/processed/sample.pt

model:
  dim: 64
  levels: 3
  recent_window: 5
  rank: 8
  wavelet: db4
  dropout: 0.2
  route_dropout: 0.1
  tau_min: 0.2
  tau_max: 1.0
  m_min: 1
  m_max: 3
  topk_in_train: false

loss:
  lambda_cons: 0.05

train:
  seed: 42
  batch_size: 256
  epochs: 200
  patience: 20
  lr: 0.0003
  weight_decay: 0.00001
  output_dir: outputs/default
```

### Field Descriptions

- `levels`: wavelet decomposition depth, corresponding to `gamma` in the paper
- `recent_window`: the recent context pooling window for routing, corresponding to `l`
- `rank`: the low-rank factor used in the band experts, corresponding to `r`
- `wavelet`: wavelet family name; any name recognized by `pywt.Wavelet` can be used
- `tau_min`, `tau_max`: lower and upper bounds of `tau(rho)`
- `m_min`, `m_max`: lower and upper bounds of the active expert budget
- `route_dropout`: the stochastic perturbation strength used for routing consistency regularization
- `lambda_cons`: the weight of the consistency term in `L = L_rec + lambda_cons * L_cons`

## Key Implementation Details

### 1. Soft routing during training and Top-K routing during inference

The paper specifies:

- use `g_soft` during training
- apply Top-K sparsification only during inference

This logic is already implemented in `BurstinessRouter`, with `topk_in_train=false` by default.

### 2. Consistency Regularization

The paper uses:

- two independently dropped routing distributions
- symmetric KL divergence for consistency regularization

This implementation follows that design by:

- performing routing twice on the same batch during training
- computing symmetric KL between the two routing distributions
- using the average of the two routing distributions as the execution path during training

### 3. Full-Ranking Evaluation

The evaluator:

- scores all candidate items
- masks user history items
- restores the target item score
- computes the target rank directly
- derives HR@K and NDCG@K from the rank

## Implemented Features

- differentiable stationary wavelet decomposition and reconstruction
- WSKB burstiness diagnosis
- burstiness-conditioned routing temperature and routing budget
- band-wise low-rank experts
- time-wise burst-triggered local block
- full-softmax training objective
- routing consistency regularization
- chronological leave-one-out preprocessing
- full-ranking evaluation
- training / validation / test scripts

## About Reproducing the Exact Paper Numbers

This repository implements the method itself, but the exact numbers reported in the paper still depend on the following conditions:

1. the same TV-Rec preprocessing protocol
2. the same data filtering, split construction, hyperparameter search, and random seed settings used in the paper

Therefore, this project is suitable for:

- running the method end to end
- conducting ablation studies
- transferring the method to other datasets
- extending the framework for further research

However, if you want to exactly match the reported numbers in the paper tables, you still need the fully identical experimental protocol.

## Recommended Next Step

If you want to start reproducing experiments directly, the recommended order is:

1. convert your interaction log into a CSV with `user_id, item_id, timestamp`
2. run `scripts/preprocess.py`
3. use `configs/default.yaml` to verify that the training pipeline runs correctly
4. then search over the wavelet family, `m_max`, learning rate, and weight decay
5. finally add multi-seed mean±std reporting and efficiency profiling

## License

This codebase is provided for research reproduction and further extension.
