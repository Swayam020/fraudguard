# FraudGuard

[![CI](https://github.com/Swayam020/fraudguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Swayam020/fraudguard/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)

Fraud detection on mobile-money transactions with a graph attention network, served through a FastAPI service and a
Streamlit dashboard. This is a rebuild, started in June 2026, of my final-year project.

**[Try the live demo](https://swayam-fraudguard.streamlit.app)**. It is on free hosting, so after a quiet spell it may ask you to
wake it up first.

![The FraudGuard dashboard scoring a transfer that empties an account as fraud](docs/images/dashboard-fraud.png)

## What it does

FraudGuard models 200,000 PaySim transactions as a network of accounts instead of a flat table. A graph attention network
(GAT) learns from each transaction and from the accounts and transactions around it, then returns a fraud probability.

- **Scores new transactions on request.** Each one is added to the graph with its sender and receiver, including accounts the
  model has never seen.
- **Compares fairly.** Logistic regression, random forest and XGBoost use the same features and the same time-ordered split.
- **Runs as a service.** The API validates its input, ships as a Docker image and is covered by automated tests in CI.

An ordinary payment gets a score close to zero:

![The FraudGuard dashboard scoring an ordinary payment as legitimate](docs/images/dashboard-legitimate.png)

## How it works

```mermaid
flowchart LR
    A[PaySim<br/>200,000 transactions] --> B[Features and<br/>time-ordered split]
    B --> C[Heterogeneous<br/>graph]
    C --> D[Graph attention<br/>network]
    D --> E[FastAPI<br/>/score]
    E --> F[Streamlit<br/>dashboard]
```

The graph has three kinds of node (users, merchants and transactions) and six edge types: a user *sends* a transaction,
which a merchant *receives* or which is *paid to* another user, plus the reverse of each. The network stacks two attention
layers with a separate attention module for every edge type.

The data is split 70/15/15 in time order: the model learns from the fraud labels of the earliest transactions and is evaluated
on the latest ones. All transactions share one graph, so training sees the features and links of later transactions but never
their labels ([ADR-005](docs/adr/0005-transductive-graph-training.md)). More detail is in [docs/architecture.md](docs/architecture.md), and the reasoning behind each choice is in the
[decision records](docs/decisions.md).

## Results

The main metric is PR-AUC (area under the precision-recall curve), because only about 0.13% of PaySim transactions are fraud
and accuracy would say very little.

![Test PR-AUC for the graph attention network over five seeds and for random forest](docs/images/test-pr-auc.svg)

On the held-out test period the GAT reaches a PR-AUC of **0.3645 ± 0.0087** over five seeds, on par with random forest at
0.3570. The test period contains 11 fraud cases, so the score is reported as a spread over seeds and not as a single number.

The three baselines were ranked on the validation period:

| Baseline | Validation PR-AUC |
|---|---|
| Random forest | 0.4162 |
| Logistic regression | 0.3351 |
| XGBoost | 0.2735 |

The deployed checkpoint is the seed with the best validation PR-AUC (0.5127), chosen without looking at its test score. Full
tables are in [results/](results/).

## Built with

| Area | Tools |
|---|---|
| Model | PyTorch, PyTorch Geometric |
| Baselines | scikit-learn, XGBoost |
| API | FastAPI, Pydantic |
| Dashboard | Streamlit |
| Delivery | Docker, GitHub Actions, pytest, Ruff, Black |

## Project structure

```
fraudguard/
├── src/fraudguard/
│   ├── data/          subsampling, features, time-ordered split
│   ├── graph/         graph construction
│   ├── models/        GAT, baselines, tuning, evaluation
│   └── serving/       FastAPI service and scorer
├── dashboard/         Streamlit dashboard
├── tests/             pytest suite
├── results/           evaluation tables
├── notebooks/         exploratory data analysis
├── docs/              architecture and decision records
├── deploy/gcp/        Cloud Run deployment script
└── Dockerfile
```

## Setup

Requires Python 3.12. This installs the CPU version; for GPU training use `requirements.txt` instead.

```bash
git clone https://github.com/Swayam020/fraudguard.git
cd fraudguard
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install --no-deps -e .
```

Download [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) from Kaggle, save the CSV as `data/raw/paysim.csv`, then
build the graph and train:

```bash
python -m fraudguard.data.subsample
python -m fraudguard.data.features
python -m fraudguard.data.split
python -m fraudguard.graph.node_index
python -m fraudguard.graph.build_graph
python -m fraudguard.models.finalize_gat
```

Start the API and the dashboard in two terminals:

```bash
uvicorn fraudguard.serving.app:app --port 8000
streamlit run dashboard/app.py
```

To skip training, `streamlit run dashboard/live_demo.py` downloads the trained model and starts both at once. Run the tests
with `pytest`.

## Data and licence

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) is a synthetic dataset, simulated from real mobile-money logs, and
contains no real customer records. It is licensed CC BY-SA 4.0, as are the graph and feature files derived from it in the
[model release](https://github.com/Swayam020/fraudguard/releases/tag/model-files-v1). The code is released under the [MIT Licence](LICENSE).
