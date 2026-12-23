# FraudGuard architecture

FraudGuard has an offline part, which turns PaySim into a graph and trains a graph attention network (GAT), and an online
part, which scores one new transaction at a time.

## Offline: from CSV to checkpoint

```mermaid
flowchart LR
    A[PaySim CSV] --> B[First 200,000 rows<br/>in time order]
    B --> C[Nine features<br/>per transaction]
    C --> D[70/15/15 split<br/>by time]
    D --> E[Heterogeneous graph]
    E --> F[GAT, five seeds]
    F --> G[Checkpoint with best<br/>validation PR-AUC]
    D --> H[Logistic regression,<br/>random forest, XGBoost]
```

| Module | Path | Responsibility |
|---|---|---|
| Data | `src/fraudguard/data/` | Subsampling, feature engineering and the time-ordered split |
| Graph | `src/fraudguard/graph/` | Account and transaction indexing, `HeteroData` construction |
| Models | `src/fraudguard/models/` | Baselines, the GAT, training, tuning and evaluation |
| Serving | `src/fraudguard/serving/` | `FraudScorer` and the FastAPI service |
| Utils | `src/fraudguard/utils/` | Shared configuration, logging and helpers |
| Dashboard | `dashboard/` | Streamlit client for the API |

## Graph schema

Transactions are nodes, not edges, so each one carries its own features and receives messages from the accounts it touches.
Accounts are typed by their PaySim ID prefix: `C` is a user, `M` is a merchant.

```mermaid
flowchart LR
    U1((user)) -- sends --> T[transaction]
    T -- receives --> M((merchant))
    T -- paid_to --> U2((user))
```

Each of the three relations also has a reverse edge, which gives six edge types. For the 200,000 transactions the graph
holds 221,370 users and 73,427 merchants. The reasoning is in [ADR-004](adr/0004-graph-schema-and-gnn-evaluation.md).

## Model

Two layers of `GATConv` (hidden size 64, four attention heads, dropout 0.3), one convolution per edge type, summed. Users and
merchants have no features of their own, so each type shares a single learned embedding.

Training is transductive: every forward pass covers the whole graph, while the loss uses labels from the training period only
([ADR-005](adr/0005-transductive-graph-training.md)).

## Online: scoring a new transaction

```mermaid
sequenceDiagram
    participant D as Dashboard
    participant A as FastAPI service
    participant S as FraudScorer
    D->>A: POST /score
    A->>A: Validate fields and ranges
    A->>S: score(transaction)
    S->>S: Compute the nine features
    S->>S: Add the transaction and its accounts to a copy of the graph
    S->>S: Forward pass, softmax for the new node
    S-->>A: Fraud probability and graph context
    A-->>D: JSON response
```

The graph and checkpoint load once at startup. A request never changes the stored graph. Because account nodes share one
embedding per type, an account the model has never seen can still be scored.

## Deployment

`Dockerfile` builds a CPU-only image with the four artefacts the scorer needs. `deploy/gcp/deploy.sh` deploys it to Google
Cloud Run.

The [live demo](https://swayam-fraudguard.streamlit.app) runs on Streamlit Community Cloud. `dashboard/live_demo.py` downloads
the model files from the GitHub release, checks their hashes, starts the FastAPI service in a background thread and opens the
dashboard against it.
