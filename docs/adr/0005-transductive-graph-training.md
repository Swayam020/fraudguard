# ADR-005: Transductive Graph Training

## Status

Accepted. Corrects one consequence of ADR-002.

## Context

ADR-002 splits the transactions 70/15/15 by time and lists "zero temporal leakage" as a consequence. That is too strong.
The labels are separated by time, but two inputs are computed over all 200,000 transactions:

1. **The graph.** `build_graph.py` puts the training, validation and test transactions in one graph, and `train_gat.py` runs
   each forward pass over all of it. A training transaction can receive messages from a later one through a shared account.
2. **One feature.** `amount_z` is standardised with the mean and standard deviation of the whole sample. All models use it.

## Decision

Describe the setup as **transductive training with time-ordered labels**, and keep the existing pipeline and results.

- The loss uses labels from the training period only.
- Validation labels are used for early stopping and model selection. Test labels are used only for the final evaluation.
- Features and edges of later transactions are visible during training. Their labels are not.

## Consequences

- The project documentation says "time-ordered split" and does not claim that the pipeline is free of leakage.
- The published scores measure ranking on later transactions whose features and links were already in the graph.
- A strictly inductive version would train on a graph of the training period alone, add later transactions only for evaluation,
  and take the `amount_z` statistics from the training period. That is a change to the pipeline and needs new results.
