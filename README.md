# ChainIntel Pro

**GraphSAGE link prediction and unsupervised anomaly scoring on an Ethereum transaction graph, with a CPU-only Streamlit dashboard.** 🔗

[![CI](https://github.com/Professional50coder/blockchain-gnn-link-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Professional50coder/blockchain-gnn-link-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/streamlit-dashboard-FF4B4B)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/Professional50coder/blockchain-gnn-link-prediction)

**Live app:** https://blockchain-gnn-link-prediction.streamlit.app/

## Results at a glance 📊

GraphSAGE scores highest of the methods compared on held-out transactions, on both a random and a temporal split. All tables, over several seeds, are in [`paper_results.md`](paper_results.md); the metrics of the exact model in the dashboard are in [`dashboard_metrics.json`](dashboard_metrics.json).

What makes it work:

- **Eight wallet features:** transaction count, ETH sent, ETH received, average value, counterparties, active days and in/out degree.
- **Directed decoder:** the sender and the receiver have their own learned projections, so A → B and B → A can score differently.
- **Cross-fitting:** a supervised edge never contributes to its own features or message passing, which matches test conditions.
- **No leakage:** edges are split first, and everything the model sees is computed from training edges.

How to read the scores:

- The lead over a model that uses the same features without the graph is small.
- On matched negatives (fake pairs built from real senders and receivers) every method is close to guessing. The score says how active and typical two wallets are. It is not a forecast of who will pay whom.
- The data covers two short windows, on 2023-08-15 and 2026-02-09.
- There are no fraud labels, so there is no fraud-detection accuracy to report. Flagged wallets are statistical outliers, not confirmed illicit addresses.

## Worked example 🔍

Score a transfer with the same files the dashboard uses:

```python
import numpy as np, pandas as pd
from utils.ml_utils import compute_link_probability, link_signals

emb = np.load("node_embeddings.npy")
decoder = dict(np.load("decoder.npz"))
sender, receiver = pd.read_csv("edges.csv").iloc[0]

print(compute_link_probability(emb[sender], emb[receiver], decoder))  # sender -> receiver
print(link_signals(emb[sender], emb[receiver], decoder))              # what the score is made of
```

## Quickstart ⚡

```bash
git clone https://github.com/Professional50coder/blockchain-gnn-link-prediction.git
cd blockchain-gnn-link-prediction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                                # dashboard at http://localhost:8501
```

| I want to | Command |
|---|---|
| Run the tests | `pip install -r requirements-dev.txt && python -m pytest -q` |
| Reproduce the results | `pip install torch scipy && python paper_experiments.py` (CPU, about 15 minutes) |
| Retrain the dashboard model | `pip install torch scipy && python train_dashboard.py` (CPU, a minute or two) |
| Run in Docker | `docker build -t chainintel . && docker run -p 8501:8501 chainintel` (written but not built or run by the author yet) |

**What it is, in three bullets**

- A two-layer GraphSAGE encoder turns each wallet in a transaction graph into a 64-dimensional embedding.
- The embeddings answer two questions: *how plausible is a transfer between these two wallets?* (link prediction) and *which wallets look structurally unlike the rest?* (Isolation Forest).
- Training happens offline. The dashboard loads saved files and never imports PyTorch, so it runs on a free CPU host.

## Contents

1. [The problem](#the-problem)
2. [Why we built it](#why-we-built-it)
3. [What it does](#what-it-does)
4. [Use cases](#use-cases)
5. [Product tour](#product-tour)
6. [How it works](#how-it-works)
7. [Architecture](#architecture)
8. [Models and why](#models-and-why)
9. [Design decisions](#design-decisions)
10. [Feature matrix](#feature-matrix)
11. [Limits](#limits)
12. [Compared with rule-based screening](#compared-with-rule-based-screening)
13. [Tech stack](#tech-stack)
14. [Repository layout](#repository-layout)
15. [Running locally](#running-locally)
16. [Testing](#testing)
17. [Deploying](#deploying)
18. [Roadmap](#roadmap)

---

## The problem

Ethereum data is public, but a list of transfers is hard to read. It tells you that address A sent value to address B. It does not tell you which wallets behave alike, whether two wallets are likely to interact, or which wallets do not fit the network's normal patterns.

Questions like these come up in counterparty screening, compliance triage and on-chain research. Answering them by hand means writing per-address queries and heuristics. ChainIntel Pro treats the chain as a directed graph and learns one representation per wallet that both questions can use.

## Why we built it

The project began as a Colab notebook (`Link_Prediction.ipynb`). It trains GraphSAGE on a snapshot of Ethereum transfers, then runs Isolation Forest on the resulting embeddings. The dashboard was added later so the results could be explored, and so a live mainnet address could be checked against the trained model, without re-running the notebook. Several of the notebook's weaknesses are documented below and not hidden. The roadmap in [`docs/ROADMAP.md`](docs/ROADMAP.md) was written from the source code, not from the earlier documentation.

## What it does

| Capability | Problem it removes |
|---|---|
| **Wallet-pair link probability** from learned embeddings | Judging how likely two wallets are to interact without hand-written heuristics |
| **Unsupervised anomaly scoring** (Isolation Forest on embeddings, normalised to a 0–100 risk score with four tiers) | No labelled fraud set is needed to build a review queue |
| **Per-wallet investigation** (risk breakdown, transactions, flagged counterparties, embedding statistics, top-5 cosine neighbours) | Jumping between tools to understand why a wallet stands out |
| **Embedding explorer** (2D/3D PCA, nearest-neighbour search) | Checking that the embeddings actually carry structure |
| **Subgraph visualisation** (one or two steps out, live and draggable) | Seeing a wallet's local neighbourhood instead of reading edge lists |
| **Live chain lookup** (Etherscan v2 REST + Web3.py `eth_getLogs` decoding of ERC-20 `Transfer` events) | Connecting a mainnet address to its score in the trained graph |
| **CSV export** of predictions, the fraud table, investigations, transactions and event logs | Copying results out by hand |

## Use cases

- **Review-queue triage.** Rank wallets by structural anomaly and send the top of the list to an analyst. The output is a candidate list, not a verdict (see [Limits](#limits)).
- **Counterparty context.** Look up a mainnet address. If it is in the training graph, see its degree, counterparties and risk tier.
- **Entity exploration.** Find wallets whose embeddings sit close to a wallet of interest.
- **Teaching and demonstration.** The *Architecture & ML* screen shows the forward pass, the decoder and how Isolation Forest scores wallets, next to live values.

## Product tour

The app opens on a landing page with a working review queue of real wallets, example pairs scored by the trained model, results against other methods, and hosting and data facts. **Home page** in the sidebar brings you back to it.

The sidebar switches between nine screens and between light and dark mode, and shows the connection status. Results update as you change an input. Each screen ends with flip cards that explain its terms in plain words. Animations stop for visitors whose system asks for reduced motion.

| # | Screen | What you can do |
|---|---|---|
| 1 | Overview | Headline counts, flagged wallets by level, the most unusual wallets, and links to every screen |
| 2 | Graph Analytics | Degree distributions with hubs marked, and a transaction explorer you can filter by numeric wallet ID |
| 3 | Link Prediction | *One pair*: pick an example or enter two addresses, swap the direction, and see what the score is made of. *Random pairs*: 5–30 pairs, exportable as CSV |
| 4 | Anomaly Detection | Risk table filtered by tier and minimum score. Per-wallet investigation with tabs for risk, transactions, network and embedding (8×8 heatmap, top-5 similar wallets) |
| 5 | Model Performance | Training-loss curve, ROC curve, comparison with other methods and an evaluation summary |
| 6 | Architecture & ML | Animated pipeline diagram. Tabs for layers, forward-pass maths, decoder (with a live two-wallet breakdown), Isolation Forest, and config |
| 7 | Embedding Space | PCA scatter of 1,000–6,000 sampled wallets, with an optional highlighted wallet and K-nearest-neighbour search |
| 8 | Network Visualization | Live directed graph around any wallet: drag wallets, hover for details, click one to move to it. Up to 100 links, one or two steps out. Also a side-by-side view of the most unusual wallets |
| 9 | Live Blockchain Explorer | Balance, transactions, token transfers, decoded ERC-20 event logs (1,000–50,000 block look-back), a GNN cross-reference and contract details for any mainnet address |

## How it works

1. **Ingest.** `ethereum_transactions.csv` holds sender, receiver, value, timestamp, gas and gas price from the Google BigQuery Ethereum public dataset. Rows with a missing endpoint and self-transfers are dropped. The extraction query is not in the repository.
2. **Split.** Unique directed edges are split 70 / 15 / 15 into train, validation and test before anything else is computed.
3. **Build features and graph.** Eight features per wallet and the message-passing graph come from training edges only. Features are log-scaled and standardised.
4. **Train.** A two-layer GraphSAGE encoder and a directed decoder learn to tell real edges from random pairs. Each epoch supervises one fifth of the training edges, with inputs built from the other four fifths. The epoch with the best validation ROC-AUC is kept.
5. **Export.** `train_dashboard.py` measures the model on the test edges, then computes the served embeddings over all edges and saves them with the decoder weights.
6. **Score anomalies.** Isolation Forest (200 trees, contamination 0.02) runs on the embeddings. Wallets labelled `-1` go to `fraudulent_wallets.csv` with their raw score.
7. **Serve.** `app.py` loads the files with `@st.cache_data`, computes link scores on demand and rescales flagged wallets to a 0–100 risk score: Critical ≥ 80, High ≥ 60, Medium ≥ 35, Low below that.

## Architecture

The key structural decision is the **artifact boundary**. Everything above it needs PyTorch (a CPU is enough). Everything below it needs only NumPy, pandas, scikit-learn and Streamlit.

```mermaid
flowchart LR
    subgraph Offline["Offline training (train_dashboard.py, PyTorch)"]
        A[ethereum_transactions.csv] --> B[Clean + LabelEncoder]
        B --> D[Edge split 70/15/15]
        D --> C[Directed graph<br/>8 wallet features]
        C --> E[GraphSAGE encoder<br/>2 layers, 64-d]
        E --> X[Directed decoder]
        E --> F[Embeddings]
        F --> G[Isolation Forest<br/>200 trees, 2%]
    end

    subgraph Artifacts["Artifact boundary (committed files)"]
        H[(node_embeddings.npy)]
        I[(label_encoder.pkl)]
        J[(edges.csv)]
        K[(fraudulent_wallets.csv)]
        L[(loss_history.npy)]
        M[(roc_data.npz)]
        X2[(decoder.npz)]
        X3[(dashboard_metrics.json<br/>paper_results.json)]
    end

    subgraph Serving["Serving (Streamlit, CPU only)"]
        N[app.py: 9 screens]
        O[utils/ml_utils.py<br/>decoder, PCA, risk]
        P[utils/viz.py<br/>Plotly + NetworkX]
        Q[utils/blockchain.py]
        R[utils/theme.py]
    end

    S[(Etherscan v2 API)]
    T[(Ethereum JSON-RPC)]

    F --> H
    X --> X2
    E --> X3
    B --> I
    B --> J
    G --> K
    E --> L
    E --> M
    H & I & J & K & L & M & X2 & X3 --> N
    N --> O & P & R
    N --> Q
    Q --> S
    Q --> T
```

Static versions of the diagrams are in [`docs/`](docs/). They were drawn for the first version of the model, so the diagram above is the current one:

![System architecture](docs/architecture.png)

![Query paths](docs/query-paths.png)

### Components

| Component | File | Responsibility |
|---|---|---|
| Training and export | `train_dashboard.py` | Trains the served model and writes every file the dashboard loads |
| Experiments | `paper_experiments.py` | Baselines, ablation and controls over several seeds and both splits |
| Original notebook | `Link_Prediction.ipynb` | First version of the model, kept for history |
| Old exporter | `save_dashboard_data.py` | Exports the notebook model. Its files do not work with the current decoder |
| Dashboard | `app.py` | Data loading, sidebar, nine screens |
| ML helpers | `utils/ml_utils.py` | Directed link decoder, PCA projection, cosine top-k, risk normalisation and tiers, graph statistics |
| Chain client | `utils/blockchain.py` | Etherscan v2 calls (balance, txs, token transfers, contract check, tx count). Web3 connection and ERC-20 `Transfer` log decoding. A lookup table of known DeFi protocol addresses |
| Visualisation | `utils/viz.py` | Loss/ROC/fraud charts, PCA scatter, network subgraph, architecture diagram and animation, decoder signals, timelines, degree distributions |
| Theme | `utils/theme.py` | Light/dark palettes, one colour-blind-checked risk scale, chart template and CSS |
| Landing page and cards | `utils/ui/` | Landing page, page headers with animated scenes, flip cards |
| Sample generator | `generate_sample_data.py` | Writes *random* placeholder artifacts (1,000 wallets, 5,000 transactions) for UI testing only |

### Data schema

| File | Shape / columns | Notes |
|---|---|---|
| `ethereum_transactions.csv` | `from_address, to_address, value, block_timestamp, gas, gas_price` | Raw input for training |
| `edges.csv` | `from_id, to_id`, one row per transaction | Integer node IDs from the label encoder |
| `node_embeddings.npy` | wallets × 64 float | Row *i* is the embedding of node ID *i* |
| `decoder.npz` | sender and receiver weights | Trained decoder, applied with NumPy in the app |
| `dashboard_metrics.json`, `paper_results.json` | JSON | Metrics shown on the Model Performance screen |
| `label_encoder.pkl` | scikit-learn `LabelEncoder` | Address ↔ node ID |
| `fraudulent_wallets.csv` | `wallet_id, fraud_label, fraud_score, wallet_address` | `fraud_label = -1` for every row. `fraud_score` is Isolation Forest's `decision_function` (lower means more anomalous) |
| `loss_history.npy` | 100 floats | Per-epoch training loss |
| `roc_data.npz` | `fpr`, `tpr`, `auc` | Test-split ROC data shown on the Model Performance screen |

`app.py` adds two columns at load time: `risk_score` (0–100) and `risk_level` (tier).

## Models and why

**Encoder: GraphSAGE** ([Hamilton et al., 2017](https://arxiv.org/abs/1706.02216)). It learns how to aggregate neighbours instead of storing one vector per node, which suits a graph that grows. After two layers each embedding summarises a wallet's two-hop neighbourhood.

**Decoder: learned and directed.**

```
match    = (W_s·h_u + b_s) · (W_r·h_v + b_r)
score    = match + (w_s·h_u + c_s) + (w_r·h_v + c_r)
P(u → v) = sigmoid(score)
```

The dashboard uses exactly this decoder with the trained weights. Training used one random pair per real edge, so the probability is relative to random pairs, not to all possible transfers.

| Setting | Value |
|---|---|
| Input features | 8, log-scaled and standardised |
| Hidden / output dim | 64 / 64, L2-normalised output |
| Optimiser | Adam, lr 0.01 |
| Loss | Binary cross-entropy, one random negative per positive, resampled each epoch |
| Epochs | 100, best validation epoch kept |
| Cross-fitting | 5 folds |

**Anomaly model: Isolation Forest.** It needs no labels, which matches the data. Contamination is fixed at 2%, so the number of flagged wallets is a parameter choice, not a finding.

**Controls.** `paper_experiments.py` also trains gradient boosting on the same features without the graph, and scores every method on matched negatives. Read these next to the headline score.

**Earlier versions.** The original notebook computed degrees before splitting, which leaked test edges into the features. [`train_lp.py`](train_lp.py) was the first leakage-free check and is kept with its output, [`metrics.json`](metrics.json) and [`metrics_temporal.json`](metrics_temporal.json).

## Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| Train offline, serve from saved artifacts | The dashboard has no PyTorch dependency, starts fast and fits free CPU hosting | Embeddings are a snapshot. New wallets cannot be scored without retraining |
| Commit the artifacts to git | `streamlit run app.py` works right after cloning, and the hosted app needs no build step | Several MB of binaries in the repo |
| Eight log-scaled wallet features | Heavy-tailed activity stays comparable between small wallets and hubs | Gas and exact timing are not used |
| Unsupervised anomaly detection | No labelled fraud data is available | Flags "unusual", not "illicit". The flag rate is set by the contamination parameter |
| Same trained decoder in training and serving | The app shows what was evaluated | Adds a small weights file |
| Risk score min-max normalised over the flagged set only | Gives a readable 0–100 ranking among the flagged wallets | Scores are relative to that set. Unflagged wallets show 0 / "Clean" in the explorer |
| Sampled PCA (≤ 6,000) and sampled nearest neighbours (3,000, fixed seeds) | Keeps interactive screens responsive | Neighbour search is approximate: the true nearest wallet may not be in the sample |
| Etherscan key and RPC URL read from environment variables, public RPC fallback | The explorer works without configuration and no secrets live in code | Anonymous and public endpoints are rate-limited |

## Feature matrix

| Feature | Offline (training) | Dashboard | Needs network |
|---|:-:|:-:|:-:|
| Graph construction and GraphSAGE training | Yes | No | PyTorch install |
| Isolation Forest fit | Yes | No | No |
| Link probability for in-dataset addresses | Directed decoder | Same directed decoder | No |
| Risk table, tiers, investigation | No | Yes | No |
| PCA explorer and nearest neighbours | No | Yes | No |
| Network subgraph | No | Yes | No |
| Loss and ROC charts | Matplotlib | Plotly | No |
| Balance, transactions, token transfers | No | Yes | Etherscan |
| ERC-20 `Transfer` log decoding | No | Yes | JSON-RPC |
| GNN cross-reference for a live address | No | Yes, if the address is in the training graph | Etherscan |
| CSV export | No | Yes | No |
| Light/dark theme | No | Yes | No |

## Limits

- **Link scores are not forecasts.** They mostly reflect how active each wallet is. On matched negatives every method is close to guessing.
- **Scores for known pairs are not a test.** The served embeddings use all transactions, so pairs already in the data are scored with knowledge of them. Test metrics come from held-out edges only.
- **Two short time windows.** The data does not support claims about long-term behaviour, bursts or inactivity.
- **Probabilities are relative to random pairs**, one per real edge. Real transfers are far rarer than that.
- **Anomalous does not mean criminal.** Exchange hot wallets, contracts and other high-volume addresses are unusual too. No flag has been checked against labelled data or public tag lists.
- **It is a snapshot.** An address outside the training wallets has no embedding. The Live Explorer shows chain data for it but cannot score it.
- **`generate_sample_data.py` creates random data.** Running it overwrites the real artifacts in the working directory.
- **Dependencies have minimum versions only**, not exact pins.

## Compared with rule-based screening

Typical rule-based screening checks addresses against known lists and fixed thresholds: blocklists, value limits, velocity counts. This project takes a different approach and has a different profile:

| Aspect | Rule-based screening | ChainIntel Pro |
|---|---|---|
| Input | Known-bad lists and hand-set thresholds | Graph structure only |
| Unknown patterns | Missed unless a rule exists | Can surface structural outliers with no prior rule |
| Explainability | High: the rule that fired is the reason | Low: an anomaly score from a 64-d embedding. The investigation tabs give context, not a reason |
| Labels needed | Lists must be maintained | None |
| Precision | Depends on list quality | Not measured. No validation against labelled wallets |
| Coverage of new wallets | Immediate | None until retraining |

In practice the two complement each other. Rules handle known-bad addresses, and embedding-based scoring proposes candidates for review. This repository implements only the second.

## Tech stack

| Layer | Tools |
|---|---|
| Training | Python, PyTorch, SciPy, scikit-learn (the original notebook also used PyTorch Geometric and Google Colab) |
| Serving | Streamlit, NumPy, pandas, scikit-learn (PCA; the pickled `LabelEncoder`) |
| Visualisation | Plotly, NetworkX |
| Chain access | `requests` (Etherscan v2 API, chain ID 1), Web3.py (`eth_getLogs`) |
| Dev environment | Dev Container on `mcr.microsoft.com/devcontainers/python:1-3.11-bookworm` |

## Repository layout

```
├── app.py                     # Streamlit dashboard, 9 screens (entry point)
├── utils/
│   ├── ml_utils.py            # decoder, PCA, cosine top-k, risk scoring, graph stats
│   ├── blockchain.py          # Etherscan v2 + Web3.py helpers, known-protocol table
│   ├── viz.py                 # Plotly / NetworkX figures
│   ├── theme.py               # palettes, chart template, CSS
│   └── ui/                    # landing page, animated headers, flip cards
├── Link_Prediction.ipynb      # original training notebook
├── train_dashboard.py         # trains the served model and exports the dashboard files
├── paper_experiments.py       # baselines, ablation and controls
├── paper_results.json, paper_results.md  # its output
├── dashboard_metrics.json     # held-out metrics of the served model
├── decoder.npz                # trained decoder weights
├── train_lp.py                # first leakage-free check (random / temporal split)
├── metrics.json, metrics_temporal.json   # its reproducible output
├── tests/                     # pytest suite (utils + artifact consistency)
├── .github/workflows/ci.yml   # tests on every push / PR
├── Dockerfile                 # dashboard image (not yet built)
├── save_dashboard_data.py     # exporter for the original notebook
├── generate_sample_data.py    # random placeholder artifacts (testing only)
│
├── node_embeddings.npy        # ┐
├── label_encoder.pkl          # │
├── edges.csv                  # │ committed artifacts: the interface
├── fraudulent_wallets.csv     # │ between training and serving
├── loss_history.npy           # │
├── roc_data.npz               # ┘
├── ethereum_transactions.csv  # raw transfer sample (see Limits)
├── Ethereum Historical Data.csv  # daily ETH price history; not used by any code
├── files.zip                  # archive of an earlier app/docs version
│
├── docs/
│   ├── architecture.png/.svg  # system diagram
│   ├── query-paths.png/.svg   # request-path diagram
│   └── ROADMAP.md             # prioritised enhancement plan
├── attached_assets/           # image asset (not referenced by code)
├── QUICKSTART.md              # walkthrough for the original notebook
├── FIXES.md                   # notes on past runtime errors and fixes
├── replit.md                  # notes from the Replit-hosted version
├── requirements.txt
├── .env.example               # ETHERSCAN_API_KEY, WEB3_PROVIDER_URL
├── .streamlit/config.toml     # dark theme defaults
└── .devcontainer/devcontainer.json
```

## Running locally

Requires **Python 3.10 or newer**. The code uses `X | None` type hints in function signatures.

```bash
git clone https://github.com/Professional50coder/blockchain-gnn-link-prediction.git
cd blockchain-gnn-link-prediction

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

The app opens at `http://localhost:8501`. All the files it needs are committed, so there is nothing to train first. If a required artifact is missing, the app stops and lists the missing files.

### Optional configuration

The Live Blockchain Explorer works without configuration, using Etherscan's anonymous rate limit and a public RPC (`https://eth.mainnet.public.blastapi.io`). For reliable use, set:

```bash
export ETHERSCAN_API_KEY="your_key_here"          # free key: https://etherscan.io/myapikey
export WEB3_PROVIDER_URL="https://eth-mainnet.g.alchemy.com/v2/your_key"   # any mainnet RPC
```

On Windows PowerShell, use `$env:ETHERSCAN_API_KEY = "your_key_here"`. `ETHERSCAN_API_KEY_DEFAULT` is read as a secondary fallback. The app reads these from the process environment and does not load `.env` files itself. `.env.example` documents the variables.

### Retraining

Run `python train_dashboard.py`. It trains the model and overwrites the dashboard files in the repository root.

## Testing

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

The suite covers the decoder, risk scoring, PCA, nearest neighbours and graph statistics (`test_ml_utils.py`), agreement between the committed files (`test_artifacts.py`), the landing page and every dashboard screen in both colour modes without network access (`test_app_screens.py`), and leakage checks for the experiments (`test_paper_experiments.py`, skipped when PyTorch is missing). GitHub Actions runs it on Python 3.11 and 3.12 ([`ci.yml`](.github/workflows/ci.yml)). Live Etherscan and Web3 calls are not covered; [`FIXES.md`](FIXES.md) lists past runtime issues.

## Deploying

The live instance runs on **Streamlit Community Cloud** at https://blockchain-gnn-link-prediction.streamlit.app/.

1. Connect the GitHub repository at [share.streamlit.io](https://share.streamlit.io) and set the main file to `app.py`.
2. Optionally add `ETHERSCAN_API_KEY` and `WEB3_PROVIDER_URL` as root-level secrets in the app settings. Streamlit Community Cloud exposes root-level secrets as environment variables, which is how `utils/blockchain.py` reads them.
3. The committed artifacts are served as-is. Retraining means committing new artifacts.

Keep individual files under GitHub's 100 MB limit. The largest artifact today is `node_embeddings.npy`.

## Roadmap

The full prioritised plan is in [docs/ROADMAP.md](docs/ROADMAP.md). The P0 items:

- **Done:** leakage-free metrics (A1, A2), one decoder for training and serving (A3), normalised features (A4), `app_fixed.py` removed, devcontainer points at `app.py`, dependency floors set. Left: untrack tooling leftovers (D2).
- **Rotate any previously exposed API keys** (E1, E2) and purge them from git history: a key-like string from an earlier README is still present in old commits even though the current tree is clean.

After that: a larger graph over a longer period, harder negatives in training, ranking metrics (Hits@K, MRR) and explanations for each flag.

## Acknowledgments

- **Model:** GraphSAGE, [Hamilton et al., 2017](https://arxiv.org/abs/1706.02216)
- **Data:** Ethereum transfers. The in-app methodology names the Google BigQuery Ethereum public dataset.
- **Frameworks:** PyTorch Geometric, Streamlit, Plotly, scikit-learn, NetworkX, Web3.py

## License

No license file is committed, so default copyright applies until the owner adds one.
