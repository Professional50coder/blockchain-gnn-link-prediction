"""
app.py  —  Blockchain GNN Transaction Intelligence Dashboard
GraphSAGE link prediction + Isolation Forest anomaly scoring on Ethereum Mainnet
Enhanced with Web3.py event-log parsing, PCA embedding explorer, live architecture diagram.
"""
import json
import os
import re
import pickle
import logging
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ── Utils modules ─────────────────────────────────────────────────────────
from utils.theme import LEVELS, get_palette, inject_css, landing_css
from utils.ui import (
    SCREEN, SCREENS, flash_cards, landing, landing_data, likelihood, link_meter, page_header, risk_banner,
)
from utils.ml_utils import (
    normalise_fraud_score, risk_label,
    compute_link_probability, compute_pca_projection,
    find_top_k_similar, create_graph_statistics,
)
from utils.blockchain import (
    DEFI_PROTOCOLS, KNOWN_EVENTS, ETHERSCAN_API_KEY,
    fetch_eth_balance, fetch_transactions, fetch_token_transfers,
    check_is_contract, fetch_tx_count, detect_protocols_from_txs,
    fetch_event_logs_web3, get_latest_block_info, get_web3,
)
from utils.viz import (
    plot_loss_curve, plot_roc_curve, plot_fraud_distribution,
    create_network_subgraph, plot_pca_embeddings,
    plot_decoder_signals,
    plot_transaction_timeline, plot_event_log_chart,
    plot_degree_distributions, render_architecture_animation,
)

# ── Logging ───────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChainIntel Pro",
    page_icon="⛓",
    layout="wide",
    initial_sidebar_state="auto",
)

# ── Session-state defaults ────────────────────────────────────────────────
for _k, _v in [("search_history", []), ("dark_mode", True), ("live_lookup_addr", ""),
               ("entered", False)]:
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ── CSS injection ─────────────────────────────────────────────────────────
inject_css(st.session_state.dark_mode)
p = get_palette()                          # live palette dict for inline styles
RISK = p["risk"]


def chart(fig, width="stretch") -> None:
    """Draw with our own template. Streamlit's chart theme would force dark colours in light mode."""
    st.plotly_chart(fig, theme=None, width=width, config={"displayModeBar": False})


def flip_theme() -> None:
    st.session_state.dark_mode = not st.session_state.dark_mode


def set_state(**values) -> None:
    st.session_state.update(values)


def random_wallet(key: str) -> None:
    st.session_state[key] = int(np.random.randint(0, embeddings.shape[0]))


# ── Inline helpers ────────────────────────────────────────────────────────
def is_valid_eth_address(addr: str) -> bool:
    return bool(re.fullmatch(r"0x[0-9a-fA-F]{40}", addr.strip()))

def risk_badge(score: float) -> str:
    lbl = risk_label(score)
    cls = {"Critical": "risk-critical", "High": "risk-high",
           "Medium": "risk-medium", "Low": "risk-low"}[lbl]
    return f'<span class="{cls}">{lbl}</span>'

# ── Data loading ──────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    required = {
        "node_embeddings.npy":   "GNN node embeddings",
        "edges.csv":             "Transaction edge list",
        "fraudulent_wallets.csv":"Anomaly detection results",
        "label_encoder.pkl":     "LabelEncoder (address ↔ ID)",
        "decoder.npz":           "Trained link decoder",
        "dashboard_metrics.json":"Held-out metrics of the served model",
        "paper_results.json":    "Baseline and ablation results",
    }
    missing = [f"• **{f}** — {d}" for f, d in required.items() if not os.path.exists(f)]
    if missing:
        st.error("### Required data files missing\n" + "\n".join(missing))
        st.stop()
    try:
        embeddings = np.load("node_embeddings.npy")
        edges      = pd.read_csv("edges.csv")
        fraud_df   = pd.read_csv("fraudulent_wallets.csv")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with open("label_encoder.pkl", "rb") as fh:
                le = pickle.load(fh)
        loss_history = None
        try:   loss_history = np.load("loss_history.npy")
        except FileNotFoundError: pass
        fpr = tpr = roc_auc_val = None
        try:
            roc = np.load("roc_data.npz")
            fpr, tpr, roc_auc_val = roc["fpr"], roc["tpr"], float(roc["auc"])
        except FileNotFoundError: pass
        s_min = float(fraud_df["fraud_score"].min())
        s_max = float(fraud_df["fraud_score"].max())
        fraud_df["risk_score"] = fraud_df["fraud_score"].apply(
            lambda s: round(normalise_fraud_score(s, s_min, s_max), 1))
        fraud_df["risk_level"] = fraud_df["risk_score"].apply(risk_label)
        return embeddings, edges, fraud_df, le, loss_history, (fpr, tpr, roc_auc_val)
    except Exception as exc:
        logger.exception("Fatal data load error")
        st.error(f"Error loading data: {exc}")
        st.stop()


@st.cache_data
def _graph_stats(edges_df: pd.DataFrame) -> dict:
    return create_graph_statistics(edges_df)


@st.cache_data(show_spinner=False)
def _pca_coords(emb: np.ndarray, sample_size: int, n_components: int):
    return compute_pca_projection(emb, sample_size=sample_size, n_components=n_components)


@st.cache_data
def load_model_info():
    with np.load("decoder.npz") as d:
        decoder = {k: d[k] for k in d.files}
    with open("dashboard_metrics.json") as fh:
        metrics = json.load(fh)
    with open("paper_results.json") as fh:
        return decoder, metrics, json.load(fh)


# ── Load data ─────────────────────────────────────────────────────────────
embeddings, edges, fraud_df, le, loss_history, (fpr, tpr, roc_auc_val) = load_data()
DECODER, METRICS, PAPER = load_model_info()
stats     = _graph_stats(edges)
WALLET_SET = set(le.classes_)
FRAUD_IDS: set = set(fraud_df["wallet_id"].tolist()) if "wallet_id" in fraud_df.columns else set()

# ═══════════════════════════════════════════════
# LANDING PAGE (first visit, or "Home page" in the sidebar)
# ═══════════════════════════════════════════════
if not st.session_state.entered:
    landing_css()
    choice = landing(landing_data(embeddings, edges, fraud_df, le.classes_, DECODER), st.session_state.dark_mode)
    if choice.theme:
        flip_theme()
        st.rerun()
    if choice.open in SCREEN:
        set_state(entered=True, nav=choice.open)
        st.rerun()
    st.stop()

# ═══════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════
with st.sidebar:
    st.markdown(f"""<div class="sidebar-logo"><svg viewBox="0 0 32 32"><rect width="32" height="32" rx="9" fill="{p['button']}"/><path d="M9 21L16 10L23 21" stroke="#fff" stroke-width="2" fill="none"/><circle cx="9" cy="21" r="3.4" fill="#fff"/><circle cx="16" cy="10" r="3.4" fill="#fff"/><circle cx="23" cy="21" r="3.4" fill="#fff"/></svg>
<div><div class="sidebar-product-name">ChainIntel Pro</div><div class="sidebar-tagline">Ethereum wallet graph</div></div></div>""", unsafe_allow_html=True)
    section = st.radio("Screen", list(SCREEN), key="nav", label_visibility="collapsed",
                       format_func=lambda v: f":material/{SCREEN[v][1]}: {SCREEN[v][3]}")
    b1, b2 = st.columns(2)
    b1.button("Home page", key="home", width="stretch", on_click=set_state, kwargs={"entered": False})
    b2.button("Light mode" if st.session_state.dark_mode else "Dark mode", key="theme_toggle", width="stretch",
              on_click=flip_theme)

    st.markdown("---")

    # ── Connection status ─────────────────────────────────────────────
    st.markdown('<p class="section-label">Connections</p>', unsafe_allow_html=True)
    _w3_ok = get_web3() is not None
    st.markdown(f"""
    <div class="conn-pill {'connected' if ETHERSCAN_API_KEY else 'disconnected'}">
        <span class="status-dot-{'green' if ETHERSCAN_API_KEY else 'red'}"></span>
        Etherscan {'connected' if ETHERSCAN_API_KEY else 'has no key'}
    </div>
    <div class="conn-pill {'connected' if _w3_ok else 'disconnected'}">
        <span class="status-dot-{'green' if _w3_ok else 'red'}"></span>
        Ethereum node {'connected' if _w3_ok else 'not reachable'}
    </div>
    <div class="conn-pill connected">
        <span class="status-dot-green"></span>
        Model loaded
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════
# OVERVIEW
# ═══════════════════════════════════════════════
page_header(section)

if "🏠 Overview" in section:
    tier_counts = {lv: int((fraud_df["risk_level"] == lv).sum()) for lv in LEVELS[:4]}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Wallets", f"{embeddings.shape[0]:,}", help="Each wallet is a node with 8 features and a 64-number profile.")
    c2.metric("Recorded transfers", f"{stats['total_transactions']:,}", help="Directed edges, from sender to receiver.")
    c3.metric("Flagged as unusual", f"{len(fraud_df):,}",
              help="The 2% of wallets least like the rest, found by Isolation Forest. Unusual does not mean illegal.")
    c4.metric("Link ROC-AUC", f"{roc_auc_val:.3f}" if roc_auc_val else "N/A",
              help="How well held-out transfers rank above random pairs. 0.5 is guessing. See Model performance for a harder test.")

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown("### Flagged wallets by level")
        st.html('<div class="tiers">' + "".join(f'<i style="flex:{n};--c:{RISK[lv]}"></i>' for lv, n in tier_counts.items() if n) + "</div>"
                + "".join(f'<div class="tier-row" style="--c:{RISK[lv]}"><i></i>{lv}<span>score {band}</span><b>{tier_counts[lv]:,}</b></div>'
                          for lv, band in zip(LEVELS, ["80 to 100", "60 to 79", "35 to 59", "0 to 34"])))
        st.button("Open anomaly detection", type="primary", width="stretch", on_click=set_state, kwargs={"nav": SCREENS[3][0]})
    with right:
        st.markdown("### Most unusual wallets")
        top = fraud_df.sort_values("risk_score", ascending=False).head(7)
        st.dataframe(pd.DataFrame({
            "Wallet": le.inverse_transform(top["wallet_id"].astype(int)), "ID": top["wallet_id"],
            "Score": top["risk_score"],
            "Sent": [int((edges["from_id"] == w).sum()) for w in top["wallet_id"]],
            "Received": [int((edges["to_id"] == w).sum()) for w in top["wallet_id"]],
        }), width="stretch", hide_index=True, column_config={
            "Wallet": st.column_config.TextColumn("Wallet", width="medium"),
            "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f")})

    st.markdown("### Where to next")
    for row in (SCREENS[1:5], SCREENS[5:]):
        for col, (value, icon, _, title, text) in zip(st.columns(4), row):
            with col.container(key="card-" + icon, height="stretch"):
                st.markdown(f"**{title}**  \n{text}")
                st.button("Open", key="go_" + icon, icon=f":material/{icon}:", on_click=set_state, kwargs={"nav": value})

    st.markdown("---")
    with st.expander("How the data and model were made"):
        mc1, mc2 = st.columns(2)
        with mc1:
            st.markdown("""
#### 1 · Data & Graph Construction
- **Source:** Google BigQuery Ethereum Public Dataset
- **Nodes:** wallet addresses (EOAs + some contracts)
- **Edges:** directed transaction relationships
- **Period:** two short windows, 15 Aug 2023 and 9 Feb 2026
- **Node features (8):** transaction count, ETH sent, ETH received, average value, counterparties, active days, in-degree, out-degree

#### 2 · GraphSAGE Architecture
- 2-layer SAGE with MEAN aggregation
- Hidden & output dim: **64**
- Activation: ReLU, then L2 normalisation of the final embedding
- **Decoder:** learned and directed (pair match + sender + receiver)
""")
        with mc2:
            st.markdown("""
#### 3 · Training
- Split: 70 / 15 / 15 train / val / test, made before computing features
- Cross-fitting: supervised edges never feed their own features
- Loss: Binary Cross-Entropy
- Optimiser: Adam, lr = 0.01, epochs = 100
- Negative sampling: dynamic (random negatives)

#### 4 · Anomaly Detection
- **Algorithm:** Isolation Forest (unsupervised)
- **Input:** 64-dim GNN node embeddings
- **Output:** anomaly score → normalised 0–100 risk scale
- **Thresholds:** Low < 35 · Medium 35–60 · High 60–80 · Critical ≥ 80
""")


# ═══════════════════════════════════════════════
# GRAPH ANALYTICS
# ═══════════════════════════════════════════════
elif "📊 Graph Analytics" in section:


    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("#### Network")
        st.metric("Nodes (Wallets)",   f"{embeddings.shape[0]:,}",
                  help="Total unique wallet addresses in GNN graph. |V| in graph notation.")
        st.metric("Edges (Txs)",        f"{stats['total_transactions']:,}",
                  help="Directed transaction edges |E|. Each edge (u→v) means wallet u sent ≥1 tx to v.")
        density = stats['total_transactions'] / (embeddings.shape[0] * (embeddings.shape[0]-1))
        st.metric("Graph Density",      f"{density:.2e}",
                  help=f"ρ = |E| / (|V|·(|V|−1)) = {stats['total_transactions']:,} / ({embeddings.shape[0]:,}·{embeddings.shape[0]-1:,}). "
                       "Ethereum transaction graphs are extremely sparse — most wallets interact with only a tiny fraction of others.")
        st.metric("Active Nodes",       f"{stats['active_nodes']:,}",
                  help="Wallets with at least one outgoing or incoming transaction — nodes with degree ≥ 1.")
    with c2:
        st.markdown("#### Degree")
        st.metric("Avg Out-Degree",     f"{stats['avg_out_degree']:.2f}",
                  help="Mean d⁺(v) = |{(v,u) ∈ E}| averaged over unique senders. "
                       "Dominated by the heavy tail of hub wallets (exchanges, protocols).")
        st.metric("Avg In-Degree",      f"{stats['avg_in_degree']:.2f}",
                  help="Mean d⁻(v) = |{(u,v) ∈ E}| averaged over unique receivers.")
        st.metric("Max Out-Degree",     f"{stats['max_out_degree']:,}",
                  help=f"Hub wallet #{stats['top_sender_id']} sent {stats['max_out_degree']:,} transactions — "
                       "a Barabási–Albert power-law hub node.")
        st.metric("Max In-Degree",      f"{stats['max_in_degree']:,}",
                  help=f"Hub wallet #{stats['top_receiver_id']} received {stats['max_in_degree']:,} transactions. "
                       "Likely an exchange hot-wallet or DEX contract.")
    with c3:
        st.markdown("#### Nodes")
        st.metric("Unique Senders",     f"{stats['unique_senders']:,}",
                  help="Wallets with d⁺(v) ≥ 1 — wallets that initiated at least one outgoing transaction.")
        st.metric("Unique Receivers",   f"{stats['unique_receivers']:,}",
                  help="Wallets with d⁻(v) ≥ 1 — wallets that received at least one incoming transaction.")
        st.metric("Embedding Dims",     f"{embeddings.shape[1]}",
                  help=f"GraphSAGE output dimensionality. "
                       f"Each wallet is represented as z_v ∈ ℝ^{embeddings.shape[1]}. "
                       "Higher dims → more expressive but more compute.")
        st.metric("Median Out-Degree",  f"{stats['median_out_degree']:.0f}",
                  help="50th percentile of d⁺(v). Typically 1 — most wallets on Ethereum send exactly 1 transaction.")
    with c4:
        st.markdown("#### Power-Law")
        st.metric("Single-Tx Wallets",  f"{stats['single_tx_pct']:.1f}%",
                  help=f"{stats['single_tx_senders']:,} wallets sent exactly 1 transaction. "
                       "Characteristic of scale-free networks: P(k) ∝ k^(−γ) — Barabási–Albert model.")
        st.metric("Hub Senders (>10)",  f"{stats['hub_senders']:,}",
                  help="Wallets with d⁺(v) > 10 — the 'rich get richer' tail of the power-law distribution. "
                       "Often exchanges, MEV bots, or DeFi protocols.")
        st.metric("Hub Receivers (>10)",f"{stats['hub_receivers']:,}",
                  help="Wallets with d⁻(v) > 10. "
                       "High in-degree can signal aggregation behaviour (e.g. Uniswap pools).")
        st.metric("Top Sender ID",      f"#{stats['top_sender_id']}",
                  help=f"Wallet with maximum out-degree = {stats['max_out_degree']:,}. "
                       "This is the most active sender in the entire training dataset.")

    st.markdown("---")
    st.markdown("### How busy wallets are")
    fig_out, fig_in = plot_degree_distributions(edges, dark=st.session_state.dark_mode)
    col1, col2 = st.columns(2)
    with col1: chart(fig_out, width='stretch')
    with col2: chart(fig_in,  width='stretch')

    # Hub wallets table
    with st.expander("Top Hub Wallets"):
        out_deg_series = edges.groupby("from_id").size().nlargest(10).reset_index()
        out_deg_series.columns = ["Wallet ID", "Out-Degree"]
        in_deg_series  = edges.groupby("to_id").size().nlargest(10).reset_index()
        in_deg_series.columns  = ["Wallet ID", "In-Degree"]
        try:
            out_deg_series["Address"] = out_deg_series["Wallet ID"].apply(
                lambda i: le.inverse_transform([i])[0])
            in_deg_series["Address"]  = in_deg_series["Wallet ID"].apply(
                lambda i: le.inverse_transform([i])[0])
        except Exception:
            pass
        out_deg_series["Unusual"] = out_deg_series["Wallet ID"].apply(
            lambda i: "Flagged" if i in FRAUD_IDS else "No")
        in_deg_series["Unusual"]  = in_deg_series["Wallet ID"].apply(
            lambda i: "Flagged" if i in FRAUD_IDS else "No")
        hc1, hc2 = st.columns(2)
        with hc1:
            st.markdown("**Top Senders (Out-Degree)**")
            st.dataframe(out_deg_series, width='stretch', hide_index=True,
                         column_config={"Address": st.column_config.TextColumn("Address", width="large"),
                                        "Out-Degree": st.column_config.NumberColumn("Out-Degree", format="%d")})
        with hc2:
            st.markdown("**Top Receivers (In-Degree)**")
            st.dataframe(in_deg_series, width='stretch', hide_index=True,
                         column_config={"Address": st.column_config.TextColumn("Address", width="large"),
                                        "In-Degree": st.column_config.NumberColumn("In-Degree", format="%d")})

    st.markdown("---")
    st.markdown("### Transaction Explorer")
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1: search_wallet = st.text_input("Filter by Wallet ID (numeric)", "")
    with col2: num_rows = st.selectbox("Rows", [10, 25, 50, 100], index=0)
    with col3: sort_col = st.selectbox("Sort by", edges.columns.tolist(), index=0)

    display_edges = edges.sort_values(sort_col)
    if search_wallet:
        try:
            wid = int(search_wallet)
            display_edges = display_edges[
                (display_edges["from_id"] == wid) | (display_edges["to_id"] == wid)]
            st.info(f"Found **{len(display_edges):,}** transactions for wallet `{wid}`")
        except ValueError:
            st.error("Enter a numeric wallet ID.")
    show = display_edges.head(num_rows).copy()
    try:
        show["from_address"] = le.inverse_transform(show["from_id"].astype(int))
        show["to_address"]   = le.inverse_transform(show["to_id"].astype(int))
    except Exception: pass
    st.dataframe(show, width='stretch',
                 column_config={
                     "from_address": st.column_config.TextColumn("From Address", width="large"),
                     "to_address":   st.column_config.TextColumn("To Address",   width="large"),
                 })


# ═══════════════════════════════════════════════
# LINK PREDICTION
# ═══════════════════════════════════════════════
elif "🔮 Link Prediction" in section:


    if st.session_state.search_history:
        history_html = " ".join(
            f'<span class="history-pill" title="{a}">{a[:10]}…{a[-6:]}</span>'
            for a in st.session_state.search_history[-6:])
        st.markdown("**Recent lookups:** " + history_html, unsafe_allow_html=True)
        st.markdown("")

    examples = landing_data(embeddings, edges, fraud_df, le.classes_, DECODER)["examples"]
    first = examples[0]["ways"][0]
    st.session_state.setdefault("link_from", first["from"])
    st.session_state.setdefault("link_to", first["to"])

    tab1, tab2 = st.tabs(["One pair", "Random pairs"])

    with tab1:
        for col, ex in zip(st.columns(len(examples) + 1), examples + [None]):
            if ex:
                col.button(ex["name"], width="stretch", on_click=set_state,
                           kwargs={"link_from": ex["ways"][0]["from"], "link_to": ex["ways"][0]["to"]})
            else:
                col.button("Swap direction", icon=":material/swap_horiz:", width="stretch", on_click=set_state,
                           kwargs={"link_from": st.session_state.link_to, "link_to": st.session_state.link_from})
        ready = True
        for col, key, label in zip(st.columns(2), ("link_from", "link_to"), ("Sender", "Receiver")):
            with col:
                addr = st.text_input(f"{label} address", key=key, placeholder="0x followed by 40 characters").strip()
                if not is_valid_eth_address(addr):
                    ready = False
                    st.error("Enter a full address: 0x and 40 characters.")
                elif addr not in WALLET_SET:
                    ready = False
                    st.error("This wallet is not in the dataset. Pick an example above, or look it up in Live explorer.")
        wallet_a, wallet_b = st.session_state.link_from.strip(), st.session_state.link_to.strip()
        if ready and wallet_a == wallet_b:
            ready = False
            st.error("Sender and receiver must be different wallets.")

        if ready:
            id_a = int(le.transform([wallet_a])[0])
            id_b = int(le.transform([wallet_b])[0])
            prob = compute_link_probability(embeddings[id_a], embeddings[id_b], DECODER)
            for addr in [wallet_a, wallet_b]:
                if addr not in st.session_state.search_history:
                    st.session_state.search_history.append(addr)
            link_meter(prob, wallet_a, wallet_b)

            # Decoder signal breakdown chart
            st.markdown("### Why it scores this way")
            chart(
                plot_decoder_signals(embeddings[id_a], embeddings[id_b], DECODER,
                                     dark=st.session_state.dark_mode),
                width='stretch')

            with st.container(key="card-wallets"):
                dc1, dc2 = st.columns(2)
                with dc1:
                    st.markdown("**Sender**")
                    sent = edges[edges["from_id"] == id_a]
                    st.write(f"- Transactions sent: **{len(sent)}**")
                    st.write(f"- Unique receivers: **{sent['to_id'].nunique()}**")
                    st.write(f"- Anomaly flag: {'flagged as unusual' if id_a in FRAUD_IDS else 'not flagged'}")
                with dc2:
                    st.markdown("**Receiver**")
                    recv = edges[edges["to_id"] == id_b]
                    st.write(f"- Transactions received: **{len(recv)}**")
                    st.write(f"- Unique senders: **{recv['from_id'].nunique()}**")
                    st.write(f"- Anomaly flag: {'flagged as unusual' if id_b in FRAUD_IDS else 'not flagged'}")
                existing = edges[(edges["from_id"] == id_a) & (edges["to_id"] == id_b)]
                if len(existing) > 0:
                    st.info(f"The data holds **{len(existing)} earlier {'transfer' if len(existing) == 1 else 'transfers'}** in this direction.")
                else:
                    st.info("The data holds no transfer in this direction.")
            st.download_button("Export Result", pd.DataFrame([{
                "Sender": wallet_a, "Receiver": wallet_b,
                "Probability": round(prob, 6),
                "Likelihood": likelihood(prob),
                "Timestamp": datetime.now().isoformat(),
            }]).to_csv(index=False), file_name="link_prediction.csv", mime="text/csv")

    with tab2:
        num_pred = st.slider("Number of predictions", 5, 30, 10,
                              help="How many random wallet pairs to score. "
                                   "Each pair runs the trained decoder: P(u→v) = σ(match + sender + receiver). "
                                   "Most random pairs should score low. "
                                   "Results sorted by probability descending.")
        draw = st.session_state.setdefault("draw", 0)
        st.button("Draw new pairs", icon=":material/casino:", on_click=set_state, kwargs={"draw": draw + 1})
        rng, rows = np.random.default_rng(draw), []
        for _ in range(num_pred):
            ia, ib = rng.choice(embeddings.shape[0], 2, replace=False)
            prob = compute_link_probability(embeddings[ia], embeddings[ib], DECODER)
            rows.append({
                "Sender": le.classes_[ia], "Receiver": le.classes_[ib],
                "Probability": round(prob, 4), "Plausibility": likelihood(prob),
                "Sender flagged": bool(ia in FRAUD_IDS), "Receiver flagged": bool(ib in FRAUD_IDS),
            })
        df_pred = pd.DataFrame(rows).sort_values("Probability", ascending=False)
        st.dataframe(df_pred, width='stretch', height=400,
                     column_config={
                         "Sender":      st.column_config.TextColumn("Sender",   width="large"),
                         "Receiver":    st.column_config.TextColumn("Receiver", width="large"),
                         "Probability": st.column_config.ProgressColumn("Score", min_value=0, max_value=1, format="%.3f"),
                     })
        st.download_button("Export CSV", df_pred.to_csv(index=False),
                           file_name="random_predictions.csv", mime="text/csv")


# ═══════════════════════════════════════════════
# FRAUD DETECTION
# ═══════════════════════════════════════════════
elif "🚨 Anomaly Detection" in section:


    critical_count = len(fraud_df[fraud_df["risk_level"] == "Critical"])
    high_count     = len(fraud_df[fraud_df["risk_level"] == "High"])
    med_count      = len(fraud_df[fraud_df["risk_level"] == "Medium"])
    low_count      = len(fraud_df[fraud_df["risk_level"] == "Low"])
    _total_wallets = embeddings.shape[0]
    _flagged_pct   = round(len(fraud_df) / _total_wallets * 100, 2)
    _avg_score     = round(float(fraud_df["risk_score"].mean()), 1)
    _max_score     = round(float(fraud_df["risk_score"].max()), 1)
    _top_fraud_id  = int(fraud_df.sort_values("risk_score", ascending=False).iloc[0]["wallet_id"])

    for col, lv, count, band, tip in zip(
            st.columns(4), LEVELS, (critical_count, high_count, med_count, low_count),
            ("80 to 100", "60 to 79", "35 to 59", "0 to 34"),
            ("Isolated after very few cuts. Look at these first.", "Clearly far from the main group of wallets.",
             "Somewhat unlike the rest.", "Flagged, but close to the ordinary wallets.")):
        with col.container(key=f"tier-{lv.lower()}"):
            st.metric(lv, f"{count:,}", delta=f"score {band}", delta_color="off", delta_arrow="off", help=tip)

    st.markdown("---")
    col1, col2 = st.columns([3, 2])
    with col1:
        chart(
            plot_fraud_distribution(fraud_df, dark=st.session_state.dark_mode),
            width='stretch')
    with col2:
        counts = [critical_count, high_count, med_count, low_count]
        fig_pie = go.Figure(go.Bar(x=counts, y=LEVELS[:4], orientation="h", marker=dict(color=[RISK[lv] for lv in LEVELS[:4]], cornerradius=4),
                                   text=[f"{n:,}" for n in counts], textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y}: %{x:,} wallets<extra></extra>"))
        fig_pie.update_layout(template=p["plotly"], height=340, title="Wallets per level", margin=dict(t=50, b=30, l=10, r=50),
                              yaxis=dict(autorange="reversed", showgrid=False), xaxis_title="Wallets")
        chart(fig_pie, width='stretch')

    st.markdown("---")
    st.markdown("### Flagged wallets")
    fc1, fc2, fc3 = st.columns([2, 1, 1])
    with fc1: filter_risk = st.selectbox("Filter risk level", ["All","Critical","High","Medium","Low"])
    with fc2: min_score   = st.slider("Min risk score", 0, 100, 0)
    with fc3: max_rows    = st.selectbox("Rows", [25, 50, 100, 200], index=0)

    filtered = fraud_df[fraud_df["risk_score"] >= min_score]
    if filter_risk != "All":
        filtered = filtered[filtered["risk_level"] == filter_risk]
    filtered = filtered.sort_values("risk_score", ascending=False).head(max_rows)

    _disp_filtered = filtered.copy()
    show_cols = {"wallet_id": "Wallet ID", "risk_score": "Risk Score",
                 "risk_level": "Risk Level", "fraud_score": "IF Score (raw)"}
    if "wallet_address" in _disp_filtered.columns:
        show_cols = {"wallet_address": "Wallet Address", **show_cols}
    disp = _disp_filtered[[c for c in show_cols if c in _disp_filtered.columns]].rename(columns=show_cols)
    st.dataframe(disp, width='stretch', height=400,
                 column_config={
                     "Wallet Address": st.column_config.TextColumn("Wallet Address", width="large"),
                     "Risk Score":     st.column_config.ProgressColumn("Risk Score", min_value=0, max_value=100,
                                                                        format="%.1f"),
                     "Risk Level":     st.column_config.TextColumn("Risk Level",  width="medium"),
                     "IF Score (raw)": st.column_config.NumberColumn("IF Score (raw)",
                                                                      format="%.5f",
                                                                      help="Raw Isolation Forest anomaly score — "
                                                                           "more negative = more anomalous. "
                                                                           "Rescaled to 0–100 for Risk Score."),
                 })
    sc1, sc2 = st.columns([1, 3])
    with sc1:
        st.download_button("Export table", disp.to_csv(index=False),
                           file_name="flagged_wallets.csv", mime="text/csv",
                           width='stretch')
    with sc2:
        st.markdown(
            f'<p style="color:{p["text_muted"]};font-size:0.78rem;padding-top:0.6rem;">'
            f'Risk Score bar = 0–100 · IF Score (raw) is the Isolation Forest anomaly score '
            f'(all values are negative; more negative → more anomalous → higher Risk Score)</p>',
            unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Look into one wallet")
    st.session_state.setdefault("inv_wallet_id", _top_fraud_id)
    ic1, ic2, ic3 = st.columns([3, 1, 1], vertical_alignment="bottom")
    ic1.number_input("Wallet ID", min_value=0, max_value=int(embeddings.shape[0] - 1), key="inv_wallet_id",
                     help=f"Wallet {_top_fraud_id} has the highest score.")
    ic2.button("Most unusual", width="stretch", on_click=set_state, kwargs={"inv_wallet_id": _top_fraud_id})
    ic3.button("Random wallet", width="stretch", key="fraud_rand", on_click=random_wallet, args=("inv_wallet_id",))

    wid = int(st.session_state.inv_wallet_id)
    try:   addr = le.inverse_transform([wid])[0]
    except Exception: addr = None

    info     = fraud_df[fraud_df["wallet_id"] == wid]
    sent_txs = edges[edges["from_id"] == wid]
    recv_txs = edges[edges["to_id"]   == wid]
    all_cp   = set(sent_txs["to_id"].tolist()) | set(recv_txs["from_id"].tolist())
    flagged_cp = all_cp & FRAUD_IDS
    fraud_pct  = round(len(flagged_cp) / max(len(all_cp), 1) * 100, 1)
    tx_ratio   = len(sent_txs) / max(len(recv_txs), 1)
    is_flagged = len(info) > 0
    rs = float(info.iloc[0]["risk_score"]) if is_flagged else 0.0
    rl = info.iloc[0]["risk_level"]         if is_flagged else "Clean"
    raw_if = float(info.iloc[0]["fraud_score"]) if is_flagged else None

    st.markdown("---")
    if addr:
        st.markdown(f'<span class="wallet-address-full">{addr}</span>', unsafe_allow_html=True)

    badge_color = RISK[rl]
    if is_flagged:
        rank = int((fraud_df["risk_score"] > rs).sum() + 1)
        risk_banner(rl, f"Score {rs:.1f} of 100. Number {rank} of {len(fraud_df):,} flagged wallets.", badge_color)
    else:
        risk_banner("Clean", "Not flagged. This wallet looks like most others.", badge_color)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Wallet ID",   f"#{wid:,}",
              help=f"Integer ID assigned by LabelEncoder. Corresponds to row {wid} in the "
                   f"{embeddings.shape[0]:,}×{embeddings.shape[1]} embedding matrix.")
    m2.metric("Txs Sent",    f"{len(sent_txs):,}",
              help=f"Out-degree d⁺({wid}) = {len(sent_txs):,}. "
                   "Number of transactions where this wallet is the sender (from_id).")
    m3.metric("Txs Received",f"{len(recv_txs):,}",
              help=f"In-degree d⁻({wid}) = {len(recv_txs):,}. "
                   "Number of transactions where this wallet is the receiver (to_id).")
    m4.metric("Counterparties", f"{len(all_cp):,}",
              help=f"|N({wid})| = {len(all_cp):,} unique wallets in 1-hop neighbourhood. "
                   "Combined senders + receivers (undirected adjacency).")
    m5.metric("Exposure", f"{fraud_pct}%",
              delta="High" if fraud_pct > 30 else ("Moderate" if fraud_pct > 10 else "Low"),
              delta_color="off", delta_arrow="off",
              help=f"Exposure = {len(flagged_cp)} / {max(len(all_cp),1)} × 100 = {fraud_pct}%. "
                   "Fraction of direct counterparties flagged by Isolation Forest. "
                   "High exposure = wallet transacts frequently with anomalous wallets.")

    t_risk, t_txn, t_net, t_emb = st.tabs(
        ["Risk Profile", "Transactions", "Network Context", "Embedding"])

    with t_risk:
        rc1, rc2 = st.columns(2)
        with rc1:
            st.markdown("#### Risk Breakdown")
            if is_flagged:
                _rank = int((fraud_df["risk_score"] > rs).sum() + 1)
                st.markdown(f"""<div style="margin:0.5rem 0 1rem;">
                    <div style="display:flex;justify-content:space-between;font-size:0.78rem;color:{p['text_muted']};margin-bottom:4px;">
                        <span>Risk Score</span><b style="color:{p['text']};">{rs:.1f}/100</b></div>
                    <div class="risk-bar-track">
                        <div class="risk-bar-fill" style="--bar-w:{rs}%;background:{badge_color};"></div>
                    </div>
                    <div style="font-size:0.72rem;color:{p['text_muted']};margin-top:4px;">
                        Rank #{_rank} of {len(fraud_df):,} flagged wallets
                    </div></div>""", unsafe_allow_html=True)
                st.metric("IF Score (raw)", f"{raw_if:.5f}" if raw_if else "N/A",
                          help="Raw Isolation Forest anomaly score s(x,n). "
                               "More negative = shorter average isolation path = more anomalous. "
                               f"Normalised to Risk Score via: ({fraud_df['fraud_score'].max():.5f} − raw) / "
                               f"({fraud_df['fraud_score'].max():.5f} − {fraud_df['fraud_score'].min():.5f}) × 100")
                st.metric("Rank (most anomalous)", f"#{_rank} of {len(fraud_df):,}",
                          help=f"{_rank - 1} wallets have a higher risk score than this one. "
                               "Rank 1 = highest risk score in the entire flagged wallet set.")
            else:
                st.success("Not flagged by the Isolation Forest model.")
                st.markdown(f'<p style="font-size:0.78rem;color:{p["text_muted"]};">'
                            f'Isolation Forest path length E[h(x)] ≈ c(n) — indistinguishable from '
                            f'normal wallets in 64-dim embedding space.</p>', unsafe_allow_html=True)
        with rc2:
            st.markdown("#### Behavioural Signals")
            for icon, label, detail in [
                (("🚩" if tx_ratio > 5 else "✅"), ("High send ratio" if tx_ratio > 5 else "Balanced send/receive"),
                 f"{tx_ratio:.1f}x outgoing" if tx_ratio > 5 else f"Ratio: {tx_ratio:.2f}"),
                (("🚩" if fraud_pct > 30 else "⚠️" if fraud_pct > 10 else "✅"),
                 "Exposure to flagged wallets",
                 f"{fraud_pct}% of counterparties flagged"),
            ]:
                col_border = p["danger"] if icon == "🚩" else p["warning"] if icon == "⚠️" else p["success"]
                st.markdown(f"""<div style="background:{p['card']};border-radius:8px;
                    padding:0.5rem 0.8rem;margin:4px 0;border-left:3px solid {col_border};">
                    <span style="font-size:0.85rem;font-weight:600;">{label}</span><br>
                    <span style="font-size:0.76rem;color:{p['text_muted']};">{detail}</span></div>""",
                    unsafe_allow_html=True)

    with t_txn:
        tc1, tc2 = st.columns(2)
        with tc1:
            st.markdown(f"#### Sent ({len(sent_txs):,})")
            if len(sent_txs) > 0:
                sd = sent_txs.copy()
                try: sd["to_address"] = le.inverse_transform(sd["to_id"].astype(int))
                except Exception: pass
                sd["fraud"] = sd["to_id"].apply(lambda x: "Flagged" if x in FRAUD_IDS else "No")
                st.dataframe(sd, width='stretch', height=280,
                             column_config={"to_address": st.column_config.TextColumn("To Address", width="large"),
                                            "fraud": st.column_config.TextColumn("Flag", width="small")})
            else:
                st.info("No outgoing transactions.")
        with tc2:
            st.markdown(f"#### Received ({len(recv_txs):,})")
            if len(recv_txs) > 0:
                rd = recv_txs.copy()
                try: rd["from_address"] = le.inverse_transform(rd["from_id"].astype(int))
                except Exception: pass
                rd["fraud"] = rd["from_id"].apply(lambda x: "Flagged" if x in FRAUD_IDS else "No")
                st.dataframe(rd, width='stretch', height=280,
                             column_config={"from_address": st.column_config.TextColumn("From Address", width="large"),
                                            "fraud": st.column_config.TextColumn("Flag", width="small")})
            else:
                st.info("No incoming transactions.")

    with t_net:
        nc1, nc2 = st.columns([2, 1])
        with nc1:
            st.markdown("#### Flagged Counterparties")
            if flagged_cp:
                fp_rows = []
                for fid in flagged_cp:
                    fi = fraud_df[fraud_df["wallet_id"] == fid]
                    try:    fa = le.inverse_transform([int(fid)])[0]
                    except Exception: fa = f"ID {fid}"
                    dirs = []
                    if fid in set(sent_txs["to_id"]):   dirs.append("Sent To")
                    if fid in set(recv_txs["from_id"]): dirs.append("Received From")
                    fp_rows.append({"Address": fa, "ID": int(fid),
                                    "Risk Level": fi.iloc[0]["risk_level"] if len(fi) > 0 else "?",
                                    "Risk Score": round(float(fi.iloc[0]["risk_score"]), 1) if len(fi) > 0 else 0,
                                    "Relationship": " & ".join(dirs)})
                st.dataframe(pd.DataFrame(fp_rows).sort_values("Risk Score", ascending=False),
                             width='stretch', height=260,
                             column_config={"Address": st.column_config.TextColumn("Address", width="large"),
                                            "Risk Score": st.column_config.NumberColumn("Score", format="%.1f")})
            else:
                st.success("No flagged wallets among direct counterparties.")
        with nc2:
            st.metric("Total Counterparties", f"{len(all_cp):,}",
                      help=f"|N({wid})| = {len(all_cp):,} — size of the 1-hop neighbourhood "
                           "in the directed transaction graph. Includes both senders and receivers.")
            st.metric("Flagged Counterparties", f"{len(flagged_cp):,}",
                      help=f"{len(flagged_cp):,} of {len(all_cp):,} counterparties have "
                           "fraud_label = −1 (Isolation Forest). "
                           f"Exposure = {round(len(flagged_cp)/max(len(all_cp),1)*100,1)}%.")
            st.metric("Unique Receivers", f"{sent_txs['to_id'].nunique():,}",
                      help="Distinct wallet IDs in the 'to_id' column of outgoing transactions. "
                           "Multiple transactions may share the same receiver.")
            st.metric("Unique Senders",   f"{recv_txs['from_id'].nunique():,}",
                      help="Distinct wallet IDs in the 'from_id' column of incoming transactions. "
                           "Multiple transactions may share the same sender.")

    with t_emb:
        emb = embeddings[wid]
        ec1, ec2 = st.columns(2)
        with ec1:
            st.markdown("#### Embedding Statistics")
            st.metric("Dimensions", len(emb),
                      help=f"h_{wid} ∈ ℝ^{len(emb)} — the GNN's learned representation of this wallet. "
                           "Each dimension encodes a different latent feature of transaction behaviour.")
            st.metric("L2 Norm",    f"{float(np.linalg.norm(emb)):.4f}",
                      help=f"‖h‖₂ = √(Σᵢ hᵢ²) = {float(np.linalg.norm(emb)):.4f}. "
                           "The final embedding is L2-normalised, so the norm is 1.")
            st.metric("Mean",       f"{float(np.mean(emb)):.4f}",
                      help=f"μ = (1/{len(emb)}) Σᵢ hᵢ = {float(np.mean(emb)):.4f}. "
                           "Mean activation across all embedding dimensions. "
                           "Positive mean = overall positive bias in latent space.")
            st.metric("Std Dev",    f"{float(np.std(emb)):.4f}",
                      help=f"σ = √((1/{len(emb)}) Σᵢ (hᵢ − μ)²) = {float(np.std(emb)):.4f}. "
                           "Spread of values across dimensions. Higher std = more varied feature activations.")
            st.markdown("#### Top 5 Similar Wallets (cosine)")
            top_ids, sims = find_top_k_similar(emb, embeddings, k=6)
            sim_rows = []
            for sid, sim in zip(top_ids, sims):
                if sid == wid: continue
                fi = fraud_df[fraud_df["wallet_id"] == sid]
                try:    sa = le.inverse_transform([int(sid)])[0]
                except Exception: sa = f"ID {sid}"
                sim_rows.append({"Address": sa, "ID": int(sid),
                                 "Cosine Sim": round(float(sim), 4),
                                 "Risk": fi.iloc[0]["risk_level"] if len(fi) > 0 else "Clean"})
            if sim_rows:
                st.dataframe(pd.DataFrame(sim_rows).head(5), width='stretch',
                             column_config={"Address": st.column_config.TextColumn("Address", width="large"),
                                            "Cosine Sim": st.column_config.NumberColumn("Cosine", format="%.4f")},
                             hide_index=True)
        with ec2:
            st.markdown("#### Embedding Heatmap (8×8)")
            fig_emb = go.Figure(go.Heatmap(z=emb[:64].reshape(8, 8),
                                           colorscale=p["diverging"], zmid=0, showscale=True))
            fig_emb.update_layout(template=p["plotly"], height=300,
                                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                  margin=dict(t=10, b=10, l=10, r=10),
                                  xaxis=dict(showticklabels=False),
                                  yaxis=dict(showticklabels=False))
            chart(fig_emb, width='stretch')

    st.download_button("Export Investigation Report",
        pd.DataFrame([{"wallet_id": wid, "address": addr or "N/A", "is_flagged": is_flagged,
                       "risk_level": rl, "risk_score": rs, "raw_if_score": raw_if,
                       "txs_sent": len(sent_txs), "txs_received": len(recv_txs),
                       "flagged_counterparties": len(flagged_cp), "fraud_exposure_pct": fraud_pct}]).to_csv(index=False),
        file_name=f"investigation_{wid}.csv", mime="text/csv", width='stretch')


# ═══════════════════════════════════════════════
# MODEL PERFORMANCE
# ═══════════════════════════════════════════════
elif "📈 Model Performance" in section:

    # ── headline KPI banner ──────────────────────────────────────────────────
    _best_idx   = int(np.argmin(loss_history)) if loss_history is not None else 0
    _init_loss  = float(loss_history[0])        if loss_history is not None else 0
    _best_loss  = float(loss_history[_best_idx]) if loss_history is not None else 0
    _final_loss = float(loss_history[-1])        if loss_history is not None else 0
    _reduction  = (_init_loss - _final_loss) / _init_loss * 100 if _init_loss else 0
    _n_epochs   = len(loss_history)              if loss_history is not None else 0


    hk1, hk2, hk3, hk4, hk5 = st.columns(5)
    hk1.metric("ROC-AUC",       f"{roc_auc_val:.4f}" if roc_auc_val else "N/A",
               delta="held-out edges",
               delta_color="off", delta_arrow="off",
               help="AUC = ∫₀¹ TPR(t) dt  —  Area Under the ROC Curve. "
                    "Link-prediction metric (real vs random wallet pairs), not a fraud metric. "
                    "0.5 = random classifier baseline. "
                    "Measured on held-out edges of a random 70/15/15 split.")
    hk2.metric("Best Loss",     f"{_best_loss:.4f}",
               delta=f"epoch {_best_idx+1}/{_n_epochs}", delta_color="off", delta_arrow="off",
               help=f"Minimum Binary Cross-Entropy loss: L = −Σ[y·log(ŷ) + (1−y)·log(1−ŷ)]. "
                    f"Achieved at epoch {_best_idx+1} of {_n_epochs}. "
                    "The served checkpoint is chosen by validation ROC-AUC, not by this loss.")
    hk3.metric("Final Loss",    f"{_final_loss:.4f}",
               help=f"BCE training loss at epoch {_n_epochs} (final epoch). "
                    "Slightly higher than best if model overfit in later epochs — "
                    "typical in link prediction with dynamic negative sampling.")
    hk4.metric("Loss Reduction",f"{_reduction:.1f}%",
               help=f"(L_initial − L_final) / L_initial × 100% = "
                    f"({_init_loss:.4f} − {_final_loss:.4f}) / {_init_loss:.4f} × 100. "
                    "Measures total training progress. Higher = better convergence.")
    hk5.metric("Flagged Wallets",f"{len(fraud_df):,}",
               delta=f"{len(fraud_df)/embeddings.shape[0]*100:.2f}% of network",
               delta_color="off", delta_arrow="off",
               help="Wallets where Isolation Forest anomaly score s(x,n) = 2^(−E[h(x)]/c(n)) "
                    "indicated anomalous embedding. "
                    "The share is fixed at 2% by the contamination setting, so the count is a choice, not a finding.")
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Training Loss")
        if loss_history is not None:
            chart(plot_loss_curve(loss_history, dark=st.session_state.dark_mode),
                            width='stretch')
            with st.expander("Loss Statistics", expanded=False):
                lc1, lc2, lc3 = st.columns(3)
                lc1.metric("Initial Loss",   f"{_init_loss:.4f}")
                lc2.metric("Best Loss",      f"{_best_loss:.4f}",
                           delta=f"epoch {_best_idx+1}", delta_color="off", delta_arrow="off")
                lc3.metric("Final Loss",     f"{_final_loss:.4f}")
                lc4, lc5, lc6 = st.columns(3)
                lc4.metric("Loss Reduction", f"{_reduction:.1f}%",
                           help=f"{_init_loss:.4f} → {_final_loss:.4f}")
                lc5.metric("Best Epoch",     f"{_best_idx+1} / {_n_epochs}",
                           help="Epoch with the lowest training loss")
                lc6.metric("Convergence",
                           "Yes ✅" if _final_loss < _best_loss * 3 else "Partial ⚠️",
                           help="Final loss within 3× of best — model did not diverge")
                st.markdown(
                    f'<p style="font-size:0.79rem;color:{p["text_muted"]};margin-top:0.4rem;">'
                    f'GraphSAGE trained for {_n_epochs} epochs using link-prediction loss '
                    f'(learned directed decoder). Loss went from <b>{_init_loss:.4f}</b> to '
                    f'<b>{_final_loss:.4f}</b>; the lowest value was <b>{_best_loss:.4f}</b> '
                    f'at epoch {_best_idx+1}.</p>',
                    unsafe_allow_html=True)
        else:
            st.info("Loss history not available. Save `loss_history.npy` during training.")

    with col2:
        st.markdown("### ROC Curve")
        if all(x is not None for x in [fpr, tpr, roc_auc_val]):
            chart(plot_roc_curve(fpr, tpr, roc_auc_val,
                                           dark=st.session_state.dark_mode),
                            width='stretch')
            with st.expander("ROC Statistics", expanded=False):
                rc1, rc2, rc3 = st.columns(3)
                rc1.metric("AUC Score",   f"{roc_auc_val:.4f}",
                           help="1.0 = perfect; 0.5 = random baseline")
                rc2.metric("ROC Points",  f"{len(fpr):,}",
                           help="Number of threshold points sampled for the curve")
                rc3.metric("Classifier",  "GraphSAGE")
                _auc_quality = ("Perfect separation" if roc_auc_val >= 0.99 else
                                "Excellent" if roc_auc_val > 0.9 else
                                "Good" if roc_auc_val > 0.7 else "Poor")
                st.success(_auc_quality) if roc_auc_val > 0.7 else st.error(_auc_quality)
                st.markdown(f"""<p style="font-size:0.79rem;color:{p['text_muted']};margin-top:0.4rem;">
<b>How this is measured:</b> real transactions held out from training are ranked against an equal
number of random wallet pairs. Features and message passing use training edges only. This is a
link-prediction score. There are no fraud labels in the data, so it says nothing about fraud accuracy.</p>""", unsafe_allow_html=True)
        else:
            st.info("ROC data not available. Save `roc_data.npz` after evaluation.")

    st.markdown("---")
    st.markdown("### Compared with other methods")
    _names = {
        "enhanced": "GraphSAGE (this app)", "feature_gbdt": "Same features, no graph", "gat": "GAT", "gcn": "GCN",
        "degree_baseline": "Degree baseline", "node2vec_mlp": "node2vec + MLP",
        "adamic_adar": "Adamic-Adar", "common_neighbors": "Common Neighbors",
    }
    st.dataframe(pd.DataFrame([{
        "Method": name,
        "Random split":    PAPER["random"][key]["mean"][0],
        "Temporal split":  PAPER["temporal"][key]["mean"][0],
        "Matched pairs":   PAPER["random"][key]["mean"][3],
    } for key, name in _names.items()]), width='stretch', hide_index=True,
        column_config={c: st.column_config.NumberColumn(c, format="%.3f")
                       for c in ("Random split", "Temporal split", "Matched pairs")})
    st.caption(
        f"Test ROC-AUC, mean of {PAPER['seeds']} seeds. 0.5 = guessing. GraphSAGE scores highest on both splits, slightly "
        "ahead of a model that uses the same features without the graph. Matched pairs is a harder test: fake pairs are "
        "built from real senders and receivers. Every method is close to guessing there, so treat link scores as "
        "how active and typical the two wallets are, not as a forecast of who will pay whom.")

    st.markdown("---")
    st.markdown("### Evaluation Summary")

    _crit_count = len(fraud_df[fraud_df["risk_level"] == "Critical"]) if "risk_level" in fraud_df.columns else "—"
    _high_count = len(fraud_df[fraud_df["risk_level"] == "High"])     if "risk_level" in fraud_df.columns else "—"
    _avg_risk   = round(float(fraud_df["risk_score"].mean()), 1)      if "risk_score" in fraud_df.columns else "—"

    _eval_df = pd.DataFrame({
        "Category": [
            "Model","Model","Model","Model","Model",
            "Training","Training","Training","Training","Training",
            "Graph","Graph","Graph",
            "Link prediction","Anomaly","Anomaly","Anomaly","Anomaly",
        ],
        "Metric": [
            "Architecture","GNN Layers","Aggregator","Embedding Dim","Decoder",
            "Total Epochs","Best Epoch","Initial Loss","Best Loss","Loss Reduction",
            "Total Nodes","Total Edges","Graph Density",
            "ROC-AUC (held-out)","Algorithm","Flagged Wallets","Critical Wallets","Avg Risk Score",
        ],
        "Value": [
            "GraphSAGE","2","Mean aggregation","64-dim","Learned, directed",
            str(_n_epochs), f"{_best_idx+1}", f"{_init_loss:.4f}", f"{_best_loss:.4f}",
            f"{_reduction:.1f}%",
            f"{embeddings.shape[0]:,}", f"{len(edges):,}",
            f"{len(edges)/(embeddings.shape[0]*(embeddings.shape[0]-1)):.2e}",
            f"{roc_auc_val:.4f}" if roc_auc_val else "N/A", "Isolation Forest",
            f"{len(fraud_df):,} ({len(fraud_df)/embeddings.shape[0]*100:.2f}%)",
            str(_crit_count), str(_avg_risk),
        ],
    })
    st.dataframe(_eval_df, width='stretch', hide_index=True,
                 column_config={
                     "Category": st.column_config.TextColumn("Category", width="small"),
                     "Metric":   st.column_config.TextColumn("Metric",   width="medium"),
                     "Value":    st.column_config.TextColumn("Value",    width="large"),
                 })


# ═══════════════════════════════════════════════
# ARCHITECTURE & ML  (NEW)
# ═══════════════════════════════════════════════
elif "🏗️ Architecture & ML" in section:

    st.markdown("### Signals moving through the model")
    st.caption("Hover a layer to read what it does. Click one to send a burst of signals from it.")
    st.iframe(
        render_architecture_animation(dark=st.session_state.dark_mode),
        height=430)

    st.markdown("---")
    tab_layers, tab_math, tab_decoder, tab_fraud_ml, tab_config = st.tabs([
        "Layers", "Mathematics", "Decoder Analysis", "Anomaly ML", "Config"])

    with tab_layers:
        st.markdown("#### Layer-by-Layer Breakdown")
        layers_info = [
            ("Input Layer", p["primary"], "8 wallet features",
             "Transaction count, ETH sent, ETH received, average value, counterparties, active days, in-degree and out-degree. Each is log-scaled and standardised.",
             "Shape: [N, 8] — one row per wallet, one column per feature."),
            ("GraphSAGE Layer 1", p["accent"], "64 hidden dims · MEAN aggregation",
             "Each wallet aggregates the embeddings of its neighbours (wallets it has transacted with) using MEAN pooling, then concatenates with its own embedding. A linear layer + ReLU follows.",
             "Operation: h¹_u = σ(W¹ · CONCAT(h⁰_u, MEAN({h⁰_v : v ∈ N(u)})))"),
            ("GraphSAGE Layer 2", p["accent"], "64 hidden dims · MEAN aggregation",
             "Same SAGE operation applied at a deeper level, now aggregating Layer-1 embeddings. After this layer, each wallet has seen the 2-hop neighbourhood of the graph.",
             "Operation: h²_u = σ(W² · CONCAT(h¹_u, MEAN({h¹_v : v ∈ N(u)})))"),
            ("Node Embedding", p["success"], "64-dimensional final representation",
             "The output of Layer 2, L2-normalised. This is the learned representation of each wallet in a 64-dimensional space. Similar wallets will have high cosine similarity.",
             "Shape: [N, 64] — used for both link prediction and anomaly scoring."),
            ("Decoder", p["warning"], "Learned, directed: sender → receiver",
             "Separate sender and receiver projections score how well the pair matches, and two more terms capture how active the sender and the receiver are. All weights are trained with the encoder, so A → B and B → A can score differently.",
             "P(u→v) = σ(match + sender + receiver)"),
        ]
        for name, color, subtitle, desc, formula in layers_info:
            st.markdown(f"""<div class="layer-card">
                <div class="layer-title" style="color:{color};">{name}</div>
                <div style="font-size:0.8rem;color:{p['primary']};font-weight:600;margin:2px 0 6px;">{subtitle}</div>
                <div class="layer-detail">{desc}</div>
                <div class="formula-block" style="margin-top:0.5rem;">{formula}</div>
            </div>""", unsafe_allow_html=True)

    with tab_math:
        st.markdown("#### GraphSAGE Forward Pass")
        st.markdown(f'<p style="color:{p["text_muted"]};font-size:0.84rem;">For each node u at layer k, neighbourhood aggregation then linear projection. Hover the <span class="math-term" style="font-size:0.84rem;">terms<span class="math-popup"><div class="math-popup-title">Notation Guide</div><div class="math-popup-formula">h_u^(k) — embedding of node u at layer k<br>N(u)    — neighbours of u (direct tx counterparties)<br>W^(k)   — trainable weight matrix, layer k<br>σ       — ReLU activation function<br>‖·‖₂   — L2 (Euclidean) norm</div><div class="math-popup-desc">All vectors are 64-dimensional after layer 2. L2 normalisation of the final layer puts each vector on the unit hypersphere in ℝ⁶⁴.</div></span></span> for definitions.</p>', unsafe_allow_html=True)

        for label, formula, tooltip_title, tooltip_formula, tooltip_desc in [
            ("1 · Aggregate neighbourhood",
             "h_N(u)^(k)  =  MEAN( { h_v^(k-1) : v ∈ N(u) } )",
             "MEAN Aggregation", "MEAN({h_v : v∈N(u)}) = (1/|N(u)|) Σ_{v∈N(u)} h_v^(k-1)",
             "Averages all neighbour embeddings. MEAN is the simplest GraphSAGE aggregator — no order dependency, O(|N|) compute."),
            ("2 · Concatenate + project",
             "h_u^(k)  =  σ( W^(k) · CONCAT( h_u^(k-1), h_N(u)^(k) ) )",
             "CONCAT + Linear Projection", "CONCAT(h_u, h_N) ∈ ℝ^(2d) → W^(k) projects to ℝ^d",
             "Concatenation preserves the node's own features alongside neighbour information. W^(k) ∈ ℝ^(d×2d) is learned by backpropagation through BCE loss."),
            ("3 · L2 normalise the final layer",
             "h_u  =  h_u^(2)  /  ‖h_u^(2)‖₂",
             "L2 Normalisation", "h_norm = h / ‖h‖₂   where ‖h‖₂ = √(Σᵢ hᵢ²)",
             "Projects each embedding onto the unit hypersphere. Makes cosine similarity well-defined (dot product = cosine when both vectors are unit-norm)."),
        ]:
            st.markdown(f"""<div style="margin-top:0.9rem;">
<div style="font-size:0.78rem;color:{p['text_muted']};font-weight:600;margin-bottom:4px;">{label}</div>
<div class="formula-block" style="position:relative;">{formula}
  <span class="math-term" style="font-size:0.72rem;margin-left:8px;">?<span class="math-popup">
    <div class="math-popup-title">{tooltip_title}</div>
    <div class="math-popup-formula">{tooltip_formula}</div>
    <div class="math-popup-desc">{tooltip_desc}</div>
  </span></span>
</div></div>""", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("#### Learned Directed Decoder")
        st.markdown(f'<p style="color:{p["text_muted"]};font-size:0.84rem;">Three trained terms add up to the score. Hover each formula for the intuition.</p>', unsafe_allow_html=True)

        decoder_rows = [
            ("1 · Pair Match",
             "match  =  (W_s·h_u + b_s) · (W_r·h_v + b_r)",
             "Sender-Receiver Match", "W_s, W_r ∈ ℝ^(64×64), trained separately",
             "Projects the sender and the receiver differently, then takes a dot product. This is the only term that depends on the specific pair."),
            ("2 · Sender Activity",
             "sender  =  w_s · h_u + c_s",
             "Sender Term", "one learned weight vector and a constant",
             "How likely this wallet is to send at all, whoever the receiver is."),
            ("3 · Receiver Activity",
             "receiver  =  w_r · h_v + c_r",
             "Receiver Term", "one learned weight vector and a constant",
             "How likely this wallet is to receive at all. Popular contracts and exchanges score high here."),
            ("4 · Sum",
             "score  =  match + sender + receiver",
             "Decoder Score", "no hand-set weights",
             "All parts are trained together with the encoder on the link-prediction loss."),
            ("5 · Output Probability",
             "P(link u→v) = σ(score) = 1 / (1 + e^(−score))",
             "Sigmoid Activation", "σ(x) = eˣ / (1 + eˣ) = 1 / (1 + e^(−x))  ∈ (0, 1)",
             "Maps unbounded score to probability in (0,1). Threshold at 0.5 for binary classification: P > 0.5 → predict link exists."),
        ]
        for label, formula, tt_title, tt_formula, tt_desc in decoder_rows:
            st.markdown(f"""<div style="margin-top:0.8rem;">
<div style="font-size:0.78rem;color:{p['text_muted']};font-weight:600;margin-bottom:4px;">{label}</div>
<div class="formula-block" style="position:relative;">{formula}
  <span class="math-term" style="font-size:0.72rem;margin-left:8px;">?<span class="math-popup">
    <div class="math-popup-title">{tt_title}</div>
    <div class="math-popup-formula">{tt_formula}</div>
    <div class="math-popup-desc">{tt_desc}</div>
  </span></span>
</div></div>""", unsafe_allow_html=True)

    with tab_decoder:
        st.markdown("#### Live Decoder Signal Breakdown")
        st.markdown(f'<p style="color:{p["text_muted"]};font-size:0.84rem;">Select two wallets to see exactly how the decoder scores a transfer from wallet A to wallet B.</p>', unsafe_allow_html=True)
        dc1, dc2 = st.columns(2)
        with dc1:
            da_id = st.number_input("Sender A (ID)", min_value=0, max_value=int(embeddings.shape[0]-1), value=0, key="dec_a")
        with dc2:
            db_id = st.number_input("Receiver B (ID)", min_value=0, max_value=int(embeddings.shape[0]-1), value=1, key="dec_b")
        emb_a, emb_b = embeddings[int(da_id)], embeddings[int(db_id)]
        link_meter(compute_link_probability(emb_a, emb_b, DECODER), f"wallet {da_id}", f"wallet {db_id}")
        chart(plot_decoder_signals(emb_a, emb_b, DECODER, dark=st.session_state.dark_mode))

    with tab_fraud_ml:
        st.markdown("#### Isolation Forest — How it Works")
        st.markdown("""
**What it does:** Identifies wallets whose GNN embedding is an *outlier* in the 64-dimensional 
embedding space — i.e., wallets that behave differently from the majority.

**Algorithm:**
1. Build an ensemble of random decision trees (*isolation trees*)
2. For each wallet embedding, measure the **average path length** to isolate it
3. Short path length → easy to isolate → **anomalous**
4. Long path length → hard to isolate → **normal**
""")
        st.markdown('<div class="formula-block">anomaly_score(x) = 2^(−E[h(x)] / c(n))</div>', unsafe_allow_html=True)
        st.markdown("""
where E[h(x)] = average path length across all trees, c(n) = expected path length of Binary Search Tree.

**Risk score normalisation:**
""")
        st.markdown('<div class="formula-block">risk_score = (score_max − raw_score) / (score_max − score_min) × 100</div>', unsafe_allow_html=True)
        st.markdown(f"""
This inverts the scale so higher risk_score = more anomalous.

**Thresholds used in this dashboard:**

| Risk Level | Score Range | Count in Dataset |
|---|---|---|
| Critical | ≥ 80 | {len(fraud_df[fraud_df["risk_level"]=="Critical"]):,} |
| High | 60–79 | {len(fraud_df[fraud_df["risk_level"]=="High"]):,} |
| Medium | 35–59 | {len(fraud_df[fraud_df["risk_level"]=="Medium"]):,} |
| Low | < 35 | {len(fraud_df[fraud_df["risk_level"]=="Low"]):,} |
""")

    with tab_config:
        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown("#### Model Config")
            st.code("""Model          : GraphSAGE
Layers         : 2
Hidden channels: 64
Input features : 8  (log-scaled, standardised)
Output embedding: 64 dimensions
Aggregation    : MEAN
Activation     : ReLU
Normalisation  : L2 on final embedding

Decoder:
  Type              : learned, directed
  Pair match        : (W_s·h_u + b_s)·(W_r·h_v + b_r)
  Activity terms    : sender + receiver
  Output activation : Sigmoid""", language="text")
        with sc2:
            st.markdown("#### Training Config")
            st.code("""Optimiser      : Adam
Learning rate  : 0.01
Loss function  : Binary Cross-Entropy
Epochs         : 100
Train split    : 70%
Val split      : 15%
Test split     : 15%
Negative sampl.: Dynamic (random)
Cross-fitting  : 5 folds

Anomaly detection:
  Algorithm    : Isolation Forest
  n_estimators : 200
  contamination: 0.02
  Input        : 64-dim node embeddings""", language="text")


# ═══════════════════════════════════════════════
# EMBEDDING SPACE  (NEW)
# ═══════════════════════════════════════════════
elif "🧬 Embedding Space" in section:


    ctrl1, ctrl2, ctrl3 = st.columns([2, 1, 1], vertical_alignment="center")
    with ctrl1:
        sample_size = st.slider("Sample size (wallets)", 1000, 6000, 4000, step=500,
                                help="Number of wallets to sample for PCA. Larger samples show more structure "
                                     "but require more compute. PCA complexity is O(n·d²) where d=64 dims.")
    with ctrl2:
        mode_3d = st.toggle("3D View", value=False,
                             help="Switch between 2D (PC1 vs PC2) and 3D (PC1, PC2, PC3) scatter. "
                                  "3D captures more variance but is harder to read.")
    with ctrl3:
        hl_id = st.number_input("Highlight wallet ID", min_value=-1,
                                max_value=int(embeddings.shape[0]-1), value=-1,
                                help="-1 = no highlight. Enter any wallet ID to mark it as a star on the scatter plot.")
    coords, sampled_ids, var_ratio = _pca_coords(embeddings, sample_size, 3)

    if coords is not None:
        # Main PCA scatter
        fig_pca = plot_pca_embeddings(
            coords, sampled_ids, fraud_df, le,
            dark=st.session_state.dark_mode,
            highlight_id=int(hl_id),
            mode_3d=mode_3d,
        )
        chart(fig_pca, width='stretch')

        # Stats row
        st.markdown("---")
        vc1, vc2, vc3 = st.columns(3)
        with vc1:
            st.markdown("#### Explained Variance")
            labels = [f"PC{i+1}" for i in range(len(var_ratio))]
            fig_var = go.Figure(go.Bar(
                x=labels, y=[v * 100 for v in var_ratio],
                marker=dict(color=p["primary"], cornerradius=4),
                text=[f"{v*100:.1f}%" for v in var_ratio],
                textposition="outside",
            ))
            fig_var.update_layout(
                template=p["plotly"], height=220,
                yaxis_title="Variance Explained (%)",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=10, b=40, l=40, r=10),
            )
            chart(fig_var, width='stretch')

        with vc2:
            st.markdown("#### Sampled Distribution")
            sampled_ids_set = set(sampled_ids.tolist())
            sampled_fraud = fraud_df[fraud_df["wallet_id"].isin(sampled_ids_set)]
            dist = sampled_fraud["risk_level"].value_counts()
            clean_cnt = len(sampled_ids) - len(sampled_fraud)
            all_dist = dict(dist)
            all_dist["Clean"] = clean_cnt
            for lbl, cnt in sorted(all_dist.items(), key=lambda x: ["Critical","High","Medium","Low","Clean"].index(x[0]) if x[0] in ["Critical","High","Medium","Low","Clean"] else 99):
                bar_w = cnt / len(sampled_ids) * 100
                st.markdown(f"""<div style="margin:4px 0;">
                    <div style="display:flex;justify-content:space-between;font-size:0.76rem;margin-bottom:2px;">
                        <span style="color:{p['text']};">{lbl}</span>
                        <span style="color:{p['text_muted']};">{cnt:,}</span>
                    </div>
                    <div style="background:rgba(128,128,128,0.1);border-radius:4px;height:7px;">
                        <div style="width:{bar_w:.1f}%;height:100%;background:{RISK[lbl]};border-radius:4px;"></div>
                    </div></div>""", unsafe_allow_html=True)

        with vc3:
            st.markdown("#### Nearest Neighbours")
            nn_id = st.number_input("Query wallet ID", min_value=0,
                                    max_value=int(embeddings.shape[0]-1), value=0, key="nn_query",
                                    help="Wallet ID to query. The model finds wallets whose 64-dim embedding "
                                         "vectors are closest by cosine similarity: sim(u,v) = h_u·h_v / (‖h_u‖·‖h_v‖).")
            k_nn  = st.slider("K neighbours", 3, 15, 5, key="nn_k",
                              help="Number of nearest neighbours to retrieve. "
                                   "KNN search is O(|V|·d) brute-force — feasible at this size.")
            top_ids, top_sims = find_top_k_similar(embeddings[nn_id], embeddings, k=k_nn+1, exclude_id=nn_id)
            nn_rows = []
            for sid, sim in zip(top_ids, top_sims):
                if sid == nn_id: continue
                fi = fraud_df[fraud_df["wallet_id"] == sid]
                try:    sa = le.inverse_transform([int(sid)])[0][:20] + "…"
                except Exception: sa = f"ID {sid}"
                nn_rows.append({"ID": int(sid), "Cosine": round(float(sim), 4),
                                "Risk": fi.iloc[0]["risk_level"] if len(fi) > 0 else "Clean"})
            if nn_rows:
                st.dataframe(pd.DataFrame(nn_rows).head(k_nn),
                             width='stretch', hide_index=True,
                             column_config={"Cosine": st.column_config.NumberColumn("Cosine Sim", format="%.4f")})

        st.markdown("---")
        st.caption(f"The picture keeps {sum(var_ratio[:3 if mode_3d else 2]) * 100:.0f}% of the difference between wallets, "
                   "so two dots can look close here and still differ in the full profile.")


# ═══════════════════════════════════════════════
# NETWORK VISUALIZATION
# ═══════════════════════════════════════════════
elif "🌐 Network Visualization" in section:


    _top_wallet = int(fraud_df.sort_values("risk_score", ascending=False).iloc[0]["wallet_id"])
    st.session_state.setdefault("viz_wid", _top_wallet)
    vc1, vc2, vc3 = st.columns([3, 1, 1], vertical_alignment="bottom")
    vc1.number_input("Centre wallet ID", min_value=0, max_value=int(embeddings.shape[0] - 1), key="viz_wid")
    vc2.button("Most unusual", width="stretch", on_click=set_state, kwargs={"viz_wid": _top_wallet})
    vc3.button("Random wallet", width="stretch", key="viz_rand", on_click=random_wallet, args=("viz_wid",))

    with st.container(key="card-settings"):
        gs1, gs2, gs3, gs4 = st.columns(4)
        with gs1: max_conn  = st.slider("Max edges", 10, 100, 40, step=5,
                                        help="Cap on |E| shown in subgraph. Higher = more context but slower. "
                                             "Edges sampled by recency from the edge list.")
        with gs2: depth     = st.selectbox("Hop depth", ["1-hop", "2-hop"], index=0,
                                           help="1-hop: only direct counterparties N(v). "
                                                "2-hop: also includes counterparties of counterparties — "
                                                "reveals money-laundering layering patterns.")
        with gs3: layout_algo = st.selectbox("Layout", ["spring","kamada","circular","shell"],
                                              help="spring = force-directed (Fruchterman-Reingold) — "
                                                   "nodes repel, edges attract. "
                                                   "kamada = energy minimisation. "
                                                   "circular/shell = fixed ring layouts.")
        with gs4: show_lbl  = st.toggle("Show labels", value=True,
                                         help="Display truncated wallet addresses on nodes. "
                                              "Disable for dense graphs to reduce visual clutter.")

    wid = int(st.session_state.viz_wid)
    with st.spinner("Building graph…"):
        if depth == "2-hop":
            hop1 = edges[(edges["from_id"] == wid) | (edges["to_id"] == wid)]
            hop1_nodes = set(hop1["from_id"].tolist() + hop1["to_id"].tolist())
            g_edges = pd.concat([hop1, edges[
                edges["from_id"].isin(hop1_nodes) | edges["to_id"].isin(hop1_nodes)]]).drop_duplicates()
        else:
            g_edges = edges[(edges["from_id"] == wid) | (edges["to_id"] == wid)]
        fig = create_network_subgraph(g_edges, wid, le, fraud_df,
                                      max_connections=max_conn, layout=layout_algo,
                                      show_labels=show_lbl, dark=st.session_state.dark_mode)
    if not fig:
        st.warning(f"No transactions found for wallet ID {wid}.")
    else:
        try:    centre_addr = le.inverse_transform([wid])[0]
        except Exception: centre_addr = None
        if centre_addr:
            st.markdown(f'<span class="wallet-address-full">{centre_addr}</span>', unsafe_allow_html=True)
        fi = fraud_df[fraud_df["wallet_id"] == wid]
        if wid in FRAUD_IDS and len(fi) > 0:
            rs_c = float(fi.iloc[0]["risk_score"])
            rl_c = fi.iloc[0]["risk_level"]
            risk_banner(rl_c, f"Score {rs_c:.1f} of 100", RISK[rl_c])
        else:
            risk_banner("Clean", "Not flagged. This wallet looks like most others.", RISK["Clean"])
        chart(fig, width='stretch')
        out_t = edges[edges["from_id"] == wid]
        in_t  = edges[edges["to_id"]   == wid]
        all_c = set(out_t["to_id"].tolist()) | set(in_t["from_id"].tolist())
        fl_c  = all_c & FRAUD_IDS
        km1, km2, km3, km4, km5, km6 = st.columns(6)
        km1.metric("Outgoing Txs",  f"{len(out_t):,}",
                   help=f"Out-degree d⁺(v) = |{{(v,u) ∈ E}}| for wallet {wid}. "
                        "Transactions sent from this wallet.")
        km2.metric("Incoming Txs",  f"{len(in_t):,}",
                   help=f"In-degree d⁻(v) = |{{(u,v) ∈ E}}| for wallet {wid}. "
                        "Transactions received by this wallet.")
        km3.metric("Total",         f"{len(out_t)+len(in_t):,}",
                   help=f"Total degree d(v) = d⁺(v) + d⁻(v) = {len(out_t)+len(in_t):,}. "
                        "Sum of all transaction interactions.")
        km4.metric("Counterparties",f"{len(all_c):,}",
                   help="Unique wallets this wallet has sent to or received from — "
                        "the 1-hop neighbourhood N(v).")
        km5.metric("Flagged CPs",   f"{len(fl_c):,}",
                   help=f"{len(fl_c):,} of {len(all_c):,} counterparties were flagged by "
                        "Isolation Forest as anomalous. High value = high-risk network neighbourhood.")
        km6.metric("Exposure",f"{round(len(fl_c)/max(len(all_c),1)*100,1)}%",
                   help=f"Exposure = |flagged CPs| / |total CPs| × 100 = "
                        f"{len(fl_c)} / {max(len(all_c),1)} × 100. "
                        "High exposure doesn't imply fraud but warrants investigation.")

    st.markdown("---")
    st.markdown("### Compare the most unusual wallets")
    sp1, sp2, sp3 = st.columns([2, 1, 1])
    with sp1: top_n = st.selectbox("Show top N", [3, 5, 10], index=1)
    with sp2: susp_conn = st.slider("Max edges/graph", 10, 40, 15, key="sc")
    with sp3: susp_layout = st.selectbox("Layout", ["spring","kamada","circular"], key="sl")

    if st.button("Draw their networks", width='stretch'):
        for _, row in fraud_df.sort_values("risk_score", ascending=False).head(top_n).iterrows():
            fw = int(row["wallet_id"])
            try:    lbl = f"{le.inverse_transform([fw])[0][:20]}… — {row['risk_level']} ({row['risk_score']:.1f}/100)"
            except Exception: lbl = f"Wallet {fw} — {row['risk_level']} ({row['risk_score']:.1f}/100)"
            risk_banner(row["risk_level"], lbl, RISK[row["risk_level"]])
            sub_fig = create_network_subgraph(
                edges, fw, le, fraud_df, max_connections=susp_conn,
                layout=susp_layout, show_labels=False, dark=st.session_state.dark_mode)
            if sub_fig:
                chart(sub_fig, width='stretch')
            else:
                st.info(f"No edges for wallet {fw}.")


# ═══════════════════════════════════════════════
# LIVE BLOCKCHAIN EXPLORER  (Enhanced)
# ═══════════════════════════════════════════════
elif "🔌 Live Blockchain Explorer" in section:

    eth_key = ETHERSCAN_API_KEY

    # ── Latest block info bar ────────────────────────────────────────────
    blk_info = get_latest_block_info()
    if blk_info:
        bc1, bc2, bc3, bc4 = st.columns(4)
        bc1.metric("Latest Block",    f"{blk_info['number']:,}",
                   help="Current Ethereum chain head block number (eth_blockNumber). "
                        "New block every ~12 seconds (post-Merge proof-of-stake).")
        bc2.metric("Timestamp",       blk_info["timestamp"][:16],
                   help="Unix timestamp of the latest block, converted to UTC datetime. "
                        "block.timestamp set by the validator at proposal time.")
        bc3.metric("Txs in Block",    f"{blk_info['tx_count']:,}",
                   help=f"Number of transactions included in block {blk_info['number']:,}. "
                        "Ethereum blocks are limited by gas: max ~30M gas per block. "
                        "Average transaction uses ~21,000 gas → ~1,428 txs at full capacity.")
        bc4.metric("Gas Utilisation", f"{blk_info['utilisation']}%",
                   help="gasUsed / gasLimit × 100. EIP-1559 targets 50% utilisation. "
                        ">50% → baseFee increases next block. <50% → baseFee decreases. "
                        "baseFee is burned, not paid to validators.")
        st.markdown("---")

    # ── Address input ─────────────────────────────────────────────────────
    col1, col2, col3 = st.columns([5, 1, 1])
    with col1:
        lookup_addr = st.text_input(
            "Ethereum Address",
            value=st.session_state.get("live_lookup_addr", ""),
            placeholder="0x742d35Cc6634C0532925a3b844Bc9e7595f0bEb",
            help="EOA wallet or smart contract")
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Vitalik.eth", width='stretch'):
            lookup_addr = "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045"
    with col3:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Uniswap V3", width='stretch'):
            lookup_addr = "0xe592427a0aece92de3edee1f18e0157c05861564"

    if lookup_addr:
        addr_clean = lookup_addr.strip()
        if not is_valid_eth_address(addr_clean):
            st.markdown('<p class="invalid-address">Invalid format — must be 0x + 40 hex chars</p>', unsafe_allow_html=True)
        else:
            st.session_state["live_lookup_addr"] = addr_clean
            addr_lower = addr_clean.lower()
            st.markdown(f'<span class="wallet-address-full">{addr_clean}</span>', unsafe_allow_html=True)

            if eth_key:
                with st.spinner("Querying Ethereum network…"):
                    balance = fetch_eth_balance(addr_clean)
                    is_contract, contract_name = check_is_contract(addr_clean)
                    tx_df    = fetch_transactions(addr_clean, limit=25)
                    token_df = fetch_token_transfers(addr_clean, limit=20)
                    tx_count = fetch_tx_count(addr_clean)

                # Address type
                if is_contract:
                    badge_text = f"Smart Contract{(' — ' + contract_name) if contract_name else ''}"
                    st.markdown(f'<span class="contract-badge">{badge_text}</span>', unsafe_allow_html=True)
                else:
                    st.markdown('<span class="eoa-badge">Externally Owned Account (EOA)</span>', unsafe_allow_html=True)

                known_proto = DEFI_PROTOCOLS.get(addr_lower)
                if known_proto:
                    st.success(f"**Known DeFi Protocol:** {known_proto}")

                # Metrics row
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("ETH Balance",
                          f"{balance:.6f} ETH" if balance is not None else "N/A",
                          delta=f"≈ ${balance * 2500:,.0f}" if balance else None, delta_color="off", delta_arrow="off",
                          help="Native ETH balance via eth_getBalance RPC. "
                               "1 ETH = 10^18 Wei. Converted at ~$2500/ETH for USD estimate.")
                m2.metric("Nonce (Sent Txs)", f"{tx_count:,}" if tx_count is not None else "N/A",
                          help="Transaction count (nonce) from eth_getTransactionCount. "
                               "For EOAs: number of transactions sent FROM this address. "
                               "For contracts: number of contract creations triggered.")
                m3.metric("Address Type",    "Contract 📄" if is_contract else "EOA 👤",
                          help="EOA (Externally Owned Account) = controlled by a private key. "
                               "Contract = EVM bytecode deployed at this address. "
                               "Determined by eth_getCode — if non-empty bytecode exists = contract.")
                m4.metric("Recent Txs",      f"{len(tx_df):,}",
                          help=f"Last {len(tx_df):,} transactions from Etherscan API "
                               "(txlist endpoint, sorted by blockNumber desc). "
                               "Includes normal ETH transfers and contract interactions.")

                # DeFi protocols
                if not tx_df.empty:
                    protos = detect_protocols_from_txs(tx_df)
                    if protos:
                        st.markdown("**🏦 DeFi Protocol Interactions:**")
                        st.markdown(" ".join(f'<span class="protocol-tag">{pr}</span>' for pr in protos),
                                    unsafe_allow_html=True)
                        st.markdown("")

                # ── Tabs ──────────────────────────────────────────────────
                tab_tx, tab_tok, tab_events, tab_gnn, tab_contract = st.tabs([
                    "Transactions", "Token Transfers",
                    "Event Logs (Web3)", "GNN Cross-Reference", "Contract Info"])

                with tab_tx:
                    st.markdown(f"#### Recent Transactions ({len(tx_df):,})")
                    if not tx_df.empty:
                        # Timeline chart
                        chart(plot_transaction_timeline(tx_df, dark=st.session_state.dark_mode),
                                        width='stretch')
                        display_tx = tx_df.drop(columns=["Full Hash"], errors="ignore")
                        st.dataframe(display_tx, width='stretch', height=380,
                                     column_config={
                                         "From":           st.column_config.TextColumn("From",    width="large"),
                                         "To":             st.column_config.TextColumn("To",      width="large"),
                                         "Value (ETH)":    st.column_config.NumberColumn("ETH",   format="%.6f"),
                                         "Gas (Gwei)":     st.column_config.NumberColumn("Gas",   format="%.2f"),
                                         "Protocol":       st.column_config.TextColumn("Protocol",width="medium"),
                                     })
                        st.download_button("Export Transactions", tx_df.to_csv(index=False),
                                           file_name=f"txs_{addr_clean[:10]}.csv", mime="text/csv")
                    else:
                        st.info("No recent transactions found.")

                with tab_tok:
                    st.markdown(f"#### ERC-20 Token Transfers ({len(token_df):,})")
                    if not token_df.empty:
                        tc1, tc2 = st.columns([2, 1])
                        with tc1:
                            st.dataframe(token_df, width='stretch', height=360,
                                         column_config={
                                             "From":     st.column_config.TextColumn("From",     width="large"),
                                             "To":       st.column_config.TextColumn("To",       width="large"),
                                             "Value":    st.column_config.NumberColumn("Value",  format="%.4f"),
                                         })
                        with tc2:
                            tok_cnt = token_df.groupby("Token").size().reset_index(name="Count")
                            if len(tok_cnt) > 0:
                                fig_pie = px.pie(tok_cnt, names="Token", values="Count",
                                                 title="Token Distribution",
                                                 color_discrete_sequence=[p["primary"], p["yellow"], p["teal"], p["pink"], p["accent"], RISK["Clean"]])
                                fig_pie.update_layout(template=p["plotly"], height=300,
                                                      paper_bgcolor="rgba(0,0,0,0)")
                                chart(fig_pie, width='stretch')
                        st.download_button("Export Token Transfers", token_df.to_csv(index=False),
                                           file_name=f"tokens_{addr_clean[:10]}.csv", mime="text/csv")
                    else:
                        st.info("No ERC-20 token transfers found.")

                with tab_events:
                    st.markdown("#### ERC-20 Transfer Event Logs  —  decoded via Web3.py")
                    st.markdown(f'<p style="color:{p["text_muted"]};font-size:0.83rem;">Fetches raw on-chain <code>Transfer(address,address,uint256)</code> event logs using <b>eth_getLogs</b> RPC call. Shows all token movements in and out of this address over the last ~8,000 blocks (≈ 1 day).</p>', unsafe_allow_html=True)

                    eb_col1, eb_col2 = st.columns([3, 1])
                    with eb_col1:
                        blocks_back = st.slider("Look-back (blocks)", 1000, 50000, 8000, step=1000,
                                                help="1 block ≈ 12 seconds · 7200 blocks ≈ 1 day")
                    with eb_col2:
                        st.markdown("<br>", unsafe_allow_html=True)
                        fetch_events_btn = st.button("Fetch Events", type="primary", width='stretch')

                    if fetch_events_btn:
                        if get_web3() is None:
                            st.warning("""
**Web3 RPC unavailable.** Could not connect to the Alchemy endpoint.  
Check that `WEB3_PROVIDER_URL` is set correctly in Replit Secrets, or try refreshing.
""")
                        else:
                            with st.spinner(f"Fetching Transfer events over last {blocks_back:,} blocks…"):
                                ev_df = fetch_event_logs_web3(addr_clean, blocks_back=blocks_back)

                            if ev_df.empty:
                                st.info("No ERC-20 Transfer events found for this address in the specified block range.")
                            else:
                                # Summary bar chart
                                chart(plot_event_log_chart(ev_df, dark=st.session_state.dark_mode),
                                                width='stretch')

                                # Metrics
                                ev1, ev2, ev3, ev4 = st.columns(4)
                                ev1.metric("Total Events",  f"{len(ev_df):,}",
                                           help="Total ERC-20 Transfer events emitted by this address "
                                                "over the requested block range. Each Transfer event = "
                                                "1 token movement. Decoded from raw eth_getLogs response.")
                                ev2.metric("Received",      f"{len(ev_df[ev_df['Direction']=='Received']):,}",
                                           help="Events where topic[2] (to_address) matches the queried wallet. "
                                                "topic[2] is a 32-byte padded Ethereum address extracted from "
                                                "the log's indexed parameters.")
                                ev3.metric("Sent",          f"{len(ev_df[ev_df['Direction']=='Sent']):,}",
                                           help="Events where topic[1] (from_address) matches the queried wallet. "
                                                "topic[1] = 0x000...0 for mint events (new tokens created).")
                                unique_tokens = ev_df["Contract"].nunique()
                                ev4.metric("Unique Tokens", f"{unique_tokens:,}",
                                           help=f"{unique_tokens:,} distinct ERC-20 contract addresses "
                                                "involved in transfer events. Each contract has its own "
                                                "symbol, decimals, and total supply.")

                                # Table
                                show_ev = ev_df.drop(columns=["Etherscan"], errors="ignore").head(100)
                                st.dataframe(show_ev, width='stretch', height=380,
                                             column_config={
                                                 "From":      st.column_config.TextColumn("From",   width="large"),
                                                 "To":        st.column_config.TextColumn("To",     width="large"),
                                                 "Contract":  st.column_config.TextColumn("Contract",width="large"),
                                                 "Token":     st.column_config.TextColumn("Token",  width="medium"),
                                                 "Direction": st.column_config.TextColumn("Dir",    width="small"),
                                                 "Value (Wei)": st.column_config.NumberColumn("Value (Wei)", format="%d"),
                                                 "Block":     st.column_config.NumberColumn("Block",format="%d"),
                                             })

                                # Decode helper
                                with st.expander("ℹ️ What is an event log?"):
                                    st.markdown("""
**Event logs** are emitted by smart contracts as side-effects of transactions.  
They are stored on-chain in the transaction receipt and are queryable via `eth_getLogs`.

The ERC-20 **Transfer** event is the most common:
""")
                                    st.code("event Transfer(address indexed from, address indexed to, uint256 value)")
                                    st.markdown(f"""
- **Topic 0** — event signature hash `{KNOWN_EVENTS.get("0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef", "Transfer")}`
- **Topic 1** — `from` address (32-byte padded)
- **Topic 2** — `to` address (32-byte padded)
- **Data** — `uint256 value` (token amount in smallest unit, Wei)

Web3.py's `eth_getLogs` lets us filter by topic and address, then we manually decode the 32-byte topics back to addresses and parse the hex data as `uint256`.
""")
                                st.download_button("Export Event Logs",
                                                   ev_df.to_csv(index=False),
                                                   file_name=f"events_{addr_clean[:10]}.csv",
                                                   mime="text/csv")
                    else:
                        st.markdown('<div class="info-box"><b>Click "Fetch Events"</b> to query on-chain Transfer event logs via Web3.py RPC call.</div>',
                                    unsafe_allow_html=True)

                with tab_gnn:
                    st.markdown("#### GNN Model Cross-Reference")
                    matching = [a for a in WALLET_SET if a.lower() == addr_lower]
                    if matching:
                        wid_found = int(le.transform([matching[0]])[0])
                        wfi       = fraud_df[fraud_df["wallet_id"] == wid_found]
                        st.success(f"Found in GNN dataset — Wallet ID: **{wid_found}**")
                        gc1, gc2 = st.columns(2)
                        with gc1:
                            sent_ds = edges[edges["from_id"] == wid_found]
                            recv_ds = edges[edges["to_id"]   == wid_found]
                            _cps = set(sent_ds['to_id'].tolist()) | set(recv_ds['from_id'].tolist())
                            st.metric("Txs Sent (dataset)",     f"{len(sent_ds):,}",
                                      help=f"Out-degree d⁺({wid_found}) in the GNN training graph. "
                                           f"Transactions where this address appears in the from_id column.")
                            st.metric("Txs Received (dataset)", f"{len(recv_ds):,}",
                                      help=f"In-degree d⁻({wid_found}) in the GNN training graph. "
                                           f"Transactions where this address appears in the to_id column.")
                            st.metric("Unique Counterparties",  f"{len(_cps):,}",
                                      help=f"|N({wid_found})| = {len(_cps):,} unique wallets in 1-hop neighbourhood. "
                                           "Combined senders and receivers (undirected adjacency). "
                                           "This is the node's effective local context for GraphSAGE aggregation.")
                        with gc2:
                            if len(wfi) > 0:
                                rs_g = float(wfi.iloc[0]["risk_score"])
                                rl_g = wfi.iloc[0]["risk_level"]
                                st.metric("GNN Risk Score", f"{rs_g:.1f} / 100",
                                          help=f"Isolation Forest anomaly score normalised to 0–100. "
                                               f"s(x,n) = 2^(−E[h(x)]/c(n)) → inverted & scaled. "
                                               f"Score {rs_g:.1f} = {rl_g} risk tier.")
                                st.metric("Risk Level", rl_g,
                                          help="Risk tier based on score: Critical ≥80 · High 60–79 · "
                                               "Medium 35–59 · Low <35. "
                                               "Isolation Forest flagged this wallet as fraud_label = −1.")
                            else:
                                st.metric("GNN Risk Score", "0 / 100",
                                          help="Isolation Forest did not flag this wallet. "
                                               "fraud_label = +1 (inlier). Isolation path length ≈ c(n) — "
                                               "normal behaviour in 64-dim embedding space.")
                                st.metric("Risk Level",     "Clean ✅",
                                          help="No anomaly detected. Wallet embedding is within the "
                                               "normal cluster in latent space.")
                        st.markdown("---")
                        st.markdown("**🔮 Quick Link Predictions**")
                        if st.button("Run 8 Random Predictions", key="gnn_qp"):
                            sample_ids = np.random.choice(embeddings.shape[0], 8, replace=False)
                            qp_rows = []
                            for sid in sample_ids:
                                qp_prob = compute_link_probability(embeddings[wid_found], embeddings[sid], DECODER)
                                try:    sa = le.inverse_transform([int(sid)])[0]
                                except Exception: sa = f"ID {sid}"
                                si = fraud_df[fraud_df["wallet_id"] == sid]
                                qp_rows.append({"Target": sa, "Probability": round(qp_prob, 4),
                                                "Target Risk": si.iloc[0]["risk_level"] if len(si) > 0 else "Clean"})
                            st.dataframe(pd.DataFrame(qp_rows).sort_values("Probability", ascending=False),
                                         width='stretch', hide_index=True,
                                         column_config={"Target": st.column_config.TextColumn("Target", width="large"),
                                                        "Probability": st.column_config.NumberColumn("Prob", format="%.4f")})
                        st.markdown("**🧬 Node Embedding (8×8 heatmap)**")
                        emb_live = embeddings[wid_found]
                        fig_emb = go.Figure(go.Heatmap(z=emb_live[:64].reshape(8, 8),
                                                        colorscale=p["diverging"], zmid=0, showscale=True))
                        fig_emb.update_layout(template=p["plotly"], height=280,
                                               paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                               margin=dict(t=5,b=5,l=5,r=5),
                                               xaxis=dict(showticklabels=False),
                                               yaxis=dict(showticklabels=False))
                        chart(fig_emb, width='stretch')
                    else:
                        st.info(f"Address not in the GNN training dataset (trained on a historical snapshot of {embeddings.shape[0]:,} wallets). Live blockchain data still shown in other tabs.")

                with tab_contract:
                    st.markdown("#### Address Details")
                    if is_contract:
                        st.markdown(f'<span class="contract-badge">Smart Contract{(" — "+contract_name) if contract_name else ""}</span>', unsafe_allow_html=True)
                        st.markdown("")
                        if known_proto:
                            st.success(f"**Known DeFi Protocol:** {known_proto}")
                        cc1, cc2 = st.columns(2)
                        with cc1:
                            st.markdown("**What is a Smart Contract?**")
                            st.markdown("""
Self-executing code on the Ethereum blockchain, triggered by transactions.  
Unlike EOA wallets, contracts have no private key — they run deterministic code.

**Common types:**
- 🔄 DEX/AMM (Uniswap, Curve)
- 💰 Lending (Aave, Compound)
- 🎨 NFT (ERC-721/1155)
- 🪙 Token (ERC-20)
- 🏦 Multisig (Gnosis Safe)
""")
                        with cc2:
                            if known_proto:
                                category = ("DEX / AMM" if any(x in known_proto for x in ["Uniswap","SushiSwap","Curve","Balancer"])
                                            else "Lending" if any(x in known_proto for x in ["Aave","Compound","Maker"])
                                            else "NFT Marketplace" if "OpenSea" in known_proto
                                            else "Aggregator" if any(x in known_proto for x in ["1inch","0x","MetaMask"])
                                            else "Token / Asset")
                                st.metric("Protocol Category", category)
                                st.metric("Protocol Name",     known_proto)
                            st.markdown(f"[🔗 View on Etherscan](https://etherscan.io/address/{addr_clean})")
                    else:
                        st.markdown('<span class="eoa-badge">Externally Owned Account (EOA)</span>', unsafe_allow_html=True)
                        st.markdown("""
**About EOAs:** Wallets controlled by a private key (MetaMask, Ledger, etc.).  
No on-chain code — fully controlled by whoever holds the private key.  
Can hold ETH, send transactions, and interact with contracts.
""")
                        st.markdown(f"[🔗 View full history on Etherscan](https://etherscan.io/address/{addr_clean})")

            else:
                # No API key — GNN-only fallback
                st.info("Live blockchain data requires an Etherscan API key. Showing GNN dataset data only.")
                matching = [a for a in WALLET_SET if a.lower() == addr_lower]
                if matching:
                    wid_found = int(le.transform([matching[0]])[0])
                    wfi = fraud_df[fraud_df["wallet_id"] == wid_found]
                    st.success(f"Found in GNN dataset — Wallet ID: **{wid_found}**")
                    gc1, gc2 = st.columns(2)
                    with gc1:
                        sd = edges[edges["from_id"] == wid_found]
                        rd = edges[edges["to_id"]   == wid_found]
                        st.metric("Dataset Txs (sent)",     f"{len(sd):,}")
                        st.metric("Dataset Txs (received)", f"{len(rd):,}")
                    with gc2:
                        if len(wfi) > 0:
                            st.metric("Risk Score", f"{wfi.iloc[0]['risk_score']:.1f}/100")
                            st.metric("Risk Level", wfi.iloc[0]["risk_level"])
                        else:
                            st.metric("Risk Score", "0/100"); st.metric("Risk Level", "Clean ✅")
                else:
                    st.info("Address not found in GNN dataset. Add Etherscan API key to query live blockchain data.")


# ═══════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════
flash_cards(section, st.session_state.dark_mode)
st.markdown("---")
st.html(f'<div class="footer-text">ChainIntel Pro. {embeddings.shape[0]:,} wallets and {len(edges):,} transfers from '
        "Google BigQuery’s public Ethereum data. A research tool, not financial or legal advice.</div>")
