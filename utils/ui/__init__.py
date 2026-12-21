"""Landing page, page headers and flip cards. The same animated scenes appear on the landing page and in the app."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from utils.ml_utils import compute_link_probability, link_signals

_DIR = Path(__file__).parent
SCENES_CSS = (_DIR / "scenes.css").read_text(encoding="utf-8")


def _dots(points, cls="n", r=5):
    return "".join(f'<circle class="{cls}" cx="{x}" cy="{y}" r="{r}"/>' for x, y in points)


def _svg(body, box="0 0 300 150"):
    return f'<div class="sc" aria-hidden="true"><svg viewBox="{box}">{body}</svg></div>'


_SPOKES = [(70, 30), (50, 95), (110, 130), (205, 126), (245, 72), (200, 24)]
_SCENES = {
    "overview": _svg(
        "".join(f'<path class="l" d="M{a} {b}L{c} {d}"/>' for a, b, c, d in [(40, 40, 120, 75), (120, 75, 60, 120), (120, 75, 200, 45), (200, 45, 262, 95), (200, 45, 190, 122)])
        + _dots([(40, 40), (60, 120), (200, 45), (262, 95), (190, 122)], r=7) + _dots([(120, 75)], "b", 11)
        + '<circle class="go" cx="40" cy="40" r="4" style="--dx:80px;--dy:35px"/><circle class="go" cx="120" cy="75" r="4" style="--dx:80px;--dy:-30px;animation-delay:1.1s"/>'),
    "analytics": _svg("".join(
        f'<rect class="bar" x="{30 + i * 31}" y="{130 - h}" width="22" height="{h}" rx="4" style="animation-delay:{i * .1:.1f}s"/>'
        for i, h in enumerate([112, 74, 47, 31, 20, 13, 8, 5])) + '<path class="l" d="M22 131H282"/>'),
    "link": _svg(
        '<path class="l" d="M72 58H228"/>' + _dots([(60, 58)], "b", 17) + _dots([(240, 58)], "n", 17)
        + '<circle class="go" cx="78" cy="58" r="5" style="--dx:142px;--dy:0px"/><circle class="go" cx="78" cy="58" r="5" style="--dx:142px;--dy:0px;animation-delay:1.4s"/>'
        + '<rect x="42" y="108" width="216" height="10" rx="5" fill="var(--wire)"/><rect class="meter" x="42" y="108" width="176" height="10" rx="5"/>'),
    "anomaly": _svg(_dots([(66 + (i % 6) * 19 + (i // 6 % 2) * 7, 38 + i // 6 * 19) for i in range(30)], r=5.5)
                    + '<circle class="ring" cx="240" cy="52" r="21"/><circle class="odd" cx="240" cy="52" r="8"/>'),
    "performance": _svg('<path class="l" d="M50 15V132H262"/><path class="l" d="M50 132L262 15" stroke-dasharray="4 5"/>'
                        '<path class="draw" d="M50 132C56 50 90 22 262 15"/>'),
    "architecture": _svg("".join(
        f'<circle class="col" style="--i:{i}" cx="{45 + i * 70}" cy="{75 + (j - (n - 1) / 2) * 26}" r="7"/>'
        for i, n in enumerate([3, 5, 5, 1]) for j in range(n))),
    "embedding": _svg("".join(
        f'<g class="drift" style="--i:{g}">' + _dots([(cx + dx, cy + dy) for dx, dy in [(0, 0), (16, -9), (-14, -12), (-10, 14), (13, 13), (27, 5), (-26, 2)]], cls, 5) + "</g>"
        for g, (cx, cy, cls) in enumerate([(80, 45, "b"), (200, 60, "n"), (120, 112, "n"), (258, 118, "r")]))),
    "network": _svg("".join(f'<path class="l" d="M150 75L{x} {y}"/>' for x, y in _SPOKES) + _dots(_SPOKES, r=8) + _dots([(150, 75)], "b", 15) + "".join(
        f'<circle class="go" cx="150" cy="75" r="4" style="--dx:{x - 150}px;--dy:{y - 75}px;animation-delay:{i * .45:.2f}s"/>' for i, (x, y) in enumerate(_SPOKES))),
    "explorer": _svg('<rect x="34" y="14" width="232" height="28" rx="9" fill="none" stroke="var(--blue)" stroke-width="1.5"/><text class="t" x="48" y="32">0xd8dA6BF26964…96045</text>' + "".join(
        f'<g class="row" style="--i:{i}"><rect x="34" y="{54 + i * 30}" width="232" height="22" rx="7" fill="var(--wire)" opacity=".55"/><circle class="b" cx="50" cy="{65 + i * 30}" r="4"/><rect x="64" y="{62 + i * 30}" width="{110 - i * 22}" height="6" rx="3" fill="var(--node)"/><rect x="216" y="{62 + i * 30}" width="36" height="6" rx="3" fill="var(--node)"/></g>' for i in range(3))),
}

# value used by the navigation, icon, scene, title, one line on what the screen is for
SCREENS = [
    ("🏠 Overview", "home", "overview", "Overview", "The state of the graph at a glance, with the wallets that stand out most."),
    ("📊 Graph Analytics", "bar_chart", "analytics", "Graph analytics", "How many wallets each wallet deals with, and who the hubs are."),
    ("🔮 Link Prediction", "swap_horiz", "link", "Link prediction", "Pick a sender and a receiver and see how plausible a transfer between them is."),
    ("🚨 Anomaly Detection", "travel_explore", "anomaly", "Anomaly detection", "Wallets that behave unlike the rest, scored from 0 to 100. Unusual does not mean illegal."),
    ("📈 Model Performance", "monitoring", "performance", "Model performance", "How well the model ranks real transfers, and where it fails."),
    ("🏗️ Architecture & ML", "account_tree", "architecture", "Architecture", "Follow a wallet through the network, layer by layer, and test the decoder."),
    ("🧬 Embedding Space", "bubble_chart", "embedding", "Embedding space", "Every dot is a wallet. Dots close together behave alike."),
    ("🌐 Network Visualization", "hub", "network", "Network view", "Who one wallet sends to and receives from, one or two steps out."),
    ("🔌 Live Blockchain Explorer", "search", "explorer", "Live explorer", "Look up any Ethereum address on the live chain and compare it with the model."),
]
SCREEN = {s[0]: s for s in SCREENS}
METHODS = {
    "enhanced": "GraphSAGE (this app)", "feature_gbdt": "Same features, no graph", "gat": "GAT", "gcn": "GCN",
    "degree_baseline": "Degree baseline", "node2vec_mlp": "node2vec + MLP",
    "adamic_adar": "Adamic-Adar", "common_neighbors": "Common Neighbors",
}
# what someone comes to do, what it is for, the screens that do it
_JOBS = [
    ("Find", "See what is normal, and which wallets are not.", ["🏠 Overview", "🚨 Anomaly Detection", "📊 Graph Analytics"]),
    ("Investigate", "Follow one wallet and check who it deals with.", ["🌐 Network Visualization", "🔮 Link Prediction", "🔌 Live Blockchain Explorer"]),
    ("Check the model", "See how the scores are made and where they fail.", ["📈 Model Performance", "🧬 Embedding Space", "🏗️ Architecture & ML"]),
]


def _job(name, text, screens):
    cards = "".join(f'<li><button type="button" data-open="{value}"><div class="pic">{_SCENES[SCREEN[value][2]]}</div><h3>{SCREEN[value][3]}</h3><p>{SCREEN[value][4]}</p></button></li>'
                    for value in screens)
    return f'<div class="job"><div><h3>{name}</h3><p>{text}</p></div><ul class="grid">{cards}</ul></div>'


def _menu(name, _, screens):
    return f"<div><b>{name}</b>" + "".join(f'<button type="button" data-open="{v}">{SCREEN[v][3]}</button>' for v in screens) + "</div>"


# picture, title, text, what goes in, what comes out. Each step starts from what the one before it made.
_STEPS = [
    ("network", "Collect", "Transfers recorded on Ethereum in two short windows become a graph.", "Public Ethereum transfers",
     '<span data-fact="0"></span> wallets, <span data-fact="1"></span> transfers'),
    ("analytics", "Describe", "Each wallet is summed up by its own history, such as how much it sent and how many wallets it deals with.", "One wallet’s transfers", "8 facts per wallet"),
    ("architecture", "Look around", "The model mixes in the facts of a wallet’s neighbours, then of their neighbours.", "8 facts, plus the graph", "64 numbers per wallet"),
    ("link", "Score the pair", "A sender and a receiver are compared, and direction counts.", "64 numbers for each of the two", "A score from 0 to 1"),
    ("anomaly", "Flag for review", "The two per cent of wallets least like the others go to a person to check.", "64 numbers per wallet", '<span data-fact="2"></span> wallets to review'),
]


def _step(scene, title, text, given, made):
    return (f'<article class="step"><div><h3>{title}</h3><p>{text}</p><dl><dt>In</dt><dd>{given}</dd><dt>Out</dt><dd>{made}</dd></dl></div>'
            f'<div class="shot">{_SCENES[scene]}</div></article>')


# question, plain answer, formula
FLASH = {
    "📊 Graph Analytics": [
        ("Why is the graph almost empty?", "Each wallet deals with a handful of others, out of tens of thousands. Density is the share of possible links that exist.", "ρ = |E| / (|V|·(|V|−1))"),
        ("What makes a wallet a hub?", "More than ten transfers in one direction. Exchanges and contracts usually look like this.", "d⁺(v) > 10 or d⁻(v) > 10"),
        ("What does the model know about a wallet?", "Eight facts: transfers, ETH sent, ETH received, average value, counterparties, active days, and transfers in and out.", "x_v ∈ ℝ⁸, log-scaled"),
        ("Why use a log scale?", "Most wallets have one transfer and a few have hundreds. A plain scale would hide everything but the first bar.", None),
    ],
    "🔮 Link Prediction": [
        ("Is the score a forecast?", "No. It says how much this pair looks like pairs that did trade, compared with random pairs.", None),
        ("Why does swapping the wallets change it?", "The model has separate views of a wallet as a sender and as a receiver, so direction matters.", "P(u→v) = σ(match + sender + receiver)"),
        ("What is the pair match?", "How well this sender's habits fit this receiver's habits.", "(W_s·h_u + b_s)·(W_r·h_v + b_r)"),
        ("Where does the wallet profile come from?", "GraphSAGE mixes each wallet's facts with the average of its neighbours, twice.", "h_u = σ(W·[h_u, mean(h_v)])"),
    ],
    "🚨 Anomaly Detection": [
        ("How is an odd wallet found?", "Random cuts are made through the data. A wallet that ends up alone after few cuts is unusual.", "s(x) = 2^(−E[h(x)] / c(n))"),
        ("Does a high score mean fraud?", "No. There are no fraud labels in this data. A high score only means the wallet is unlike the others.", None),
        ("Why are two per cent flagged?", "That share is set in advance. It is a choice about how many to look at, not a discovery.", "contamination = 0.02"),
        ("Where does 0 to 100 come from?", "The raw scores of flagged wallets are stretched so the most unusual one is 100.", "(max − raw) / (max − min) × 100"),
    ],
    "📈 Model Performance": [
        ("What does ROC-AUC measure?", "The chance that a real transfer is ranked above a random pair. 0.5 is guessing and 1.0 is perfect.", "AUC = P(score⁺ > score⁻)"),
        ("Why is there a harder test?", "Random pairs are easy to reject. Matched pairs use real senders and real receivers, so activity alone gives nothing away.", None),
        ("What does the loss tell us?", "How surprised the model is by the right answer. Lower is better, but it is not accuracy.", "L = −Σ[y·log ŷ + (1−y)·log(1−ŷ)]"),
        ("Which threshold is marked on the curve?", "The point with the largest gap between true and false alarms.", "J = TPR − FPR"),
    ],
    "🧬 Embedding Space": [
        ("How do 64 numbers become a flat picture?", "PCA keeps the directions in which wallets differ most and drops the rest.", "z = Wᵀx"),
        ("How much is lost?", "The explained variance bars show how much of the difference between wallets the picture keeps.", "λ_k / Σλ"),
        ("What is a nearest neighbour here?", "A wallet whose profile points in almost the same direction, even if the two never traded.", "cos(u,v) = h_u·h_v"),
    ],
    "🏗️ Architecture & ML": [
        ("What goes into the model?", "Eight facts about each wallet, and the list of who sent to whom.", "x_v ∈ ℝ⁸"),
        ("What does one layer do?", "It mixes a wallet's own facts with the average of its neighbours' facts.", "h = σ(W·[h_u, mean(h_v)])"),
        ("Why two layers?", "One layer sees direct counterparties. The second also sees who they deal with.", None),
        ("What comes out?", "Sixty-four numbers per wallet. The link score and the anomaly score both start from them.", "h_v ∈ ℝ⁶⁴"),
    ],
    "🔌 Live Blockchain Explorer": [
        ("Is this the same data the model learned from?", "No. This screen reads the chain as it is now. The model learned from two older windows.", None),
        ("Why might my address have no score?", "Only wallets seen in those windows have a profile. The other tabs still work.", None),
        ("What are event logs?", "Records a contract leaves behind. Token transfers are read from them.", "Transfer(from, to, value)"),
    ],
    "🌐 Network Visualization": [
        ("What do the arrows mean?", "They point from the sender to the receiver of a recorded transfer.", None),
        ("What is exposure?", "The share of a wallet's direct counterparties that are flagged as unusual.", "|N(v) ∩ F| / |N(v)|"),
        ("Why look two steps out?", "It shows who the counterparties deal with, which can reveal chains that one step hides.", None),
    ],
}

_flash = st.components.v2.component(
    "chainintel_flash", css=(_DIR / "flash.css").read_text(encoding="utf-8"), js=(_DIR / "flash.js").read_text(encoding="utf-8"),
    html='<div class="fl"><header><h3>Quick answers</h3><button class="all" type="button"></button></header><div class="deck"></div></div>')
_network = st.components.v2.component(
    "chainintel_network", css=(_DIR / "network.css").read_text(encoding="utf-8"), js=(_DIR / "network.js").read_text(encoding="utf-8"),
    html='<div class="net"><ul></ul><canvas role="img"></canvas><p></p><div class="tip" aria-hidden="true"></div></div>')
_landing = st.components.v2.component(
    "chainintel_landing", css=SCENES_CSS + (_DIR / "landing.css").read_text(encoding="utf-8"),
    js=(_DIR / "landing.js").read_text(encoding="utf-8"),
    html=(_DIR / "landing.html").read_text(encoding="utf-8").replace("<!--cards-->", "".join(_job(*job) for job in _JOBS)).replace("<!--steps-->", "".join(_step(*s) for s in _STEPS)).replace("<!--menu-->", "".join(_menu(*job) for job in _JOBS)))


def page_header(value: str) -> None:
    _, _, scene, title, text = SCREEN[value]
    # Letters stretch open one by one. The animation name differs per screen, otherwise it would not replay on a change of screen.
    turn, n, words = list(SCREEN).index(value), 0, []
    for word in title.split():
        words.append('<span class="w">' + "".join(f'<i style="animation-name:open{turn};--i:{n + k}">{ch}</i>' for k, ch in enumerate(word)) + "</span>")
        n += len(word)
    # st.html drops SVG, so this goes through markdown
    st.markdown(f'<div class="page-head"><div><h1 aria-label="{title}">{" ".join(words)}</h1><p>{text}</p></div>{_SCENES[scene]}</div>', unsafe_allow_html=True)


def flash_cards(value: str, dark: bool) -> None:
    if value in FLASH:
        _flash(data={"cards": FLASH[value], "dark": dark}, key="flash_" + SCREEN[value][2])


def link_meter(prob: float, sender: str, receiver: str) -> None:
    """One hue: a high score is not a danger, so it does not get a warning colour."""
    level = likelihood(prob)
    st.html(f"""<div class="meter-card"><div class="meter-top"><span>{level} plausibility</span><b>{prob:.3f}</b></div>
<div class="flow" style="--reach:{12 + 88 * prob:.0f}%"><b>Sender</b><span>{"<i></i>" * 6}</span><b>Receiver</b></div>
<div class="meter-track"><i style="--w:{prob * 100:.1f}%"></i><s style="left:40%"></s><s style="left:70%"></s></div>
<div class="meter-scale"><span style="width:40%">Low</span><span style="width:30%">Medium</span><span style="width:30%">High</span></div>
<p>From <code>{sender}</code> to <code>{receiver}</code>. This compares the pair with random pairs. It is not a forecast.</p></div>""")


def likelihood(prob: float) -> str:
    return "High" if prob > 0.7 else "Medium" if prob > 0.4 else "Low"


def risk_banner(level: str, text: str, color: str) -> None:
    st.html(f'<div class="risk-banner" style="--c:{color}"><i></i><b>{level}</b><span>{text}</span></div>')


@st.cache_data(show_spinner=False)
def landing_data(_emb: np.ndarray, _edges: pd.DataFrame, _fraud: pd.DataFrame, _names: np.ndarray, _dec: dict) -> dict:
    """The top of the review queue, and real model output for the example pairs."""
    pairs = _edges[["from_id", "to_id"]].astype(int)
    known, flagged = set(map(tuple, pairs.values)), set(_fraud["wallet_id"])
    degree = pd.concat([pairs.from_id, pairs.to_id]).value_counts()

    def score(a, b):
        return compute_link_probability(_emb[a], _emb[b], _dec)

    rng, sample = np.random.RandomState(3), pairs.drop_duplicates().sample(3000, random_state=3).values
    randoms = rng.randint(0, len(_emb), (3000, 2))
    busy = degree.index[:120].values
    tests = [
        ("A usual transfer", sample, lambda a, b, s: s > .9 and score(b, a) < .35 and (b, a) not in known),
        ("Two random wallets", randoms, lambda a, b, s: s < .1 and score(b, a) < .4 and (a, b) not in known),
        ("A transfer it misses", sample, lambda a, b, s: s < .25),
        ("A pair it overrates", rng.choice(busy, (3000, 2)), lambda a, b, s: a != b and s > .9 and (a, b) not in known and (b, a) not in known),
    ]
    examples = []
    for name, pool, wanted in tests:
        found = next(((int(a), int(b)) for a, b in pool if a != b and wanted(int(a), int(b), score(int(a), int(b)))), None)
        if found:
            ways = [{"from": str(_names[a]), "to": str(_names[b]), "p": round(score(a, b), 4), "real": (a, b) in known,
                     "signals": [round(v, 2) for v in link_signals(_emb[a], _emb[b], _dec).values()]} for a, b in (found, found[::-1])]
            examples.append({"name": name, "ways": ways})
    queue = []
    for wallet in _fraud.sort_values("risk_score", ascending=False)["wallet_id"].head(6).astype(int):
        sent, received = pairs[pairs.from_id == wallet], pairs[pairs.to_id == wallet]
        partners = set(sent.to_id) | set(received.from_id)
        queue.append({**network_data(_edges, wallet, _names, _fraud, 26), "sent": len(sent), "received": len(received),
                      "partners": len(partners), "flagged": len(partners & flagged)})
    return {"queue": queue, "examples": examples,
            "facts": [len(_emb), len(_edges), len(_fraud)]}


def landing_outline(dark: bool) -> None:
    """The shape of the landing page while the data loads. landing.js fades it out; an error on the page hides it."""
    ground, block = ("#0a1122", "#18244a") if dark else ("#ffffff", "#e8edf6")
    boxes = "".join(f'<i style="left:{x};top:{y}px;width:{w};height:{h}px;border-radius:{r}px"></i>' for x, y, w, h, r in [
        ("0%", 0, "100%", 60, 30), ("4%", 118, "44%", 50, 10), ("4%", 180, "38%", 50, 10), ("56%", 122, "40%", 20, 8), ("56%", 152, "34%", 20, 8),
        ("56%", 194, "17%", 48, 10), ("0%", 284, "100%", 420, 14)])
    st.html(f"""<style>.lp-skel{{position:fixed;inset:0;z-index:999999;background:{ground};transition:opacity .45s}}
.lp-skel div{{position:relative;width:min(1160px,100% - 48px);margin:12px auto}}
.lp-skel i{{position:absolute;background:{block};animation:lp-wait 1.6s ease-in-out infinite alternate}}
@keyframes lp-wait{{to{{opacity:.55}}}}
@media(prefers-reduced-motion:reduce){{.lp-skel i{{animation:none}}}}
.stApp:has([data-testid="stAlert"],[data-testid="stException"]) .lp-skel{{display:none}}</style>
<div class="lp-skel" role="status" aria-label="Loading"><div>{boxes}</div></div>""")


def landing(data: dict, paper: dict, dark: bool, missed: bool = False):
    results = [["ChainIntel Pro" if key == "enhanced" else name, paper["random"][key]["mean"][0], paper["temporal"][key]["mean"][0], paper["random"][key]["mean"][3]]
               for key, name in METHODS.items()]
    return _landing(data={**data, "results": results, "runs": paper["seeds"], "dark": dark, "missed": missed}, key="landing", on_open_change=lambda: None, on_find_change=lambda: None, on_theme_change=lambda: None)


def network_data(edges: pd.DataFrame, wallet: int, names, fraud: pd.DataFrame, cap: int = 40, hops: int = 1) -> dict | None:
    """The wallet and its busiest links. Repeated transfers between the same two wallets become one link with a count."""
    def links(part):
        return part.groupby(["from_id", "to_id"]).size().sort_values(ascending=False, kind="stable")

    direct = links(edges[(edges["from_id"] == wallet) | (edges["to_id"] == wallet)])
    if direct.empty:
        return None
    shown = direct.head(cap if hops == 1 else max(1, cap // 2))
    first = {n for pair in shown.index for n in pair} - {wallet}
    found, every = shown, len(direct)
    if hops == 2:
        around = edges[(edges["from_id"].isin(first) | edges["to_id"].isin(first)) & (edges["from_id"] != wallet) & (edges["to_id"] != wallet)]
        around = links(around)
        found, every = pd.concat([shown, around.head(cap - len(shown))]), every + len(around)
    ids = list(dict.fromkeys([wallet, *(n for pair in found.index for n in pair)]))
    at, flagged = {n: i for i, n in enumerate(ids)}, fraud.drop_duplicates("wallet_id").set_index("wallet_id")
    degree = edges["from_id"].value_counts().add(edges["to_id"].value_counts(), fill_value=0)
    nodes = [{"id": int(n), "address": str(names[n]), "hop": 0 if n == wallet else 1 if n in first else 2, "degree": int(degree[n]),
              "level": flagged["risk_level"].get(n, "Clean"), "score": int(float(flagged["risk_score"].get(n, 0)) + .5)} for n in ids]
    return {"nodes": nodes, "links": [[at[a], at[b], int(c)] for (a, b), c in found.items()],
            "note": f"{len(found):,} of {every:,} links shown, busiest first. Thicker lines carry more transfers."}


def network(data: dict, dark: bool, key: str, labels: bool = True, height: int = 560, on_pick=None) -> None:
    """Draw it live. on_pick receives the wallet ID that someone clicked."""
    from utils.theme import DARK, LIGHT
    p = DARK if dark else LIGHT
    colors = {"card": p["card"], "ink": p["text"], "soft": p["text_muted"], "line": p["border"], "out": p["primary"], "in": p["yellow"],
              "other": p["text_subtle"], "risk": p["risk"]}

    def picked():
        wallet = st.session_state[key].pick
        if on_pick and wallet is not None:
            on_pick(int(wallet))

    _network(data={**data, "colors": colors, "labels": labels, "height": height}, key=key, on_pick_change=picked)
