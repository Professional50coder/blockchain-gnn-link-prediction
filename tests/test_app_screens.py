"""Every dashboard screen renders without an exception. Chain access is stubbed, so no network is used."""
import ast
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
SCREENS = ["🏠 Overview", "📊 Graph Analytics", "🔮 Link Prediction", "🚨 Anomaly Detection", "📈 Model Performance",
           "🏗️ Architecture & ML", "🧬 Embedding Space", "🌐 Network Visualization", "🔌 Live Blockchain Explorer"]


@pytest.fixture
def app(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr("utils.blockchain.get_web3", lambda *a, **k: None)
    monkeypatch.setattr("utils.blockchain.get_latest_block_info", lambda *a, **k: {})
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.session_state["entered"] = True
    return at.run()


@pytest.mark.parametrize("screen", SCREENS)
def test_screen_renders(app, screen):
    app.sidebar.radio[0].set_value(screen).run()
    assert not app.exception


def test_no_expression_is_printed_on_the_page():
    """Streamlit prints the value of a bare expression, which once put its own help text on the page."""
    lines = [n.lineno for n in ast.walk(ast.parse((ROOT / "app.py").read_text(encoding="utf-8")))
             if isinstance(n, ast.Expr) and not isinstance(n.value, (ast.Call, ast.Constant))]
    assert not lines


def click(app, label):
    next(b for b in app.button if label in b.label).click().run()
    assert not app.exception


def test_landing_page_comes_first():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception and not at.sidebar.radio


def test_landing_examples_are_real_model_output(monkeypatch):
    """The page tells visitors these are real wallets and real scores, so check both."""
    import pickle
    import numpy as np
    from utils.ml_utils import compute_link_probability
    from utils.ui import landing_data
    monkeypatch.chdir(ROOT)
    emb, edges, flagged = np.load("node_embeddings.npy"), pd.read_csv("edges.csv"), pd.read_csv("fraudulent_wallets.csv").assign(risk_level="High", risk_score=lambda d: -d.fraud_score)
    with open("label_encoder.pkl", "rb") as fh:
        names = pickle.load(fh).classes_
    with np.load("decoder.npz") as d:
        dec = {k: d[k] for k in d.files}
    data, ids = landing_data(emb, edges, flagged, names, dec), {n: i for i, n in enumerate(names)}
    known = set(zip(edges.from_id, edges.to_id))
    assert len(data["examples"]) == 4 and data["facts"] == [len(emb), len(edges), len(flagged)]
    for x in (w for ex in data["examples"] for w in ex["ways"]):
        a, b = ids[x["from"]], ids[x["to"]]
        assert x["real"] == ((a, b) in known)
        assert x["p"] == pytest.approx(compute_link_probability(emb[a], emb[b], dec), abs=1e-4)
    assert len(data["queue"]) == 6
    for x in data["queue"]:
        wallet = x["nodes"][0]["id"]
        assert x["sent"] == (edges.from_id == wallet).sum() and x["received"] == (edges.to_id == wallet).sum()
        for a, b, _ in x["links"]:
            assert (ids[x["nodes"][a]["address"]], ids[x["nodes"][b]["address"]]) in known


def test_landing_links_to_every_screen_once():
    from utils.ui import SCREEN, _JOBS
    linked = [screen for _, _, screens in _JOBS for screen in screens]
    assert sorted(linked) == sorted(SCREEN) == sorted(SCREENS)


def test_landing_markup_is_complete():
    import inspect
    import re
    import utils.ui as ui
    html, js = ((ROOT / "utils/ui" / f).read_text(encoding="utf-8") for f in ("landing.html", "landing.js"))
    source = inspect.getsource(ui)
    assert all(f'"{slot}"' in source for slot in re.findall("<!--.+?-->", html))
    assert set(re.findall(r"\$\('(\w+)'\)", js)) <= set(re.findall(r'id="(\w+)"', html))


def test_half_scores_round_up_like_the_dashboard_tables():
    from utils.ui import network_data
    edges = pd.DataFrame({"from_id": [0, 0], "to_id": [1, 2]})
    flagged = pd.DataFrame({"wallet_id": [0, 1], "risk_level": "Critical", "risk_score": [96.5, 94.4]})
    assert [n["score"] for n in network_data(edges, 0, ["a", "b", "c"], flagged)["nodes"]] == [97, 94, 0]


def test_light_mode_on_every_screen(app):
    app.session_state["dark_mode"] = False
    for screen in SCREENS:
        app.sidebar.radio[0].set_value(screen).run()
        assert not app.exception, screen


def test_link_prediction_answers_without_a_button(app):
    app.sidebar.radio[0].set_value("🔮 Link Prediction").run()
    assert not app.error and any("earlier transfer" in i.value for i in app.info)
    before = [t.value for t in app.text_input]
    click(app, "Swap direction")
    assert [t.value for t in app.text_input] == before[::-1]
    app.text_input[0].set_value("0x123").run()
    assert app.error and not app.exception
    assert app.dataframe[0].value["Probability"].between(0, 1).all()


@pytest.mark.parametrize("screen,label", [("🚨 Anomaly Detection", "Wallet ID"), ("🌐 Network Visualization", "Centre wallet ID")])
def test_wallet_buttons_change_the_wallet(app, screen, label):
    app.sidebar.radio[0].set_value(screen).run()
    pick = lambda: next(n for n in app.number_input if n.label == label).value
    first = pick()
    click(app, "Random wallet")
    assert pick() != first
    click(app, "Most unusual")
    assert pick() == first


def test_decoder_analysis_is_live(app):
    app.sidebar.radio[0].set_value("🏗️ Architecture & ML").run()
    app.number_input(key="dec_a").set_value(5).run()
    assert not app.exception


@pytest.mark.parametrize("hops", [1, 2])
def test_network_shows_real_links(monkeypatch, hops):
    import pickle
    from utils.ui import network_data
    monkeypatch.chdir(ROOT)
    edges = pd.read_csv("edges.csv")
    flagged = pd.read_csv("fraudulent_wallets.csv").assign(risk_level="High", risk_score=70)
    with open("label_encoder.pkl", "rb") as fh:
        names = pickle.load(fh).classes_
    counts, wallet = edges.groupby(["from_id", "to_id"]).size(), int(edges.from_id.mode()[0])
    data = network_data(edges, wallet, names, flagged, 40, hops)
    ids = [n["id"] for n in data["nodes"]]
    assert ids[0] == wallet and len(ids) == len(set(ids)) and 0 < len(data["links"]) <= 40
    for a, b, n in data["links"]:
        assert counts[ids[a], ids[b]] == n
    assert {n["hop"] for n in data["nodes"]} == set(range(hops + 1))
