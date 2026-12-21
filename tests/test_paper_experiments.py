"""Leakage and correctness checks for paper_experiments.py (skipped when torch is not installed)."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
import paper_experiments as pe

N = 4


def toy():
    # 0->1 twice (1 and 3 ETH, two days), 2->0 (5 ETH), 3->1 (7 ETH)
    s, t = np.array([0, 0, 2, 3]), np.array([1, 1, 0, 1])
    return pd.DataFrame({"s": s, "t": t, "key": s * N + t, "eth": [1.0, 3.0, 5.0, 7.0], "day": [0, 1, 0, 1],
                         "ts": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-01", "2023-01-02"])})


def test_features_match_hand_calculation(monkeypatch):
    raw = {}
    monkeypatch.setattr(pe.np, "stack", lambda a, ax: raw.setdefault("x", np.array(a, float).T))
    tx = toy()
    pe.wallet_features(tx, tx.key.unique(), N, "minmax")
    # tx_count, eth_sent, eth_recv, avg_tx_val, counterparties, active_days for wallet 0
    assert raw["x"][0].tolist() == [3, 4, 5, 3, 2, 2]


def test_features_ignore_held_out_edges():
    tx, held_out = toy(), 3 * N + 1
    keys = np.setdiff1d(tx.key.unique(), [held_out])
    changed = tx.copy()
    changed.loc[changed.key == held_out, "eth"] = 1e6
    for scale in ("log", "minmax"):
        assert np.array_equal(pe.wallet_features(tx, keys, N, scale), pe.wallet_features(changed, keys, N, scale))


@pytest.mark.parametrize("mode", ["random", "temporal"])
def test_splits_are_disjoint_and_complete(mode):
    rng = np.random.default_rng(0)
    key = rng.integers(0, 10_000, 500)
    tx = pd.DataFrame({"key": key, "ts": pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 10**6, 500), "s")})
    tr, va, te = pe.split_edges(tx, mode, rng)
    assert sorted(np.r_[tr, va, te]) == sorted(np.unique(key))
    if mode == "temporal":
        first = tx.groupby("key").ts.min()
        assert first[tr].max() <= first[va].min() and first[va].max() <= first[te].min()


def test_negatives_are_never_real_edges_or_self_loops():
    existing = np.array([1, 2, 3 * 50 + 7])
    q = pe.sample_negatives(1000, 50, existing, np.random.default_rng(0))
    assert len(q) == 1000 and not np.isin(q, existing).any() and (q // 50 != q % 50).all()


def test_matched_negatives_reuse_the_positive_senders_and_receivers():
    pos = np.unique(np.random.default_rng(1).integers(0, 2500, 200))
    pos = pos[pos // 50 != pos % 50]
    q = pe.matched_negatives(pos, 50, pos, np.random.default_rng(0))
    assert len(q) == len(pos) and not np.isin(q, pos).any()
    assert np.isin(q // 50, pos // 50).all() and np.isin(q % 50, pos % 50).all()
