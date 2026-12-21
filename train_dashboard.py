"""Train the enhanced GraphSAGE and export every file the dashboard loads.

    python train_dashboard.py      # needs torch; about a minute or two on CPU

Metrics and the ROC curve come from held-out edges of the random 70/15/15 split (seed 0). The exported embeddings
use the same trained weights, but aggregate over ALL edges, so the app shows each wallet with its full history.
Scores the app gives to edges already in the dataset are therefore not a test result.
"""
import json
import pickle

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_curve
from sklearn.preprocessing import LabelEncoder

import paper_experiments as pe

SEED, EPOCHS, CSV = 0, 100, "ethereum_transactions.csv"


def main():
    rng = np.random.default_rng(SEED)
    # Same cleaning as pe.load, but with LabelEncoder IDs because the app looks addresses up through it.
    raw = pd.read_csv(CSV).dropna(subset=["from_address", "to_address"])
    raw = raw[raw.from_address != raw.to_address]
    le = LabelEncoder().fit(pd.concat([raw.from_address, raw.to_address]).to_numpy(dtype=object))
    tx, n = pe.load(CSV)
    tx["s"], tx["t"] = (le.transform(raw[c].to_numpy(dtype=object)).astype("int64") for c in ("from_address", "to_address"))
    tx["key"] = tx.s * n + tx.t

    train, va, te = pe.split_edges(tx, "random", rng)
    existing = np.unique(tx.key)
    negs = lambda k: pe.sample_negatives(k, n, existing, rng)
    val = np.r_[va, negs(len(va))]
    test = np.r_[te, negs(len(te)), pe.matched_negatives(te, n, existing, rng)]
    parts = np.array_split(rng.permutation(train), pe.FOLDS)
    graphs = pe.Graph(tx, train, n, "log"), [(pe.Graph(tx, np.setdiff1d(train, q), n, "log"), q) for q in parts]
    sv, st, net, losses = pe.train_gnn(pe.BASE, graphs, train, negs, val, test, EPOCHS, SEED)
    auc, ap, f1, matched = pe.metrics(sv, st)
    feature_only = pe.metrics(*pe.feature_gbdt(graphs, negs, val, test, n, SEED))

    with torch.no_grad():
        z = net(pe.Graph(tx, existing, n, "log")).numpy()
    w = {k: v.numpy() for k, v in net.state_dict().items()}
    forest = IsolationForest(n_estimators=200, contamination=0.02, random_state=42).fit(z)
    label, score = forest.predict(z), forest.decision_function(z)
    flagged = np.flatnonzero(label == -1)
    m = len(te)
    fpr, tpr, _ = roc_curve(np.r_[np.ones(m), np.zeros(m)], st[:2 * m])

    np.save("node_embeddings.npy", z)
    np.savez("decoder.npz", send_w=w["send.weight"], send_b=w["send.bias"], recv_w=w["recv.weight"], recv_b=w["recv.bias"],
             sender_w=w["b_send.weight"][0], sender_b=w["b_send.bias"][0],
             receiver_w=w["b_recv.weight"][0], receiver_b=w["b_recv.bias"][0])
    pickle.dump(le, open("label_encoder.pkl", "wb"))
    tx[["s", "t"]].rename(columns={"s": "from_id", "t": "to_id"}).to_csv("edges.csv", index=False)
    pd.DataFrame({"wallet_id": flagged, "fraud_label": -1, "fraud_score": score[flagged],
                  "wallet_address": le.classes_[flagged]}).to_csv("fraudulent_wallets.csv", index=False)
    np.save("loss_history.npy", np.array(losses))
    np.savez("roc_data.npz", fpr=fpr, tpr=tpr, auc=auc)
    out = {"split": "random 70/15/15", "seed": SEED, "wallets": n, "transactions": len(tx), "unique_edges": len(existing),
           "roc_auc": auc, "avg_precision": ap, "f1": f1, "roc_auc_matched_negatives": matched,
           "feature_only_roc_auc": feature_only[0], "flagged_wallets": len(flagged)}
    json.dump(out, open("dashboard_metrics.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
