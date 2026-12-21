"""Paper experiments: six wallet features, five baselines, GraphSAGE and an ablation, over several seeds.

Everything is computed from TRAIN edges only. Epoch and F1 threshold are chosen on validation, never on test.

    python paper_experiments.py                  # both splits, 3 seeds -> paper_results.json / .md
    python paper_experiments.py --epochs 5 --seeds 1 --out smoke   # quick check that it runs

"paper_spec" follows the paper's text literally (min-max features, L2, plain dot product).
"enhanced" changes three things:
  1. log + standardised features, with in/out degree added to the paper's six
  2. a directed decoder: separate sender and receiver projections, so score(u,v) != score(v,u)
  3. cross-fitting: each epoch supervises one fold of the train edges, with features and message passing
     built from the other folds, so a supervised edge never contributes to its own inputs (as at test time)

Two controls guard against reading too much into ROC-AUC with uniform random negatives. A wallet with no train
edge is in the graph only because it has a held-out edge, so "unseen wallet" alone hints at a positive.
  - feature_gbdt: gradient boosting on the two wallets' features, no graph
  - matched AUC: negatives are the test edges with receivers shuffled, so senders and receivers have the same
    distribution in both classes and only knowing WHO pays WHOM helps (0.5 = no such knowledge)
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

LR, FOLDS, EVAL_EVERY = 0.01, 5, 5
BASE = dict(kind="sage", layers=2, dim=64, l2=True, directed=True, scale="log", crossfit=True)
CONFIGS = {
    "paper_spec": dict(BASE, directed=False, scale="minmax", crossfit=False),
    "enhanced": BASE,
    "gcn": dict(BASE, kind="gcn"),
    "gat": dict(BASE, kind="gat"),
    "ablate_1_layer": dict(BASE, layers=1),
    "ablate_3_layers": dict(BASE, layers=3),
    "ablate_dim_32": dict(BASE, dim=32),
    "ablate_dim_128": dict(BASE, dim=128),
    "ablate_no_l2": dict(BASE, l2=False),
    "ablate_dot_decoder": dict(BASE, directed=False),
    "ablate_minmax_features": dict(BASE, scale="minmax"),
    "ablate_no_crossfit": dict(BASE, crossfit=False),
}


# --- data -----------------------------------------------------------------------------------------
def load(csv):
    d = pd.read_csv(csv).dropna(subset=["from_address", "to_address"])
    d = d[d.from_address != d.to_address]
    codes, uniq = pd.factorize(pd.concat([d.from_address, d.to_address]))
    n, s, t = len(uniq), codes[:len(d)].astype("int64"), codes[len(d):].astype("int64")
    ts = pd.to_datetime(d.block_timestamp, utc=True)
    tx = pd.DataFrame({"s": s, "t": t, "key": s * n + t, "eth": pd.to_numeric(d.value).to_numpy(float) / 1e18,
                       "day": pd.factorize(ts.dt.date)[0], "ts": ts.to_numpy()})
    return tx, n


def split_edges(tx, mode, rng):
    """70/15/15 over unique directed edges, encoded as sender * n + receiver."""
    first = tx.groupby("key").ts.min()
    keys = first.index.to_numpy()
    order = rng.permutation(len(keys)) if mode == "random" else np.argsort(first.to_numpy(), kind="stable")
    keys, m = keys[order], int(0.15 * len(keys))
    return keys[:-2 * m], keys[-2 * m:-m], keys[-m:]


def sample_negatives(k, n, existing, rng):
    out = np.empty(0, "int64")
    while len(out) < k:
        a, b = rng.integers(0, n, k + 500), rng.integers(0, n, k + 500)
        q = a * n + b
        out = np.r_[out, q[(a != b) & ~np.isin(q, existing)]]
    return out[:k]


def matched_negatives(pos, n, existing, rng):
    """Shuffle receivers among the positive edges; pairs that are real edges or self-loops are redrawn."""
    out = np.empty(0, "int64")
    while len(out) < len(pos):
        a, b = rng.choice(pos // n, len(pos)), rng.choice(pos % n, len(pos))
        q = a * n + b
        out = np.r_[out, q[(a != b) & ~np.isin(q, existing)]]
    return out[:len(pos)]


def wallet_features(tx, keys, n, scale):
    """Paper features from transactions on `keys` only:
    [tx_count, eth_sent, eth_recv, avg_tx_val, counterparties, active_days] (+ out/in degree if log)."""
    f = tx[tx.key.isin(keys)]
    s, t, v = f.s.to_numpy(), f.t.to_numpy(), f.eth.to_numpy()
    a, b, day = np.r_[s, t], np.r_[t, s], np.r_[f.day, f.day]
    count = np.bincount(a, minlength=n).astype(float)
    sent, recv = np.bincount(s, v, n), np.bincount(t, v, n)
    peers = np.bincount(np.unique(a * n + b) // n, minlength=n)
    days = np.bincount(np.unique(a * 100_000 + day) // 100_000, minlength=n)
    x = np.stack([count, sent, recv, (sent + recv) / np.maximum(count, 1), peers, days], 1)
    if scale == "minmax":
        return (x - x.min(0)) / np.maximum(x.max(0) - x.min(0), 1e-12)
    u = np.unique(keys)
    x = np.log1p(np.c_[x, np.bincount(u // n, minlength=n), np.bincount(u % n, minlength=n)])
    return (x - x.mean(0)) / np.maximum(x.std(0), 1e-12)


# --- models ---------------------------------------------------------------------------------------
class Graph:
    """Features and undirected message passing built from one set of directed edges."""
    def __init__(self, tx, keys, n, scale):
        self.x = torch.tensor(wallet_features(tx, keys, n, scale), dtype=torch.float)
        und = np.unique(np.r_[keys, (keys % n) * n + keys // n])
        self.dst, self.src = torch.as_tensor(und // n), torch.as_tensor(und % n)
        deg = torch.bincount(self.dst, minlength=n).float()
        me = torch.arange(n)
        sparse = lambda i, j, w: torch.sparse_coo_tensor(torch.stack([i, j]), w, (n, n), check_invariants=False).coalesce()
        self.mean = sparse(self.dst, self.src, 1 / deg[self.dst])
        self.dl, self.sl = torch.cat([self.dst, me]), torch.cat([self.src, me])
        self.gcn = sparse(self.dl, self.sl, ((deg[self.dl] + 1) * (deg[self.sl] + 1)) ** -0.5)


class GATLayer(torch.nn.Module):
    def __init__(self, i, o, heads=4):
        super().__init__()
        self.h, self.w = heads, torch.nn.Linear(i, o, bias=False)
        self.a_dst, self.a_src = (torch.nn.Parameter(torch.randn(heads, o // heads) * 0.1) for _ in range(2))

    def forward(self, x, g):
        n, z = len(x), self.w(x).view(len(x), self.h, -1)
        e = F.leaky_relu((z * self.a_dst).sum(-1)[g.dl] + (z * self.a_src).sum(-1)[g.sl], 0.2)
        top = torch.full((n, self.h), -1e9).scatter_reduce(0, g.dl[:, None].expand_as(e), e.detach(), "amax")
        w = (e - top[g.dl]).exp()
        w = w / torch.zeros(n, self.h).index_add(0, g.dl, w)[g.dl]
        return torch.zeros_like(z).index_add(0, g.dl, z[g.sl] * w[..., None]).flatten(1)


class Net(torch.nn.Module):
    def __init__(self, inp, c):
        super().__init__()
        self.c, d = c, c["dim"]
        dims = [inp] + [d] * c["layers"]
        make = {"sage": lambda i: torch.nn.Linear(2 * i, d), "gcn": lambda i: torch.nn.Linear(i, d),
                "gat": lambda i: GATLayer(i, d)}[c["kind"]]
        self.layers = torch.nn.ModuleList(make(i) for i in dims[:-1])
        if c["directed"]:
            self.send, self.recv = torch.nn.Linear(d, d), torch.nn.Linear(d, d)
            self.b_send, self.b_recv = torch.nn.Linear(d, 1), torch.nn.Linear(d, 1)

    def forward(self, g):
        h = g.x
        for i, l in enumerate(self.layers):
            h = F.relu(h) if i else h
            if self.c["kind"] == "sage":
                h = l(torch.cat([h, torch.sparse.mm(g.mean, h)], 1))
            elif self.c["kind"] == "gcn":
                h = torch.sparse.mm(g.gcn, l(h))
            else:
                h = l(h, g)
        return F.normalize(h, dim=1) if self.c["l2"] else h

    def score(self, z, keys):
        n = len(z)
        u, v = z[torch.as_tensor(keys // n)], z[torch.as_tensor(keys % n)]
        if not self.c["directed"]:
            return (u * v).sum(1)
        return (self.send(u) * self.recv(v)).sum(1) + (self.b_send(u) + self.b_recv(v)).squeeze(1)


def train_gnn(c, graphs, train, negs, val, test, epochs, seed):
    """graphs = (full train graph, [(fold graph, supervised edges), ...])
    Returns validation scores, test scores and model at the best validation epoch, plus the loss history."""
    torch.manual_seed(seed)
    full, folds = graphs
    net = Net(full.x.shape[1], c)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    best, state, losses = (-1, None, None), None, []
    y = np.r_[np.ones(len(val) // 2), np.zeros(len(val) // 2)]
    for ep in range(1, epochs + 1):
        g, pos = folds[ep % len(folds)] if c["crossfit"] else (full, train)
        q = np.r_[pos, negs(len(pos))]
        lab = torch.cat([torch.ones(len(pos)), torch.zeros(len(pos))])
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(net.score(net(g), q), lab)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if ep % EVAL_EVERY == 0 or ep == epochs:
            with torch.no_grad():
                z = net(full)
                sv, st = net.score(z, val).numpy(), net.score(z, test).numpy()
            auc = roc_auc_score(y, sv)
            if auc > best[0]:
                best, state = (auc, sv, st), {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return best[1], best[2], net, losses


def node2vec_mlp(train, n, negs, val, test, seed, rng, dim=64, walks=5, length=10, window=3):
    """node2vec with p=q=1 (uniform walks), skip-gram with negative sampling, then an MLP on [u, v]."""
    torch.manual_seed(seed)
    und = np.unique(np.r_[train, (train % n) * n + train // n])
    nbr, ptr = und % n, np.searchsorted(und // n, np.arange(n + 1))
    deg = np.diff(ptr)
    w = [np.tile(np.flatnonzero(deg), walks)]
    for _ in range(length - 1):
        w.append(nbr[ptr[w[-1]] + (rng.random(len(w[-1])) * deg[w[-1]]).astype(int)])
    w = np.stack(w, 1)
    a = np.concatenate([w[:, :-k].ravel() for k in range(1, window + 1)])
    b = np.concatenate([w[:, k:].ravel() for k in range(1, window + 1)])
    a, b = torch.as_tensor(np.r_[a, b]), torch.as_tensor(np.r_[b, a])
    emb, ctx = (torch.nn.Embedding(n, dim, sparse=True) for _ in range(2))
    torch.nn.init.normal_(emb.weight, std=0.1); torch.nn.init.zeros_(ctx.weight)
    opt = torch.optim.SparseAdam([*emb.parameters(), *ctx.parameters()], lr=LR)
    for i in torch.randperm(len(a)).split(16384):
        opt.zero_grad()
        e = emb(a[i])
        neg = torch.einsum("bd,bkd->bk", e, ctx(torch.randint(0, n, (len(i), 5))))
        (-F.logsigmoid((e * ctx(b[i])).sum(1)).mean() - F.logsigmoid(-neg).sum(1).mean()).backward()
        opt.step()
    z = emb.weight.detach()
    pair = lambda q: torch.cat([z[torch.as_tensor(q // n)], z[torch.as_tensor(q % n)]], 1)
    mlp = torch.nn.Sequential(torch.nn.Linear(2 * dim, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(mlp.parameters(), lr=LR)
    lab = torch.cat([torch.ones(len(train)), torch.zeros(len(train))])
    best, y = (-1, None, None), np.r_[np.ones(len(val) // 2), np.zeros(len(val) // 2)]
    for _ in range(50):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(mlp(pair(np.r_[train, negs(len(train))])).squeeze(1), lab).backward()
        opt.step()
        with torch.no_grad():
            sv, st = mlp(pair(val)).squeeze(1).numpy(), mlp(pair(test)).squeeze(1).numpy()
        if (auc := roc_auc_score(y, sv)) > best[0]:
            best = (auc, sv, st)
    return best[1], best[2]


def feature_gbdt(graphs, negs, val, test, n, seed):
    pair = lambda g, q: np.c_[g.x.numpy()[q // n], g.x.numpy()[q % n]]
    full, folds = graphs
    X, y = [], []
    for g, pos in folds:
        X.append(pair(g, np.r_[pos, negs(len(pos))]))
        y.append(np.r_[np.ones(len(pos)), np.zeros(len(pos))])
    m = HistGradientBoostingClassifier(random_state=seed).fit(np.concatenate(X), np.concatenate(y))
    return m.decision_function(pair(full, val)), m.decision_function(pair(full, test))


def heuristics(train, n, q):
    a, b = q // n, q % n
    und = np.unique(np.r_[train, (train % n) * n + train // n])
    A = sp.csr_matrix((np.ones(len(und)), (und // n, und % n)), (n, n))
    common = A[a].multiply(A[b]).tocsr()
    w = 1 / np.log(np.maximum(np.asarray(A.sum(1)).ravel(), 2))
    out, inn = np.bincount(train // n, minlength=n), np.bincount(train % n, minlength=n)
    return {"common_neighbors": np.asarray(common.sum(1)).ravel(), "adamic_adar": common.dot(w),
            "degree_baseline": np.log1p(out[a]) + np.log1p(inn[b])}


def metrics(sv, st):
    """AUC, AP, F1 at the threshold that maximises F1 on validation, and AUC on matched negatives.
    `st` holds test positives, uniform negatives and matched negatives, a third each."""
    m = len(st) // 3
    matched, st = np.r_[st[:m], st[2 * m:]], st[:2 * m]
    yv, yt = (np.r_[np.ones(len(s) // 2), np.zeros(len(s) // 2)] for s in (sv, st))
    p, r, th = precision_recall_curve(yv, sv)
    cut = th[np.argmax((2 * p * r / np.maximum(p + r, 1e-12))[:-1])]
    return [float(roc_auc_score(yt, st)), float(average_precision_score(yt, st)), float(f1_score(yt, st >= cut)),
            float(roc_auc_score(yt, matched))]


# --- driver ---------------------------------------------------------------------------------------
def run(job):
    csv, mode, seed, epochs = job
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    tx, n = load(csv)
    train, va, te = split_edges(tx, mode, rng)
    existing = np.unique(tx.key)
    negs = lambda k: sample_negatives(k, n, existing, rng)
    val, test = np.r_[va, negs(len(va))], np.r_[te, negs(len(te)), matched_negatives(te, n, existing, rng)]
    parts = np.array_split(rng.permutation(train), FOLDS)
    graphs = {s: (Graph(tx, train, n, s), [(Graph(tx, np.setdiff1d(train, p), n, s), p) for p in parts])
              for s in ("log", "minmax")}
    hv, ht = heuristics(train, n, val), heuristics(train, n, test)
    res = {k: metrics(hv[k], ht[k]) for k in hv}
    res["node2vec_mlp"] = metrics(*node2vec_mlp(train, n, negs, val, test, seed, rng))
    res["feature_gbdt"] = metrics(*feature_gbdt(graphs["log"], negs, val, test, n, seed))
    for name, c in CONFIGS.items():
        res[name] = metrics(*train_gnn(c, graphs[c["scale"]], train, negs, val, test, epochs, seed)[:2])
    print(f"done {mode} seed {seed}", flush=True)
    return mode, seed, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="ethereum_transactions.csv")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="paper_results")
    a = ap.parse_args()
    jobs = [(a.csv, m, s, a.epochs) for m in ("random", "temporal") for s in range(a.seeds)]
    with ProcessPoolExecutor(a.workers) as ex:
        runs = list(ex.map(run, jobs))
    out, md = {"epochs": a.epochs, "seeds": a.seeds, "metrics": ["roc_auc", "avg_precision", "f1", "roc_auc_matched_negatives"]}, []
    for mode in ("random", "temporal"):
        rs = [r for m, _, r in runs if m == mode]
        out[mode] = {k: {"mean": np.mean([r[k] for r in rs], 0).round(4).tolist(),
                         "std": np.std([r[k] for r in rs], 0).round(4).tolist()} for k in rs[0]}
        md += [f"### {mode} split ({a.seeds} seeds, mean ± std)", "", "| Method | ROC-AUC | Avg. precision | F1 | Matched ROC-AUC |", "|---|---|---|---|---|"]
        md += [f"| {k} | " + " | ".join(f"{x:.3f} ± {s:.3f}" for x, s in zip(v["mean"], v["std"])) + " |" for k, v in out[mode].items()]
        md.append("")
    json.dump(out, open(a.out + ".json", "w"), indent=2)
    open(a.out + ".md", "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md).replace("±", "+-"))


if __name__ == "__main__":
    main()
