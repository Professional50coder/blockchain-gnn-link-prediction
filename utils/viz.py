"""
utils/viz.py — All Plotly visualisations: charts, network graph, PCA, architecture diagram.
"""
import logging
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import networkx as nx

from utils.theme import DARK, LIGHT
from utils.ml_utils import link_signals

logger = logging.getLogger(__name__)


def _p(dark: bool) -> dict:
    return DARK if dark else LIGHT


# ── Training loss ─────────────────────────────────────────────────────────

def plot_loss_curve(loss_history: np.ndarray, dark: bool = True) -> go.Figure:
    p = _p(dark)
    epochs = list(range(1, len(loss_history) + 1))
    best = int(np.argmin(loss_history))
    fig = go.Figure(go.Scatter(x=epochs, y=loss_history, mode="lines", line=dict(color=p["primary"], width=2.5),
                               hovertemplate="Epoch %{x}<br>Loss %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[epochs[0], epochs[best]], y=[loss_history[0], loss_history[best]], mode="markers+text", cliponaxis=False,
                             text=[f"  start {loss_history[0]:.3f}", f"lowest {loss_history[best]:.3f}"], textposition=["middle right", "bottom left"],
                             textfont=dict(color=p["text"], size=13), marker=dict(color=p["primary"], size=9, line=dict(color=p["card"], width=2)), hoverinfo="skip"))
    fig.update_layout(template=p["plotly"], height=380, showlegend=False, margin=dict(t=30, b=50, l=60, r=30),
                      xaxis=dict(title="Epoch", showgrid=False), yaxis=dict(title="Loss", rangemode="tozero"))
    return fig


# ── ROC curve ────────────────────────────────────────────────────────────

def plot_roc_curve(fpr, tpr, auc_score: float, dark: bool = True) -> go.Figure:
    p = _p(dark)
    best = int(np.argmax(np.array(tpr) - np.array(fpr)))  # Youden's J
    fig = go.Figure(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color=p["primary"], width=2.5),
                               hovertemplate="False alarms %{x:.3f}<br>Found %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=p["text_subtle"], width=1.5, dash="dash"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[fpr[best]], y=[tpr[best]], mode="markers+text", text=["  best threshold"], textposition="bottom right",
                             textfont=dict(color=p["text"], size=13), marker=dict(color=p["primary"], size=10, line=dict(color=p["card"], width=2)),
                             hovertemplate=f"False alarms {fpr[best]:.3f}<br>Found {tpr[best]:.3f}<extra></extra>"))
    fig.add_annotation(x=0.62, y=0.52, text="guessing, 0.5", showarrow=False, font=dict(color=p["text_muted"], size=13))
    fig.add_annotation(x=0.6, y=0.3, text=f"<b>{auc_score:.3f}</b> area under the curve", showarrow=False, font=dict(color=p["text"], size=16))
    fig.update_layout(template=p["plotly"], height=380, showlegend=False, margin=dict(t=30, b=50, l=60, r=30),
                      xaxis=dict(title="False positive rate", range=[-0.02, 1.02]), yaxis=dict(title="True positive rate", range=[-0.02, 1.04]))
    return fig


# ── Fraud distribution ────────────────────────────────────────────────────

def plot_fraud_distribution(fraud_df: pd.DataFrame, dark: bool = True) -> go.Figure:
    p = _p(dark)
    scores = fraud_df["risk_score"]
    n_low      = int((scores < 35).sum())
    n_medium   = int(((scores >= 35) & (scores < 60)).sum())
    n_high     = int(((scores >= 60) & (scores < 80)).sum())
    n_critical = int((scores >= 80).sum())

    fig = go.Figure()
    edges = np.arange(0, 101, 5)  # tier limits (35, 60, 80) fall on bin edges, so a bar never mixes two tiers
    for level, low, high, n in [("Low", 0, 35, n_low), ("Medium", 35, 60, n_medium), ("High", 60, 80, n_high), ("Critical", 80, 100, n_critical)]:
        bins = edges[(edges >= low) & (edges < high)]
        counts = [int(((scores >= e) & ((scores < e + 5) | (e == 95))).sum()) for e in bins]
        fig.add_trace(go.Bar(x=bins + 2.5, y=counts, width=4.6, name=f"{level} ({n})", marker=dict(color=p["risk"][level], cornerradius=4),
                             customdata=[f"{e} to {e + 5}" for e in bins],
                             hovertemplate="Score %{customdata}<br>%{y:,} wallets<extra>" + level + "</extra>"))
    fig.update_layout(template=p["plotly"], height=340, title="How the scores are spread", margin=dict(t=80, b=40, l=40, r=20),
                      legend=dict(orientation="h", y=1.14, x=0), xaxis=dict(title="Score", range=[0, 100], showgrid=False), yaxis_title="Wallets")
    return fig


# ── Network subgraph ──────────────────────────────────────────────────────

def create_network_subgraph(
    edges_df: pd.DataFrame, wallet_id: int, le, fraud_df: pd.DataFrame,
    max_connections: int = 25, layout: str = "spring", show_labels: bool = True,
    dark: bool = True,
) -> go.Figure | None:
    p = _p(dark)
    related = edges_df[
        (edges_df["from_id"] == wallet_id) | (edges_df["to_id"] == wallet_id)
    ].head(max_connections)
    if len(related) == 0:
        return None

    fraud_risk  = fraud_df.set_index("wallet_id")["risk_score"].to_dict() if "wallet_id" in fraud_df.columns else {}
    fraud_level = fraud_df.set_index("wallet_id")["risk_level"].to_dict() if "wallet_id" in fraud_df.columns else {}
    fraud_ids   = set(fraud_risk.keys())

    G = nx.DiGraph()
    for _, row in related.iterrows():
        G.add_edge(int(row["from_id"]), int(row["to_id"]))

    in_deg  = dict(G.in_degree())
    out_deg = dict(G.out_degree())
    pos = {
        "spring":   lambda: nx.spring_layout(G, seed=42, k=2.2),
        "kamada":   lambda: nx.kamada_kawai_layout(G),
        "circular": lambda: nx.circular_layout(G),
        "shell":    lambda: nx.shell_layout(G),
    }.get(layout, lambda: nx.spring_layout(G, seed=42))()

    out_ex, out_ey, in_ex, in_ey, int_ex, int_ey = [], [], [], [], [], []
    arrows = []
    for u, v in G.edges():
        x0, y0 = pos[u]; x1, y1 = pos[v]
        if   u == wallet_id: out_ex += [x0,x1,None]; out_ey += [y0,y1,None]
        elif v == wallet_id: in_ex  += [x0,x1,None]; in_ey  += [y0,y1,None]
        else:                int_ex += [x0,x1,None]; int_ey += [y0,y1,None]
        mx, my = (x0+x1)/2, (y0+y1)/2
        arrows.append(dict(x=x1, y=y1, ax=mx, ay=my, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=1.2,
                           arrowcolor=(p["primary"] if u==wallet_id else p["yellow"] if v==wallet_id else "rgba(148,163,184,0.35)")))

    def edge_trace(ex, ey, color, name):
        return go.Scatter(x=ex, y=ey, mode="lines", name=name,
                          line=dict(width=1.3, color=color), hoverinfo="none", showlegend=bool(ex))

    traces = [
        edge_trace(out_ex, out_ey, p["primary"], "Outgoing"),
        edge_trace(in_ex,  in_ey,  p["yellow"], "Incoming"),
        edge_trace(int_ex, int_ey, "rgba(148,163,184,0.2)", "Internal"),
    ]

    cats = {
        "center_fraud": {"color":p["risk"]["Critical"],"border":p["text"],"size":34,"label":"This wallet (flagged)"},
        "center":       {"color":p["primary"],"border":p["text"],"size":32,"label":"This wallet"},
        "fraud":        {"color":p["risk"]["Critical"],"border":p["card"],"size":22,"label":"Flagged"},
        "normal":       {"color":p["risk"]["Clean"],"border":p["card"],"size":14,"label":"Not flagged"},
    }
    cat_nodes: dict[str, list] = {k: [] for k in cats}
    for node in G.nodes():
        k = ("center_fraud" if node==wallet_id and node in fraud_ids else
             "center"       if node==wallet_id else
             "fraud"        if node in fraud_ids else "normal")
        cat_nodes[k].append(node)

    for cat, cfg in cats.items():
        nids = cat_nodes[cat]
        if not nids: continue
        xs, ys, hvr, sizes, syms = [], [], [], [], []
        for node in nids:
            x, y = pos[node]; xs.append(x); ys.append(y)
            try:    addr = le.inverse_transform([node])[0]
            except Exception: addr = f"ID {node}"
            rs = fraud_risk.get(node); rl = fraud_level.get(node,"Clean")
            hvr.append(
                f"<b>{addr[:22]}{'…' if len(addr)>22 else ''}</b>"
                f"<br>Wallet ID: {node}"
                f"<br>Risk Level: {rl}" + (f" · Score: {rs:.1f}/100" if rs else " · Score: —")
                + f"<br>Out-degree (sent txs): {out_deg.get(node,0)}"
                + f"<br>In-degree (recv txs): {in_deg.get(node,0)}"
                + f"<br>Total degree: {out_deg.get(node,0) + in_deg.get(node,0)}"
                + ("<br><b>The wallet you chose</b>" if node==wallet_id else "")
                + ("<br>Flagged as unusual" if (rs and rs > 0) else "")
            )
            sizes.append(cfg["size"] + min(int((in_deg.get(node,0)+out_deg.get(node,0))**0.5)*2,14))
            syms.append("star" if node==wallet_id else "circle")
        traces.append(go.Scatter(
            x=xs, y=ys,
            mode="markers+text" if show_labels else "markers",
            name=cfg["label"], hoverinfo="text", hovertext=hvr,
            text=[(le.inverse_transform([n])[0][:8]+"…" if show_labels else "") for n in nids],
            textposition="top center",
            textfont=dict(size=10, color=p["text_muted"], family="JetBrains Mono"),
            marker=dict(size=sizes, color=cfg["color"], symbol=syms,
                        line=dict(width=2, color=cfg["border"]), opacity=0.92),
            showlegend=True,
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        annotations=arrows,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(size=14, color=p["text_muted"])),
        hovermode="closest", template=p["plotly"],
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=600, margin=dict(t=60, b=20, l=20, r=20),
    )
    return fig


# ── PCA Embedding Space ───────────────────────────────────────────────────

def plot_pca_embeddings(
    coords: np.ndarray, sampled_ids: np.ndarray, fraud_df: pd.DataFrame, le,
    dark: bool = True, highlight_id: int = -1, mode_3d: bool = False,
) -> go.Figure:
    """Clean wallets stay grey in the background, so the flagged ones carry the colour. One trace per level, so the legend filters."""
    p = _p(dark)
    known = fraud_df.drop_duplicates("wallet_id").set_index("wallet_id")
    level = known["risk_level"].reindex(sampled_ids).fillna("Clean").to_numpy()
    score = known["risk_score"].reindex(sampled_ids).fillna(0).to_numpy()
    names = np.asarray(le.classes_)[sampled_ids]
    kind = go.Scatter3d if mode_3d else go.Scattergl
    dims = 3 if mode_3d else 2

    fig = go.Figure()
    for lv, size in [("Clean", 5), ("Low", 7), ("Medium", 8), ("High", 9), ("Critical", 11)]:
        at = level == lv
        hover = [f"<b>{n[:10]}…{n[-6:]}</b><br>Wallet {i}<br>" + ("Not flagged" if lv == "Clean" else f"{lv}, score {s:.0f}")
                 for n, i, s in zip(names[at], sampled_ids[at], score[at])]
        fig.add_trace(kind(**dict(zip("xyz", coords[at, :dims].T)), mode="markers", name="Not flagged" if lv == "Clean" else lv,
                           marker=dict(size=size * (.6 if mode_3d else 1), color=p["risk"][lv], opacity=.45 if lv == "Clean" else .95,
                                       line=dict(width=0 if lv == "Clean" else 1, color=p["card"])),
                           hovertext=hover, hoverinfo="text"))
    where = np.flatnonzero(sampled_ids == highlight_id)
    if len(where):
        fig.add_trace(kind(**dict(zip("xyz", coords[where, :dims].T)), mode="markers+text", name="Your wallet", text=[f"wallet {highlight_id}"],
                           textposition="top center", textfont=dict(color=p["text"], size=14), hoverinfo="skip",
                           marker=dict(size=8 if mode_3d else 18, color=p["text"], symbol="diamond", line=dict(width=2, color=p["card"]))))
    axis = {f"{a}axis": dict(title=f"Direction {i + 1}") for i, a in enumerate("xyz"[:dims])}
    fig.update_layout(template=p["plotly"], height=600, margin=dict(t=60, b=50, l=50, r=20),
                      legend=dict(orientation="h", y=1.09, x=0, itemsizing="constant", font=dict(size=14)),
                      **({"scene": axis} if mode_3d else axis))
    return fig


# ── Live animated architecture diagram (HTML/Canvas) ──────────────────────

def render_architecture_animation(dark: bool = True) -> str:
    """Return a self-contained HTML string with a fully animated GraphSAGE
    architecture diagram: particle flow, pulsing nodes, animated dashes,
    hover tooltips, and click-to-burst interaction."""
    df = 'true' if dark else 'false'
    p = _p(dark)
    bg = p['card']
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
html,body{{background:{bg};overflow:hidden;width:100%;height:100%}}
canvas{{display:block;cursor:crosshair}}
#tip{{position:fixed;background:{p['card2']};color:{p['text']};
      border:1px solid {p['border2']};border-radius:9px;padding:8px 12px;
      font:14px 'Segoe UI',sans-serif;pointer-events:none;
      white-space:pre;display:none;z-index:99;line-height:1.55;
      box-shadow:0 4px 20px rgba(0,0,0,.6)}}
#hdr{{position:absolute;top:10px;left:0;right:0;text-align:center;
      font:bold 12px -apple-system,'Inter',sans-serif;
      color:{'#8b949e' if dark else '#656d76'};letter-spacing:.06em;
      pointer-events:none;user-select:none}}
#hint{{position:absolute;bottom:8px;right:14px;
       font:9px -apple-system,sans-serif;color:{'#484f58' if dark else '#aaa'};
       pointer-events:none;user-select:none}}
</style></head>
<body>
<canvas id="c"></canvas>
<div id="tip"></div>
<script>
const DARK={df};
const BG='{bg}';
const PAL={{
  bg:BG,
  primary:'{p['primary']}',accent:'{p['accent']}',success:'{p['teal']}',warning:'{p['yellow']}',orange:'{p['pink']}',
  muted:'{p['text_muted']}',text:'{p['text']}',
}};

const LAYER_DEFS=[
  {{id:'input',    label:'Input',         subs:['8 facts','per wallet'],
    formula:'x ∈ ℝ⁸',              color:PAL.primary, n:6,
    detail:'8 values per wallet:\\n  • tx count, ETH sent, ETH received\\n  • average value, counterparties\\n  • active days, in/out degree'}},
  {{id:'sage1',    label:'Neighbours',  subs:['GraphSAGE layer','64 numbers'],
    formula:'h¹=σ(W¹·CONCAT(h⁰,MEAN(N)))', color:PAL.accent,   n:6,
    detail:'1-hop neighbourhood aggregation\\nEach wallet collects its\\ndirect counterparties\\' embeddings'}},
  {{id:'sage2',    label:'Two steps out',  subs:['GraphSAGE layer','64 numbers'],
    formula:'h²=σ(W²·CONCAT(h¹,MEAN(N)))', color:PAL.accent,   n:6,
    detail:'2-hop neighbourhood aggregation\\nNow sees the counterparties\\nof counterparties (depth-2)'}},
  {{id:'embed',    label:'Profile',     subs:['64 numbers','per wallet'],
    formula:'z = L2(h²) ∈ ℝ⁶⁴',   color:PAL.success, n:6,
    detail:'Final wallet representation\\n64-dimensional L2-normalised\\nvector used for anomaly scoring\\nand link prediction'}},
  {{id:'decoder',  label:'Decoder',       subs:['3 learned signals','sender to receiver'],
    formula:'s=match+sender+receiver',color:PAL.warning, n:3,
    detail:'3 learned signals:\\n  • pair match (sender · receiver)\\n  • sender activity\\n  • receiver activity'}},
  {{id:'output',   label:'Output',        subs:['Link score','0 to 1'],
    formula:'p = σ(score)',         color:PAL.orange,  n:1,
    detail:'Transaction link probability\\np → 1.0 = very likely link\\np → 0.0 = unlikely link\\nThreshold 0.5 for classification'}},
];

const canvas=document.getElementById('c');
const ctx=canvas.getContext('2d');
const tip=document.getElementById('tip');
let W=0,H=0,dpr=1,layers=[],particles=[],frame=0;
const BOX_W=74,NODE_R=9,PAD_X=92,PAD_TOP=44,PAD_BOT=60;
const NPART=100;

function hex2rgb(h){{
  const r=parseInt(h.slice(1,3),16),g=parseInt(h.slice(3,5),16),b=parseInt(h.slice(5,7),16);
  return [r,g,b];
}}
function rgba(h,a){{const[r,g,b]=hex2rgb(h);return`rgba(${{r}},${{g}},${{b}},${{a}})`;}}

function resize(){{
  dpr=window.devicePixelRatio||1;
  W=window.innerWidth;H=window.innerHeight;
  canvas.width=Math.round(W*dpr);canvas.height=Math.round(H*dpr);
  canvas.style.width=W+'px';canvas.style.height=H+'px';
  ctx.scale(dpr,dpr);
  buildLayout();
}}

function buildLayout(){{
  const usableW=W-PAD_X*2;
  const step=usableW/(LAYER_DEFS.length-1);
  const centerY=(H-PAD_TOP-PAD_BOT)/2+PAD_TOP;
  layers=LAYER_DEFS.map((def,i)=>{{
    const cx=PAD_X+i*step;
    const gap=Math.min(38,Math.max(24,(H-PAD_TOP-PAD_BOT-40)/(def.n)));
    const totalH=(def.n-1)*gap;
    const nodes=Array.from({{length:def.n}},(_,j)=>{{
      const x=cx,y=centerY-totalH/2+j*gap;
      return {{x,y,phase:Math.random()*Math.PI*2,active:0,flash:0}};
    }});
    return {{...def,cx,nodes,gap,step}};
  }});
  spawnAll();
}}

function spawnParticle(fromIdx){{
  const li=fromIdx!==undefined?fromIdx:Math.floor(Math.random()*(layers.length-1));
  if(li>=layers.length-1)return spawnParticle(0);
  const lA=layers[li],lB=layers[li+1];
  if(!lA||!lB)return;
  const nA=lA.nodes[Math.floor(Math.random()*lA.n)];
  const nB=lB.nodes[Math.floor(Math.random()*lB.n)];
  const speed=0.0045+Math.random()*0.0055;
  return {{
    x0:nA.x,y0:nA.y,x1:nB.x,y1:nB.y,
    t:Math.random(),speed,
    color:lA.color,r:1.8+Math.random()*1.6,
    alpha:0.65+Math.random()*0.35,
    trail:[],li,nBIdx:lB.nodes.indexOf(nB),
  }};
}}

function spawnAll(){{
  particles.length=0;
  for(let i=0;i<NPART;i++){{
    const p=spawnParticle();
    if(p)particles.push(p);
  }}
}}

let hoverLayer=-1,mx=-999,my=-999;
canvas.addEventListener('mousemove',e=>{{
  const r=canvas.getBoundingClientRect();
  mx=e.clientX-r.left;my=e.clientY-r.top;
  hoverLayer=-1;
  for(let i=0;i<layers.length;i++){{
    if(Math.abs(mx-layers[i].cx)<BOX_W/2+12){{hoverLayer=i;break;}}
  }}
  if(hoverLayer>=0){{
    const l=layers[hoverLayer];
    tip.style.display='block';
    tip.style.left=Math.min(mx+16,W-180)+'px';
    tip.style.top=Math.max(my-10,8)+'px';
    tip.textContent=l.label+'\\n\\n'+l.detail;
  }}else{{tip.style.display='none';}}
}});
canvas.addEventListener('mouseleave',()=>{{hoverLayer=-1;tip.style.display='none';}});
canvas.addEventListener('click',e=>{{
  const r=canvas.getBoundingClientRect();
  const cx=e.clientX-r.left;
  for(let i=0;i<layers.length-1;i++){{
    if(Math.abs(cx-layers[i].cx)<BOX_W/2+14){{
      for(let j=0;j<18;j++){{const p=spawnParticle(i);if(p){{p.t=0;particles.push(p);}}}}
      for(const n of layers[i].nodes){{n.flash=1;n.active=1;}}
      break;
    }}
  }}
}});

function rrect(x,y,w,h,r){{
  ctx.beginPath();
  ctx.moveTo(x+r,y);ctx.lineTo(x+w-r,y);
  ctx.arcTo(x+w,y,x+w,y+r,r);ctx.lineTo(x+w,y+h-r);
  ctx.arcTo(x+w,y+h,x+w-r,y+h,r);ctx.lineTo(x+r,y+h);
  ctx.arcTo(x,y+h,x,y+h-r,r);ctx.lineTo(x,y+r);
  ctx.arcTo(x,y,x+r,y,r);ctx.closePath();
}}

function draw(){{
  ctx.clearRect(0,0,W,H);
  ctx.fillStyle=BG;ctx.fillRect(0,0,W,H);

  /* dot grid */
  if(DARK){{
    for(let gx=22;gx<W;gx+=26)for(let gy=22;gy<H;gy+=26){{
      ctx.beginPath();ctx.arc(gx,gy,0.7,0,Math.PI*2);
      ctx.fillStyle='rgba(255,255,255,0.028)';ctx.fill();
    }}
  }}

  if(!layers.length){{requestAnimationFrame(draw);return;}}

  /* ── connection lines ───────────────────────────────────── */
  for(let i=0;i<layers.length-1;i++){{
    const lA=layers[i],lB=layers[i+1];
    for(const nA of lA.nodes)for(const nB of lB.nodes){{
      ctx.beginPath();ctx.moveTo(nA.x,nA.y);ctx.lineTo(nB.x,nB.y);
      ctx.strokeStyle=rgba(lA.color,hoverLayer===i?0.10:0.032);
      ctx.lineWidth=0.75;ctx.stroke();
    }}
  }}

  /* ── particles ──────────────────────────────────────────── */
  for(let i=particles.length-1;i>=0;i--){{
    const p=particles[i];
    p.t+=p.speed;
    if(p.t>=1){{
      /* activate destination node */
      const lB=layers[p.li+1];
      if(lB&&lB.nodes[p.nBIdx]){{
        const nd=lB.nodes[p.nBIdx];
        nd.active=Math.min(1,(nd.active||0)+0.45);
      }}
      particles.splice(i,1);
      const np=spawnParticle();if(np)particles.push(np);
      continue;
    }}
    const x=p.x0+(p.x1-p.x0)*p.t,y=p.y0+(p.y1-p.y0)*p.t;
    p.trail.push({{x,y}});if(p.trail.length>12)p.trail.shift();

    /* trail */
    for(let j=0;j<p.trail.length;j++){{
      const a=(j/p.trail.length)*p.alpha*0.38;
      const r=p.r*(0.3+0.7*j/p.trail.length);
      ctx.beginPath();ctx.arc(p.trail[j].x,p.trail[j].y,r,0,Math.PI*2);
      ctx.fillStyle=rgba(p.color,a);ctx.fill();
    }}
    /* outer glow */
    const g=ctx.createRadialGradient(x,y,0,x,y,p.r*4.5);
    g.addColorStop(0,rgba(p.color,p.alpha*0.35));
    g.addColorStop(1,rgba(p.color,0));
    ctx.beginPath();ctx.arc(x,y,p.r*4.5,0,Math.PI*2);
    ctx.fillStyle=g;ctx.fill();
    /* core */
    ctx.beginPath();ctx.arc(x,y,p.r,0,Math.PI*2);
    ctx.fillStyle=rgba(p.color,p.alpha);ctx.fill();
  }}

  /* ── layer boxes + nodes + labels ──────────────────────── */
  for(let i=0;i<layers.length;i++){{
    const l=layers[i];
    const isHov=hoverLayer===i;
    const pulse=0.5+0.5*Math.sin(frame*0.022+i*1.05);
    const minY=Math.min(...l.nodes.map(n=>n.y));
    const maxY=Math.max(...l.nodes.map(n=>n.y));
    const bx=l.cx-BOX_W/2,by=minY-NODE_R-18;
    const bh=(maxY-minY)+(NODE_R+18)*2;

    /* box shadow + fill */
    ctx.save();
    ctx.shadowBlur=isHov?28:12+pulse*9;
    ctx.shadowColor=rgba(l.color,.38);
    rrect(bx,by,BOX_W,bh,11);
    ctx.fillStyle=rgba(l.color,isHov?0.13:0.065);ctx.fill();
    ctx.strokeStyle=rgba(l.color,isHov?0.65:0.22+pulse*0.16);
    ctx.lineWidth=isHov?2:1.25;ctx.stroke();
    ctx.restore();

    /* nodes */
    for(const nd of l.nodes){{
      nd.active=Math.max(0,(nd.active||0)-0.018);
      nd.flash=Math.max(0,(nd.flash||0)-0.04);
      const np=0.5+0.5*Math.sin(frame*0.028+nd.phase);
      const act=nd.active||0;

      /* outer pulse ring */
      ctx.beginPath();ctx.arc(nd.x,nd.y,NODE_R+5+np*3.5+act*7,0,Math.PI*2);
      ctx.fillStyle=rgba(l.color,0.042+act*0.08+nd.flash*0.15);ctx.fill();

      /* flash ring on activation */
      if(nd.flash>0.05){{
        ctx.beginPath();ctx.arc(nd.x,nd.y,NODE_R+10+nd.flash*8,0,Math.PI*2);
        ctx.strokeStyle=rgba(l.color,nd.flash*0.5);ctx.lineWidth=1.2;ctx.stroke();
      }}

      /* body glow */
      ctx.save();
      ctx.shadowBlur=DARK?7+np*5:0;ctx.shadowBlur+=0*np;
      ctx.shadowColor=rgba(l.color,.75);
      ctx.beginPath();ctx.arc(nd.x,nd.y,NODE_R+act*2.5,0,Math.PI*2);
      const ng=ctx.createRadialGradient(nd.x-2.5,nd.y-2.5,1,nd.x,nd.y,NODE_R+act*2.5);
      ng.addColorStop(0,rgba(l.color,0.92+act*.08));
      ng.addColorStop(1,rgba(l.color,0.52));
      ctx.fillStyle=ng;ctx.fill();
      ctx.restore();

      /* highlight ring */
      ctx.beginPath();ctx.arc(nd.x,nd.y,NODE_R,0,Math.PI*2);
      ctx.strokeStyle=`rgba(255,255,255,${{DARK?0.18:0.1}})`;
      ctx.lineWidth=1;ctx.stroke();
    }}

    /* formula label above box */
    ctx.textAlign='center';
    ctx.fillStyle=PAL.text;
    ctx.font=`600 ${{W<800?12:15}}px 'Segoe UI',sans-serif`;
    ctx.fillText(l.label,l.cx,by-12);

    /* layer name + subs below box */
    const lby=by+bh+20;
    ctx.fillStyle=PAL.muted;
    ctx.font=`${{W<800?10:13}}px 'Segoe UI',sans-serif`;
    l.subs.forEach((s,si)=>ctx.fillText(s,l.cx,lby+si*17));
  }}

  /* ── animated dashed arrows between boxes ───────────────── */
  for(let i=0;i<layers.length-1;i++){{
    const x0=layers[i].cx+BOX_W/2+4,x1=layers[i+1].cx-BOX_W/2-4;
    const ay=(layers[i].nodes[0].y+layers[i].nodes[layers[i].n-1].y)/2;
    const pulse=0.5+0.5*Math.sin(frame*0.04+i*0.85);
    const col=layers[i].color;
    const dashOff=-(frame*1.1%16);

    /* animated dash line */
    ctx.save();
    ctx.setLineDash([5,5]);ctx.lineDashOffset=dashOff;
    ctx.beginPath();ctx.moveTo(x0,ay);ctx.lineTo(x1-9,ay);
    ctx.strokeStyle=rgba(col,0.32+pulse*0.22);ctx.lineWidth=1.4;ctx.stroke();
    ctx.restore();

    /* arrowhead */
    ctx.beginPath();
    ctx.moveTo(x1,ay);ctx.lineTo(x1-9,ay-4.5);ctx.lineTo(x1-9,ay+4.5);
    ctx.closePath();
    ctx.fillStyle=rgba(col,0.48+pulse*0.28);ctx.fill();
  }}

  frame++;
  requestAnimationFrame(draw);
}}

window.addEventListener('resize',()=>{{resize();}});
resize();draw();
</script></body></html>"""


# ── GNN Architecture Diagram ──────────────────────────────────────────────

def plot_architecture_diagram(dark: bool = True) -> go.Figure:
    """
    Draw an interactive GraphSAGE architecture diagram using Plotly shapes + scatter.
    """
    p = _p(dark)
    bg  = p["bg"]
    muted = p["text_muted"]

    # Layer definitions: (x, label, sublabel, color, num_nodes_to_draw, y_spread)
    layers = [
        {"x": 0,    "label": "Input",             "sub": "8 features\nactivity · value · degree",
         "color": p["primary"], "n": 2,  "spread": 1.4},
        {"x": 2.5,  "label": "GraphSAGE\nLayer 1","sub": "64 dims\nMEAN aggregation",
         "color": p["accent"],  "n": 9,  "spread": 0.55},
        {"x": 5.0,  "label": "GraphSAGE\nLayer 2","sub": "64 dims\nMEAN aggregation",
         "color": p["accent"],  "n": 9,  "spread": 0.55},
        {"x": 7.5,  "label": "Node\nEmbedding",   "sub": "64-dim vector\nrepresentation",
         "color": p["success"], "n": 9,  "spread": 0.55},
        {"x": 9.8,  "label": "Decoder\n(3 signals)","sub": "match · sender · receiver\nlearned, directed",
         "color": p["warning"], "n": 3,  "spread": 1.2},
        {"x": 11.8, "label": "Output",             "sub": "Link probability\n∈ [0, 1]",
         "color": p["yellow"],    "n": 1,  "spread": 0},
    ]

    fig = go.Figure()

    def _hex_to_rgba(hex_color: str, alpha: float) -> str:
        """Convert #rrggbb hex to rgba() string."""
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"

    # ── Background layer boxes ──────────────────────────────────────────
    box_w = 1.0
    for layer in layers:
        x0 = layer["x"] - box_w / 2
        x1 = layer["x"] + box_w / 2
        n  = layer["n"]
        y_half = (n - 1) * layer["spread"] / 2 + 0.8
        fig.add_shape(type="rect",
                      x0=x0, x1=x1, y0=-y_half - 0.4, y1=y_half + 0.4,
                      fillcolor=_hex_to_rgba(layer["color"], 0.10 if dark else 0.08),
                      line=dict(color=_hex_to_rgba(layer["color"], 0.35 if dark else 0.40), width=1.2),
                      layer="below")

    # ── Connection lines between adjacent layers ───────────────────────
    for i in range(len(layers) - 1):
        l1, l2 = layers[i], layers[i + 1]
        ys1 = (np.linspace(0, l1["n"]-1, l1["n"]) - (l1["n"]-1)/2) * l1["spread"]
        ys2 = (np.linspace(0, l2["n"]-1, l2["n"]) - (l2["n"]-1)/2) * l2["spread"]
        line_alpha = 0.06 if dark else 0.05
        for y1 in ys1:
            for y2 in ys2:
                fig.add_shape(type="line",
                              x0=l1["x"] + box_w/2, y0=y1,
                              x1=l2["x"] - box_w/2, y1=y2,
                              line=dict(color=_hex_to_rgba(l1["color"], line_alpha), width=0.8))

    # ── Layer nodes ─────────────────────────────────────────────────────
    for layer in layers:
        n = layer["n"]
        ys = (np.linspace(0, n-1, n) - (n-1)/2) * layer["spread"]
        hover_texts = [
            f"<b>{layer['label'].replace(chr(10),' ')}</b><br>{layer['sub'].replace(chr(10),'<br>')}"
        ] * n

        fig.add_trace(go.Scatter(
            x=[layer["x"]] * n, y=list(ys),
            mode="markers",
            marker=dict(
                size=22 if n <= 2 else (16 if n <= 4 else 11),
                color=layer["color"],
                line=dict(width=2, color=bg),
                opacity=0.95,
            ),
            hoverinfo="text", hovertext=hover_texts,
            showlegend=False,
        ))

    # ── Flow arrows between layers ───────────────────────────────────────
    for i in range(len(layers) - 1):
        l1, l2 = layers[i], layers[i + 1]
        fig.add_annotation(
            x=l2["x"] - box_w / 2 - 0.05,
            y=0,
            ax=l1["x"] + box_w / 2 + 0.05,
            ay=0,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=2, arrowsize=1.4,
            arrowwidth=2.5,
            arrowcolor=f"rgba({'88,166,255' if dark else '9,105,218'},0.55)",
        )

    # ── Layer name labels below ──────────────────────────────────────────
    for layer in layers:
        n = layer["n"]
        y_bottom = -(n - 1) * layer["spread"] / 2 - 1.4
        fig.add_annotation(
            x=layer["x"], y=y_bottom - 0.1,
            text=f"<b>{layer['label']}</b>",
            font=dict(size=11, color=layer["color"], family="Hanken Grotesk"),
            showarrow=False, yanchor="top", align="center",
        )
        fig.add_annotation(
            x=layer["x"], y=y_bottom - 0.75,
            text=layer["sub"],
            font=dict(size=8.5, color=muted, family="Hanken Grotesk"),
            showarrow=False, yanchor="top", align="center",
        )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=460,
        margin=dict(t=20, b=130, l=20, r=20),
        showlegend=False,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   range=[-0.8, 12.8]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   range=[-6.5, 4.5]),
        hovermode="closest",
    )
    return fig


# ── Decoder breakdown ─────────────────────────────────────────────────────

def plot_decoder_signals(emb_a: np.ndarray, emb_b: np.ndarray, dec: dict, dark: bool = True) -> go.Figure:
    """The trained decoder's three contributions (sender a -> receiver b): blue raises the score, grey lowers it."""
    p = _p(dark)
    signals = link_signals(emb_a, emb_b, dec)
    values = list(signals.values())
    fig = go.Figure(go.Bar(
        x=values, y=list(signals), orientation="h", width=0.5, cliponaxis=False,
        marker=dict(color=[p["primary"] if x >= 0 else p["risk"]["Clean"] for x in values], cornerradius=4),
        text=[f"{x:+.2f}" for x in values], textposition="outside", textfont=dict(color=p["text"], size=14),
        customdata=["(W_s·h_u + b_s) · (W_r·h_v + b_r)", "w_s·h_u + c_s", "w_r·h_v + c_r"],
        hovertemplate="%{y}: %{x:+.3f}<br>%{customdata}<extra></extra>"))
    reach = max(4.0, *(abs(x) for x in values)) * 1.25
    fig.update_layout(template=p["plotly"], height=260, margin=dict(t=20, b=50, l=130, r=30),
                      xaxis=dict(title="Lowers the score  |  raises the score", range=[-reach, reach], zeroline=True, zerolinewidth=2),
                      yaxis=dict(autorange="reversed", showgrid=False, tickfont=dict(color=p["text"], size=14)))
    return fig


# ── Transaction timeline ──────────────────────────────────────────────────

def plot_transaction_timeline(tx_df: pd.DataFrame, dark: bool = True) -> go.Figure:
    """Bubble timeline of recent transactions by block number."""
    p = _p(dark)
    if tx_df.empty or "Block" not in tx_df.columns:
        return go.Figure()

    df = tx_df.copy()
    df["Colour"] = df["Status"].map({"✅": p["success"], "❌": p["danger"]}).fillna(p["primary"])
    df["Size"]   = df["Value (ETH)"].apply(lambda v: max(8, min(30, int(v * 200 + 8))))

    fig = go.Figure()
    for status, grp in df.groupby("Status"):
        col = p["success"] if status == "✅" else p["danger"]
        fig.add_trace(go.Scatter(
            x=grp["Block"], y=[0.5] * len(grp),
            mode="markers+text",
            marker=dict(size=grp["Size"], color=col, opacity=0.8,
                        line=dict(width=1.5, color="rgba(255,255,255,0.2)")),
            text=grp["Value (ETH)"].apply(lambda v: f"{v:.4f}" if v > 0 else ""),
            textfont=dict(size=7, color=p["text_muted"]),
            textposition="top center",
            hovertext=grp.apply(
                lambda r: (
                    f"<b>Block {r['Block']}</b><br>"
                    f"To: {str(r['To'])[:16]}…<br>"
                    f"Value: {r['Value (ETH)']:.6f} ETH<br>"
                    f"Gas: {r.get('Gas (Gwei)', '—')} Gwei<br>"
                    f"Status: {r.get('Status','—')}<br>"
                    f"Protocol: {r.get('Protocol','—')}<br>"
                    f"<i style='font-size:10px;'>Bubble size ∝ ETH value</i>"
                ), axis=1),
            hoverinfo="text",
            name=f"{'Success' if status=='✅' else 'Failed'}",
        ))

    fig.update_layout(
        template=p["plotly"], height=220,
        xaxis_title="Block Number",
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, range=[0, 1]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=20, b=40, l=10, r=10),
        title=dict(text="Transaction Timeline (bubble size ∝ ETH value)",
                   font=dict(size=11, color=p["text_muted"])),
    )
    return fig


# ── Event log chart ───────────────────────────────────────────────────────

def plot_event_log_chart(events_df: pd.DataFrame, dark: bool = True) -> go.Figure:
    """Bar chart of event counts by block range (histogram)."""
    p = _p(dark)
    if events_df.empty or "Block" not in events_df.columns:
        return go.Figure()

    fig = go.Figure()
    for direction, col in [("Received", p["success"]), ("Sent", p["primary"])]:
        grp = events_df[events_df["Direction"] == direction]
        if grp.empty: continue
        fig.add_trace(go.Histogram(
            x=grp["Block"], nbinsx=30,
            name=direction,
            marker_color=col, opacity=0.8,
        ))
    fig.update_layout(
        barmode="overlay",
        template=p["plotly"], height=240,
        xaxis_title="Block Number", yaxis_title="Transfer Events",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=20, b=40, l=40, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        title=dict(text="ERC-20 Transfer Event Distribution",
                   font=dict(size=11, color=p["text_muted"])),
    )
    return fig


# ── Degree distribution ───────────────────────────────────────────────────

def plot_degree_distributions(edges_df: pd.DataFrame, dark: bool = True) -> tuple[go.Figure, go.Figure]:
    p = _p(dark)

    def draw(column, word):
        degree = edges_df.groupby(column).size()
        cap = max(12, int(np.percentile(degree, 99)))
        count = degree.value_counts().sort_index()
        count = count[count.index <= cap]
        fig = go.Figure()
        for name, part, color in [("10 or fewer", count[count.index <= 10], p["primary"]), ("Hubs, more than 10", count[count.index > 10], p["yellow"])]:
            fig.add_trace(go.Bar(x=part.index, y=part, name=name, marker=dict(color=color, cornerradius=3),
                                 hovertemplate=f"{word} %{{x}}: %{{y:,}} wallets<extra></extra>"))
        beyond = int((degree > cap).sum())
        fig.update_layout(template=p["plotly"], height=340, title=dict(text=f"Transfers {word.lower()} per wallet", font=dict(size=16, color=p["text"]), x=0.02),
                          margin=dict(t=80, b=60, l=60, r=20), bargap=.15, legend=dict(orientation="h", y=1.14, x=0),
                          xaxis=dict(title=f"Transfers {word.lower()} ({beyond:,} wallets lie beyond {cap}, up to {degree.max():,})", showgrid=False),
                          yaxis=dict(title="Wallets, log scale", type="log", dtick=1))
        return fig

    return draw("from_id", "Sent"), draw("to_id", "Received")


