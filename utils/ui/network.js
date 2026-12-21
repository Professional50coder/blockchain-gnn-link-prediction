// Live wallet network: wallets push apart, transfers pull them together. Drag to move, click to look at another wallet.
export default function ({ parentElement, data, setTriggerValue }) {
  const root = parentElement.querySelector('.net'), cv = root.querySelector('canvas'), g = cv.getContext('2d'), tip = root.querySelector('.tip');
  const S = root.state ||= { N: [], L: [], hot: -1, hold: -1, heat: 0, clock: 0, px: 0, py: 0 };
  const C = data.colors, quiet = matchMedia('(prefers-reduced-motion: reduce)').matches;
  Object.assign(S, { C, labels: data.labels, height: data.height, send: setTriggerValue });
  for (const [k, v] of Object.entries({ card: C.card, ink: C.ink, soft: C.soft, line: C.line })) root.style.setProperty('--' + k, v);

  const key = JSON.stringify([data.nodes, data.links]);
  if (S.key !== key) {
    S.key = key; S.hot = S.hold = -1; S.heat = 1; S.scale = 0; tip.style.opacity = 0;
    const seen = [0, 0, 0], total = [0, 1, 2].map(h => data.nodes.filter(n => n.hop === h).length);
    S.N = data.nodes.map(n => {
      const turn = seen[n.hop]++ / total[n.hop] * Math.PI * 2 + n.hop, far = n.hop * 130;
      return { ...n, x: Math.cos(turn) * far, y: Math.sin(turn) * far, vx: 0, vy: 0, r: n.hop ? Math.min(20, 5 + Math.sqrt(n.degree) * .7) : 24 };
    });
    S.L = data.links;
    S.near = S.N.map((_, i) => new Set(S.L.flatMap(([a, b]) => a === i ? [b] : b === i ? [a] : [])));
    const legend = root.querySelector('ul'), item = (text, color, way) => {
      const li = document.createElement('li'), i = document.createElement('i');
      i.style.setProperty('--c', color); if (way) i.className = 'way'; li.append(i, text); legend.append(li);
    };
    legend.replaceChildren();
    item('Sent by this wallet', C.out, 1); item('Received', C.in, 1);
    if (S.L.some(([a, b]) => a && b)) item('Between others', C.other, 1);
    for (const [level, color] of Object.entries(C.risk)) if (data.nodes.some(n => n.level === level)) item(level === 'Clean' ? 'Not flagged' : level, color);
    root.querySelector('p').textContent = data.note;
    cv.setAttribute('aria-label', data.note);
  }

  const push = () => {  // one step of the layout
    const { N, L } = S, k = S.heat;
    for (let i = 0; i < N.length; i++) for (let j = i + 1; j < N.length; j++) {
      const a = N[i], b = N[j], dx = a.x - b.x || .1, dy = a.y - b.y || .1, d2 = Math.max(90, dx * dx + dy * dy), f = 2600 / d2 * k / Math.sqrt(d2);
      a.vx += dx * f; a.vy += dy * f; b.vx -= dx * f; b.vy -= dy * f;
    }
    L.forEach(([i, j], n) => {
      const a = N[i], b = N[j], dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1, rest = 95 + (n * 37 % 5) * 22, f = (d - rest) / d * .045 * k;
      a.vx += dx * f; a.vy += dy * f; b.vx -= dx * f; b.vy -= dy * f;
    });
    N.forEach((n, i) => {
      n.vx -= n.x * .002 * k; n.vy -= n.y * .014 * k;
      if (i && i !== S.hold) { n.x += n.vx; n.y += n.vy; }  // the chosen wallet stays in the middle
      n.vx *= .82; n.vy *= .82;
    });
    S.heat *= .992;
  };
  const fit = snap => {
    const w = cv.clientWidth, h = S.height;
    let mx = 60, my = 60;
    S.N.forEach(n => { mx = Math.max(mx, Math.abs(n.x) + n.r); my = Math.max(my, Math.abs(n.y) + n.r); });
    const want = Math.min(1.7, (w / 2 - 34) / mx, (h / 2 - 30) / my);
    S.scale = snap || !S.scale ? want : S.scale + (S.hold < 0 ? (want - S.scale) * .08 : 0);
  };
  const at = n => [cv.clientWidth / 2 + n.x * S.scale, S.height / 2 + n.y * S.scale];
  const draw = () => {
    const { N, L, C, hot } = S, w = cv.clientWidth;
    g.clearRect(0, 0, w, S.height);
    const most = Math.max(...L.map(l => l[2]), 1), size = n => n.r * Math.min(1, Math.max(.55, S.scale));
    L.forEach(([i, j, count], n) => {
      const [ax, ay] = at(N[i]), [bx, by] = at(N[j]), d = Math.hypot(bx - ax, by - ay) || 1, bow = Math.min(26, d * .12);
      const cx = (ax + bx) / 2 - (by - ay) / d * bow, cy = (ay + by) / 2 + (bx - ax) / d * bow, lit = hot < 0 || hot === i || hot === j;
      const on = q => [(1 - q) ** 2 * ax + 2 * q * (1 - q) * cx + q * q * bx, (1 - q) ** 2 * ay + 2 * q * (1 - q) * cy + q * q * by];
      const color = i === 0 ? C.out : j === 0 ? C.in : C.other;
      g.globalAlpha = lit ? (i && j ? .55 : .75) : .1;
      g.strokeStyle = g.fillStyle = color;
      g.lineWidth = 1.2 + 4 * Math.sqrt((count - 1) / most);
      g.beginPath(); g.moveTo(ax, ay); g.quadraticCurveTo(cx, cy, bx, by); g.stroke();
      const [tx, ty] = on(Math.max(.5, 1 - (size(N[j]) + 3) / d)), turn = Math.atan2(by - cy, bx - cx), s = 7 + g.lineWidth;
      g.beginPath(); g.moveTo(tx, ty); g.lineTo(tx - Math.cos(turn - .42) * s, ty - Math.sin(turn - .42) * s); g.lineTo(tx - Math.cos(turn + .42) * s, ty - Math.sin(turn + .42) * s); g.fill();
      const q = (S.clock * .35 + n * .381) % 1.6;
      if (!quiet && q < 1 && lit) { g.globalAlpha = Math.sin(q * Math.PI); g.beginPath(); g.arc(...on(q), 3.2, 0, 7); g.fill(); }
    });
    N.forEach((n, i) => {
      const [x, y] = at(n), r = size(n), lit = hot < 0 || hot === i || S.near[hot].has(i);
      g.globalAlpha = lit ? 1 : .18;
      g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = C.risk[n.level]; g.fill();
      g.lineWidth = 2; g.strokeStyle = C.card; g.stroke();
      if (!i || i === hot) { g.beginPath(); g.arc(x, y, r + 5 + (i || quiet ? 0 : Math.sin(S.clock * 2.6) * 2), 0, 7); g.strokeStyle = C.ink; g.stroke(); }
    });
    if (S.labels) {  // biggest wallets first; a label that would touch another one is left out
      const used = [];
      g.font = '500 12px "JetBrains Mono",monospace'; g.textAlign = 'center'; g.textBaseline = 'bottom';
      N.map((n, i) => [n, i]).sort((a, b) => a[0].hop - b[0].hop || b[0].r - a[0].r).forEach(([n, i]) => {
        const [x, y] = at(n), top = y - size(n) - (i ? 4 : 10), box = [x - 36, top - 15, x + 36, top + 1];
        if (box[0] < 0 || box[2] > w || used.some(u => box[0] < u[2] && box[2] > u[0] && box[1] < u[3] && box[3] > u[1])) return;
        used.push(box);
        g.globalAlpha = hot < 0 || hot === i || S.near[hot].has(i) ? 1 : .15;
        g.lineWidth = 4; g.strokeStyle = C.card; g.strokeText(n.address.slice(0, 8), x, top);
        g.fillStyle = C.ink; g.fillText(n.address.slice(0, 8), x, top);
      });
    }
    g.globalAlpha = 1;
  };
  S.still = () => { for (let i = 0; i < 260 && S.heat > .02; i++) push(); fit(true); draw(); };
  S.size = () => {
    const d = Math.min(devicePixelRatio || 1, 2), w = cv.clientWidth;
    if (!w) return;
    cv.style.height = S.height + 'px'; cv.width = w * d; cv.height = S.height * d; g.setTransform(d, 0, 0, d, 0, 0);
    if (quiet) S.still(); else { fit(true); draw(); }
  };
  S.size();
  if (S.ready) return;
  S.ready = true;

  /* below runs once; the loop stops when the graph is off screen or gone */
  let on = false, going = false, last = 0, from = null;
  const loop = t => {
    going = on && !document.hidden && root.isConnected;
    if (!going) return;
    if (t - last > 15) {
      S.clock += Math.min(.05, (t - last) / 1000); last = t;
      if (S.heat > .02) push();
      fit(); draw();
    }
    requestAnimationFrame(loop);
  };
  const wake = () => { if (!quiet && on && !going) { going = true; requestAnimationFrame(loop); } };
  new IntersectionObserver(e => { on = e[e.length - 1].isIntersecting; wake(); }).observe(cv);
  const back = () => root.isConnected ? wake() : document.removeEventListener('visibilitychange', back);
  document.addEventListener('visibilitychange', back);
  new ResizeObserver(() => S.size()).observe(root);

  const place = e => { const b = cv.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
  const find = (x, y) => {
    let best = -1, near = 1e9;
    S.N.forEach((n, i) => { const [a, b] = at(n), d = Math.hypot(a - x, b - y) - n.r; if (d < 10 && d < near) { near = d; best = i; } });
    return best;
  };
  const hint = (x, y) => {
    const n = S.N[S.hot];
    cv.classList.toggle('on', S.hot > 0);
    tip.style.opacity = n ? 1 : 0;
    if (!n) return;
    const title = document.createElement('b');
    title.textContent = n.address;
    tip.replaceChildren(title, `${n.level === 'Clean' ? 'Not flagged' : n.level + ', score ' + n.score}. ${n.degree.toLocaleString('en')} ${n.degree === 1 ? 'transfer' : 'transfers'} in the data.${S.hot ? ' Click to look at this wallet.' : ''}`);
    const top = cv.offsetTop + y + 18;
    tip.style.left = Math.max(8, Math.min(root.clientWidth - tip.offsetWidth - 8, x + 16)) + 'px';
    tip.style.top = Math.max(8, Math.min(root.clientHeight - tip.offsetHeight - 8, top)) + 'px';
  };
  cv.addEventListener('pointerdown', e => {
    const [x, y] = place(e), i = find(x, y);
    if (i < 0) return;
    from = [x, y]; S.hold = S.hot = i; cv.setPointerCapture(e.pointerId);
  });
  cv.addEventListener('pointermove', e => {
    const [x, y] = place(e);
    if (S.hold > 0 && Math.hypot(x - from[0], y - from[1]) > 4) {
      const n = S.N[S.hold];
      n.x = (x - cv.clientWidth / 2) / S.scale; n.y = (y - S.height / 2) / S.scale; n.vx = n.vy = 0;
      S.heat = Math.max(S.heat, .35); cv.classList.add('drag'); tip.style.opacity = 0;
    } else if (S.hold < 0) { S.hot = find(x, y); hint(x, y); }
    if (quiet) draw();
  });
  const drop = e => {
    const [x, y] = place(e), i = S.hold, tap = from && Math.hypot(x - from[0], y - from[1]) <= 4;
    S.hold = -1; from = null; cv.classList.remove('drag');
    if (i > 0 && tap && e.type === 'pointerup') S.send('pick', S.N[i].id);
  };
  cv.addEventListener('pointerup', drop);
  cv.addEventListener('pointercancel', drop);
  cv.addEventListener('pointerleave', () => { if (S.hold < 0) { S.hot = -1; tip.style.opacity = 0; if (quiet) draw(); } });
}
