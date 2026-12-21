// Landing page. The graph shows real wallets; the example scores come from the trained model.
export default function ({ parentElement, data, setTriggerValue }) {
  const root = parentElement.querySelector('.lp'), $ = id => root.querySelector('#' + id);
  root.classList.toggle('dark', data.dark);
  $('theme').textContent = data.dark ? 'Light mode' : 'Dark mode';
  root.trigger = setTriggerValue;
  if (root.ready) return;
  root.ready = true;

  // Everything below runs once. Loops stop by themselves when the page is left, because root is no longer connected.
  const quiet = matchMedia('(prefers-reduced-motion: reduce)').matches, still = () => root.classList.contains('still');
  const alive = () => root.isConnected;
  const later = (f, ms) => setTimeout(() => { if (alive()) f(); }, ms);
  const watch = (node, f, threshold = .1) => new IntersectionObserver(e => f(e[e.length - 1].isIntersecting), { threshold }).observe(node);
  const grow = (ms, f) => {  // runs f from 0 to 1
    if (quiet) return f(1);
    const start = performance.now(), go = t => {
      const k = Math.min(1, Math.max(0, t - start) / ms);
      f(1 - (1 - k) ** 4);
      if (k < 1 && alive()) requestAnimationFrame(go);
    };
    requestAnimationFrame(go);
  };
  const onShow = f => {
    const h = () => alive() ? f() : document.removeEventListener('visibilitychange', h);
    document.addEventListener('visibilitychange', h);
  };

  /* clicks */
  root.addEventListener('click', e => {
    const open = e.target.closest('[data-open]'), to = e.target.closest('[data-to]');
    if (open) { if (open.classList.contains('btn')) open.textContent = 'Opening'; root.trigger('open', open.dataset.open); }
    if (to) $(to.dataset.to).scrollIntoView({ behavior: quiet ? 'auto' : 'smooth' });
  });
  $('theme').onclick = () => root.trigger('theme', true);

  /* moving type: each word keeps its final width, so letters can stretch open without shifting the line */
  const split = el => {
    const text = el.textContent.trim(), sr = document.createElement('span'), show = document.createElement('span');
    sr.className = 'sr'; sr.textContent = text; show.setAttribute('aria-hidden', 'true');
    text.split(/\s+/).forEach((word, i) => {
      const w = document.createElement('span');
      w.className = 'w';
      w.append(...[...word].map(ch => { const n = document.createElement('i'); n.textContent = ch; return n; }));
      if (i) show.append(' ');
      show.append(w);
    });
    el.replaceChildren(sr, show);
    const px = parseFloat(getComputedStyle(el).fontSize), words = [...show.children], wide = words.map(w => w.getBoundingClientRect().width);
    words.forEach((w, i) => { w.style.width = wide[i] / px + 'em'; });
    return [...show.querySelectorAll('i')];
  };
  const stretch = (letters, gap = 24) => {
    later(() => letters.forEach(n => { n.parentElement.style.width = ''; }), 950 + letters.length * gap);
    letters.forEach((n, i) => n.animate(
    [{ fontWeight: 300, opacity: 0, transform: 'translateY(.28em)' }, {}],
    { duration: 900, delay: i * gap, fill: 'backwards', easing: 'cubic-bezier(.2,.8,.2,1)' }));
  };
  const hop = (letters, back) => letters.forEach((n, i) => n.animate(
    [{}, { color: 'var(--blue)' }, {}], { duration: 520, delay: (back ? letters.length - 1 - i : i) * 26, easing: 'ease-in-out' }));
  const fonts = (async () => {  // the font sheet itself may still be on its way, then load() finds nothing yet
    for (let i = 0; i < 25; i++) {
      if ((await document.fonts.load('640 40px Archivo').catch(() => [])).length) return;
      await new Promise(r => setTimeout(r, 100));
    }
  })();
  let ask = [];
  if (!quiet) root.querySelectorAll('h1,h2').forEach(el => {
    let done = false;
    el.classList.add('wait');
    fonts.then(() => watch(el, v => {
      if (!v || done || !alive()) return;
      done = true;
      const letters = split(el);
      el.classList.remove('wait');
      stretch(letters, el.tagName === 'H1' ? 18 : 12);
      if (el.id === 'ask') ask = letters;
    }, .3));
  });

  $('nwallets').textContent = data.facts[0].toLocaleString('en');

  /* review queue: the open wallet and its busiest partners. Walks down the list until someone takes over. */
  {
    const Q = data.queue, cv = $('net'), g = cv.getContext('2d'), app = $('app'), rows = $('queue'), side = [...$('side').querySelectorAll('dd')];
    const tint = { Critical: 4, High: 3, Medium: 2, Low: 1 }, ink = {}, idle = 'Point at a wallet', short = a => a.slice(0, 10) + '…' + a.slice(-6);
    let w = 0, h = 0, now = 0, open = 0, clock = 0, last = 0, on = false, going = false, hot = -1, mine = false;
    const paint = level => tint[level] ? `var(--risk${tint[level]})` : 'var(--node)';
    const colours = () => { const s = getComputedStyle(root); ['blue', 'in', 'node', 'ink', 'card', 'risk1', 'risk2', 'risk3', 'risk4'].forEach(n => { ink[n] = s.getPropertyValue('--' + n).trim(); }); };
    const at = i => {  // two rings, wider than tall like the frame, opening from the middle
      if (!i) return [w / 2, h / 2];
      const n = Q[now].nodes.length - 1, a = (i - 1) / n * Math.PI * 2 - Math.PI / 2, far = (i % 2 ? .43 : .28) * Math.min(1, Math.max(0, open * 1.5 - i / n * .5));
      return [w / 2 + Math.cos(a) * Math.min(w * far, h * far * 1.75), h / 2 + Math.sin(a) * h * far];
    };
    const disc = (x, y, r, c) => { g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = c; g.fill(); };
    const draw = () => {
      const { nodes, links } = Q[now], P = nodes.map((_, i) => at(i)), most = Math.max(...links.map(l => l[2]));
      g.clearRect(0, 0, w, h);
      links.forEach(([a, b, n], k) => {
        const lit = hot < 0 || hot === a || hot === b, c = a ? ink.in : ink.blue, [ax, ay] = P[a], [bx, by] = P[b];
        g.globalAlpha = lit ? .6 : .12; g.strokeStyle = c; g.lineWidth = 1.2 + 3 * Math.sqrt((n - 1) / most);
        g.beginPath(); g.moveTo(ax, ay); g.lineTo(bx, by); g.stroke();
        const q = (clock * .3 + k * .377) % 1.7;
        if (!quiet && q < 1 && lit) { g.globalAlpha = Math.sin(q * Math.PI); disc(ax + (bx - ax) * q, ay + (by - ay) * q, 3, c); }
      });
      nodes.forEach((n, i) => {
        g.globalAlpha = hot < 0 || hot === i || !i ? 1 : .35;
        const r = i ? Math.min(12, 4.5 + Math.sqrt(n.degree) * .3) : 17;
        disc(...P[i], r + 2.5, ink.card);
        disc(...P[i], r, tint[n.level] ? ink['risk' + tint[n.level]] : ink.node);
        if (!i || i === hot) { g.beginPath(); g.arc(...P[i], r + 5, 0, 7); g.strokeStyle = ink.ink; g.lineWidth = 1.5; g.stroke(); }
      });
      g.globalAlpha = 1;
    };
    const show = i => {
      now = i; open = quiet ? 1 : 0; hot = -1;
      const x = Q[i], v = [x.nodes[0].score, x.sent, x.received, x.partners, x.flagged];
      [...rows.children].forEach((b, k) => b.setAttribute('aria-pressed', k === i));
      $('addr').textContent = x.nodes[0].address;
      $('lvl').textContent = x.nodes[0].level;
      $('lvl').style.setProperty('--c', paint(x.nodes[0].level));
      $('tip').textContent = idle;
      grow(700, k => { if (now === i) side.forEach((d, n) => { d.textContent = Math.round(v[n] * k).toLocaleString('en'); }); });
      if (quiet) { colours(); draw(); }
    };
    const take = () => { mine = true; app.classList.remove('auto'); };
    rows.append(...Q.map((x, i) => {
      const b = document.createElement('button'), a = document.createElement('code'), l = document.createElement('span'), s = document.createElement('span'), n = x.nodes[0];
      b.type = 'button'; a.textContent = short(n.address); s.textContent = n.score;
      l.className = 'lvl'; l.textContent = n.level; l.style.setProperty('--c', paint(n.level));
      b.append(a, l, s);
      b.onclick = () => { take(); show(i); };
      // the line under the open row fills, then the next row opens
      b.addEventListener('animationend', () => { if (!mine) show((i + 1) % (innerWidth <= 600 ? 4 : Q.length)); });
      return b;
    }));
    $('count').textContent = `${data.facts[2].toLocaleString('en')} wallets flagged`;
    $('look').onclick = () => { $('look').textContent = 'Opening'; root.trigger('open', '🌐 Network Visualization|' + Q[now].nodes[0].id); };
    if (!quiet) app.classList.add('auto');
    const loop = t => {
      going = on && !document.hidden && alive();
      if (!going) return;
      const s = Math.min(.05, (t - last) / 1000);
      last = t;
      if (!still()) clock += s;
      open = Math.min(1, open + s * 1.5);
      colours(); draw();
      requestAnimationFrame(loop);
    };
    const wake = () => { if (!quiet && on && !going) { going = true; last = performance.now(); requestAnimationFrame(loop); } };
    show(0);
    new ResizeObserver(() => {
      const d = Math.min(devicePixelRatio || 1, 2);
      w = cv.clientWidth; h = cv.clientHeight; cv.width = w * d; cv.height = h * d; g.setTransform(d, 0, 0, d, 0, 0);
      colours(); draw();
    }).observe(cv);
    watch(cv, v => { on = v; wake(); });
    onShow(wake);
    cv.addEventListener('pointermove', e => {
      const b = cv.getBoundingClientRect(), was = hot;
      let near = 20;
      hot = -1;
      Q[now].nodes.forEach((_, i) => { const [x, y] = at(i), d = Math.hypot(x - e.clientX + b.left, y - e.clientY + b.top); if (d < near) { near = d; hot = i; } });
      if (hot === was) return;
      if (hot >= 0) take();
      const n = Q[now].nodes[hot];
      $('tip').textContent = n ? short(n.address) + (tint[n.level] ? ', ' + n.level.toLowerCase() : ', not flagged') : idle;
      if (quiet) draw();
    });
    cv.addEventListener('pointerleave', () => { hot = -1; $('tip').textContent = idle; if (quiet) draw(); });
  }

  /* example: plays through the pairs until someone picks one */
  {
    let which = 0, way = 0, turn = 0, touched = false, seen = false, next = 0, now = null, spot = 0;
    const rows = [...$('signals').children];
    const verdict = x => {
      const high = x.p > .7, low = x.p < .4;
      if (x.real) return high ? 'This transfer is in the data, and the model finds it plausible. Swap the direction and see what changes.'
        : 'This transfer did happen, yet the model does not score it high. Quiet wallets are easy to miss.';
      if (high) return 'No transfer is recorded in this direction. The score is high because both wallets are busy in the right roles, which is a known weakness.';
      return low ? 'No transfer is recorded in this direction, and the model finds it unlikely.' : 'No transfer is recorded in this direction, and the model is unsure.';
    };
    /* an address resolves from random hex into the real one */
    const decode = (el, text, mine) => {
      let last = 0;
      grow(850, k => {
        const t = performance.now();
        if (mine !== turn || (k < 1 && t - last < 40)) return;
        last = t;
        const n = Math.floor(text.length * k);
        el.textContent = k === 1 ? text : text.slice(0, n) + [...text.slice(n)].map(() => '0123456789abcdef'[Math.random() * 16 | 0]).join('');
      });
    };
    /* stage: three streams, one per signal. A dot travels as far as the score lets it. */
    const cv = $('flow'), g = cv.getContext('2d');
    let w = 0, h = 0, going = false, last = 0, clock = quiet ? 1.6 : 0, reach = 0, pulse = 0;
    const strong = [0, 0, 0], ink = {};
    const colours = () => { const s = getComputedStyle(root); ['blue', 'node', 'ink', 'card', 'wire'].forEach(n => { ink[n] = s.getPropertyValue('--' + n).trim(); }); };
    const disc = (x, y, r, fill, line) => { g.beginPath(); g.arc(x, y, r, 0, 7); if (fill) { g.fillStyle = fill; g.fill(); } if (line) { g.strokeStyle = line; g.stroke(); } };
    const stage = () => {
      g.clearRect(0, 0, w, h);
      const r = Math.min(26, w * .07), a = r + 14, b = w - r - 14, y = h * .52, bend = h * .36;
      const path = (q, n) => [a + (b - a) * q, y + (n - 1) * bend * Math.sin(q * Math.PI)];
      for (let n = 0; n < 3; n++) {
        g.beginPath();
        for (let q = 0; q <= 1.001; q += .04) g.lineTo(...path(q, n));
        g.strokeStyle = ink.wire; g.lineWidth = 1.5 + strong[n] * 5; g.stroke();
        const up = now && now.signals[n] >= 0;
        for (let d = 0; d < 9; d++) {
          const q = (clock * .3 + d / 9 + n * .037) % 1, end = Math.min(1, reach * (.8 + ((d * 7 + n * 3) % 9) / 22));
          if (q > end) continue;
          g.globalAlpha = Math.min(1, q * 9, end > .97 ? 1 : (end - q) * 7);
          disc(...path(q, n), 3 + strong[n] * 4, up ? ink.blue : ink.node);
          if (end > .97 && q > .965) pulse = 1;
        }
        g.globalAlpha = 1;
      }
      // the two wallets trade places when the direction is swapped
      const arc = Math.sin(spot * Math.PI) * h * .3, one = [a + (b - a) * spot, y - arc], two = [b + (a - b) * spot, y + arc];
      const [from, to] = spot < .5 ? [one, two] : [two, one];
      g.lineWidth = 2;
      disc(...from, r + 7 + (quiet ? 0 : Math.sin(clock * 3) * 2), null, ink.blue);
      if (pulse > .02) { g.globalAlpha = pulse; disc(...to, r + 6 + (1 - pulse) * 20, null, ink.blue); g.globalAlpha = 1; }
      disc(...one, r, ink.blue);
      disc(...two, r, ink.ink);
      g.font = `700 ${Math.round(r * .8)}px Archivo, sans-serif`; g.textAlign = 'center'; g.textBaseline = 'middle';
      g.fillStyle = ink.card; g.fillText('A', one[0], one[1] + 1); g.fillText('B', two[0], two[1] + 1);
    };
    const loop = t => {
      going = seen && !document.hidden && alive();
      if (!going) return;
      const s = Math.min(.05, (t - last) / 1000), soft = Math.min(1, s * 5);
      last = t;
      if (!still()) clock += s;
      pulse = Math.max(0, pulse - s * 1.6);
      const x = now, most = x ? Math.max(4, ...x.signals.map(Math.abs)) : 1;
      if (x) { reach += (.3 + .75 * x.p - reach) * soft; x.signals.forEach((v, n) => { strong[n] += (Math.abs(v) / most - strong[n]) * soft; }); }
      spot += (way - spot) * soft;
      colours(); stage();
      requestAnimationFrame(loop);
    };
    const wake = () => { if (!quiet && seen && !going) { going = true; last = performance.now(); requestAnimationFrame(loop); } };
    const settle = () => {  // reduced motion: draw the end state once
      const most = Math.max(4, ...now.signals.map(Math.abs));
      reach = .3 + .75 * now.p; spot = way; now.signals.forEach((v, n) => { strong[n] = Math.abs(v) / most; });
      colours(); stage();
    };
    new ResizeObserver(() => {
      const d = Math.min(devicePixelRatio || 1, 2);
      w = cv.clientWidth; h = cv.clientHeight; cv.width = w * d; cv.height = h * d; g.setTransform(d, 0, 0, d, 0, 0);
      colours(); stage();
    }).observe(cv);
    onShow(wake);

    const show = () => {
      const x = data.examples[which].ways[way], mine = ++turn, most = Math.max(4, ...x.signals.map(Math.abs));
      [...$('picks').children].forEach((b, i) => b.setAttribute('aria-pressed', i === which));
      now = x;
      decode($('from'), x.from, mine);
      decode($('to'), x.to, mine);
      if (quiet) settle(); else hop(ask, way);
      $('picks').classList.toggle('play', !touched && !quiet);
      $('answer').textContent = $('verdict').textContent = '';
      $('p').textContent = '0.000';
      $('fill').style.transform = 'scaleX(0)';
      rows.forEach((r, i) => {
        r.querySelector('i').style.setProperty('--v', 0);
        later(() => {
          if (mine !== turn) return;
          r.classList.toggle('neg', x.signals[i] < 0);
          r.querySelector('b').textContent = (x.signals[i] > 0 ? '+' : '') + x.signals[i].toFixed(1);
          r.querySelector('i').style.setProperty('--v', Math.abs(x.signals[i]) / most);
        }, quiet ? 0 : 200 + i * 260);
      });
      later(() => {
        if (mine !== turn) return;
        $('fill').style.transform = `scaleX(${x.p})`;
        $('verdict').textContent = verdict(x);
        $('answer').textContent = x.p > .7 ? 'Plausible' : x.p < .4 ? 'Unlikely' : 'Unsure';
        $('answer').classList.toggle('no', x.p <= .7);
        if (!quiet) stretch(split($('answer')), 34);
        grow(900, k => { if (mine === turn) $('p').textContent = (x.p * k).toFixed(3); });
      }, quiet ? 0 : 1050);
      clearTimeout(next);
      if (!touched && !quiet) next = later(auto, 7000);
    };
    const auto = () => {
      if (touched) return;
      if (!seen || still()) { next = later(auto, 1500); return; }
      which = (which + 1) % data.examples.length;
      way = 0;
      show();
    };
    const pick = (i, j) => { touched = true; which = i; way = j; show(); };
    $('picks').append(...data.examples.map((ex, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = ex.name;
      b.onclick = () => pick(i, 0);
      return b;
    }));
    $('swap').onclick = () => pick(which, 1 - way);
    watch($('try'), v => { seen = v; wake(); });
    show();
  }

  /* results: one bar per method, measured from 0.5, which is guessing */
  {
    const tests = [
      ['Random split', 'Real transfers the model never saw, ranked against random pairs. The lead over the same features without the graph is small.'],
      ['Later transfers', 'The model learns from earlier transfers and is tested on later ones. This is closer to real use.'],
      ['Hardest test', 'The false pairs are built from real, active senders and receivers. Every method falls close to guessing, so do not read a score as a forecast.']];
    let test = 0, seen = quiet;
    const items = data.results.map(([name], i) => {
      const li = document.createElement('li'), n = document.createElement('span');
      n.textContent = name; li.append(n, document.createElement('i'), document.createElement('b'));
      if (!i) li.className = 'us';
      return li;
    });
    $('bars').append(...items);
    const show = () => {
      items.forEach((li, i) => {
        const v = data.results[i][test + 1];
        li.querySelector('b').textContent = v.toFixed(3);
        li.querySelector('i').style.setProperty('--v', seen ? Math.max(0, (v - .5) * 2) : 0);
      });
      [...$('seg').children].forEach((b, i) => b.setAttribute('aria-pressed', i === test));
      $('note').textContent = `${tests[test][1]} Scores are ROC-AUC, the mean of ${data.runs} runs.`;
    };
    $('seg').append(...tests.map(([name], i) => {
      const b = document.createElement('button');
      b.type = 'button'; b.textContent = name; b.onclick = () => { test = i; show(); };
      return b;
    }));
    show();
    watch($('bars'), v => { if (v && !seen) { seen = true; show(); } }, .2);
  }

  /* steps: the line under a step fills, then the next one starts */
  {
    const steps = [...$('list').querySelectorAll('button')];
    const show = n => {
      steps.forEach((b, i) => i === n ? b.setAttribute('aria-current', 'step') : b.removeAttribute('aria-current'));
      $('scene').dataset.step = n;
    };
    steps.forEach((b, i) => {
      b.onclick = () => show(i);
      b.addEventListener('animationend', () => show((i + 1) % steps.length));
    });
    watch($('steps'), v => root.classList.toggle('run', v), .2);
    show(quiet ? 2 : 0);
  }

  $('pause').hidden = quiet;
  $('pause').onclick = () => {
    const v = root.classList.toggle('still');
    $('pause').setAttribute('aria-pressed', v);
    $('pause').textContent = v ? 'Play motion' : 'Pause motion';
  };
}
