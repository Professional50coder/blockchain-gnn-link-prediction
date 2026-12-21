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
    if (open) { open.textContent = 'Opening'; root.trigger('open', open.dataset.open); }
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
    [{ fontStretch: '62%', fontWeight: 100, opacity: 0, transform: 'translateY(.35em)' }, { opacity: 1, offset: .35 }, { fontStretch: '125%', fontWeight: 900, transform: 'none', offset: .65 }, {}],
    { duration: 900, delay: i * gap, fill: 'backwards', easing: 'cubic-bezier(.2,.8,.2,1)' }));
  };
  const hop = (letters, back) => letters.forEach((n, i) => n.animate(
    [{}, { transform: 'translateY(-.2em)', color: 'var(--blue)' }, {}], { duration: 520, delay: (back ? letters.length - 1 - i : i) * 26, easing: 'ease-in-out' }));
  const fonts = (async () => {  // the font sheet itself may still be on its way, then load() finds nothing yet
    for (let i = 0; i < 25; i++) {
      if ((await document.fonts.load('750 40px Archivo').catch(() => [])).length) return;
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
      stretch(letters, el.tagName === 'H1' ? 34 : 20);
      if (el.id === 'ask') ask = letters;
    }, .3));
  });

  /* statement: words light up as the page scrolls past them */
  {
    const el = $('say'), words = el.textContent.split(' ');
    el.replaceChildren(...words.flatMap((w, i) => { const n = document.createElement('span'); n.textContent = w; return i ? [' ', n] : [n]; }));
    const spans = [...el.children];
    let on = false, going = false;
    const read = () => {
      going = on && alive();
      if (!going) return;
      const box = el.getBoundingClientRect(), k = (innerHeight * .88 - box.top) / (box.height + innerHeight * .3);
      spans.forEach((n, i) => n.classList.toggle('on', i < k * spans.length));
      requestAnimationFrame(read);
    };
    if (quiet) spans.forEach(n => n.classList.add('on'));
    else watch(el, v => { on = v; if (v && !going) read(); }, 0);
  }

  /* live graph: transfers travel from sender to receiver; the pointer lights up a wallet and its links */
  {
    const cv = $('graph'), g = cv.getContext('2d'), host = cv.parentElement, N = data.nodes, L = data.links;
    const idle = $('tip').textContent;
    let w = 0, h = 0, on = true, going = false, hot = -1, last = 0, clock = 0, px = 0, py = 0;
    const near = N.map((_, i) => new Set(L.flatMap(([a, b]) => a === i ? [b] : b === i ? [a] : [])));
    const at = i => {
      const wide = w > 900, sway = quiet ? 0 : 5, x = (wide ? .54 : .02) + N[i][0] * (wide ? .43 : .96);
      return [w * x + Math.sin(clock * .5 + i) * sway + px * (4 + i % 5), h * (.05 + N[i][1] * .68) + Math.cos(clock * .4 + i * 2) * sway + py * (4 + i % 5)];
    };
    const dot = (x, y, r) => { g.beginPath(); g.arc(x, y, r, 0, 7); };
    const draw = () => {
      g.clearRect(0, 0, w, h);
      const P = N.map((_, i) => at(i)), dim = w > 900 ? 1 : .4;
      L.forEach(([a, b], k) => {
        const lit = hot === a || hot === b, faint = hot >= 0 && !lit;
        g.strokeStyle = lit ? 'rgba(111,177,255,.85)' : `rgba(130,160,215,${(faint ? .07 : .24) * dim})`;
        g.lineWidth = lit ? 1.6 : 1;
        g.beginPath(); g.moveTo(...P[a]); g.lineTo(...P[b]); g.stroke();
        const q = (clock * .22 + k * .377) % 3;
        if (q < 1 && !faint) {
          g.fillStyle = `rgba(190,221,255,${Math.sin(q * Math.PI) * dim})`;
          dot(P[a][0] + (P[b][0] - P[a][0]) * q, P[a][1] + (P[b][1] - P[a][1]) * q, 2.4); g.fill();
        }
      });
      N.forEach(([, , links, odd], i) => {
        const lit = hot < 0 || hot === i || near[hot].has(i), r = 3 + Math.min(9, Math.sqrt(links) * 1.7);
        g.globalAlpha = (lit ? 1 : .2) * dim;
        g.fillStyle = odd ? '#ff7a7f' : i === hot ? '#fff' : '#6fb1ff';
        dot(...P[i], r); g.fill();
        if (odd) { g.strokeStyle = '#ff7a7f'; g.lineWidth = 1.2; dot(...P[i], r + 4 + (quiet ? 0 : Math.sin(clock * 2 + i) * 1.5)); g.stroke(); }
      });
      g.globalAlpha = 1;
    };
    const loop = t => {
      going = on && !document.hidden && alive();
      if (!going) return;
      if (t - last > 30) { if (!still()) clock += Math.min(.06, (t - last) / 1000); last = t; draw(); }
      requestAnimationFrame(loop);
    };
    const wake = () => { if (!quiet && !going && on) { going = true; requestAnimationFrame(loop); } };
    const size = () => {
      const d = Math.min(devicePixelRatio || 1, 1.5);
      w = host.clientWidth; h = host.clientHeight; cv.width = w * d; cv.height = h * d;
      g.setTransform(d, 0, 0, d, 0, 0);
      draw();
    };
    new ResizeObserver(size).observe(host);
    size();
    watch(host, v => { on = v; wake(); }, 0);
    onShow(wake);
    host.addEventListener('pointermove', e => {
      const box = cv.getBoundingClientRect(), x = e.clientX - box.left, y = e.clientY - box.top, was = hot;
      if (!quiet && !still()) { px = x / w - .5; py = y / h - .5; }
      let best = 26;
      hot = -1;
      N.forEach((_, i) => { const [a, b] = at(i), d = Math.hypot(a - x, b - y); if (d < best) { best = d; hot = i; } });
      if (hot === was) return;
      const n = N[hot];
      $('tip').textContent = n ? `${n[4]}: ${n[2]} ${n[2] === 1 ? 'link' : 'links'} shown${n[3] ? ', flagged as unusual' : ''}` : idle;
      if (quiet) draw();
    });
    host.addEventListener('pointerleave', () => { hot = -1; $('tip').textContent = idle; if (quiet) draw(); });
    wake();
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
      const r = Math.min(34, w * .07), a = r + 14, b = w - r - 14, y = h * .52, bend = h * .36;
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
      $('answer').textContent = '';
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

  /* counting */
  {
    const dd = [...$('facts').querySelectorAll('dd')];
    const put = k => dd.forEach((d, i) => { d.textContent = Math.round(data.facts[i] * k).toLocaleString('en'); });
    let done = false;
    put(1);
    watch($('facts'), v => { if (v && !done) { done = true; grow(1300, put); } }, .4);
  }

  /* endless row: three copies side by side, the view stays inside the middle one */
  {
    const rail = $('rail'), cards = [...rail.children], step = () => cards[1].offsetLeft - cards[0].offsetLeft;
    if (quiet) {
      $('prev').onclick = () => rail.scrollBy({ left: -step() });
      $('next').onclick = () => rail.scrollBy({ left: step() });
    } else {
      for (let n = 0; n < 2; n++) rail.append(...cards.map(c => {
        const copy = c.cloneNode(true);
        copy.setAttribute('aria-hidden', 'true');
        copy.querySelector('button').tabIndex = -1;
        return copy;
      }));
      let x = 0, push = 0, speed = 0, last = 0, touched = 0, over = false, on = false, going = false;
      const hands = () => { touched = performance.now(); push = 0; };
      ['touchstart', 'touchmove', 'wheel', 'focusin'].forEach(e => rail.addEventListener(e, hands, { passive: true }));
      rail.addEventListener('pointerenter', e => { over = e.pointerType === 'mouse'; });
      rail.addEventListener('pointerleave', () => { over = false; });
      $('prev').onclick = () => { push -= step(); touched = 0; };
      $('next').onclick = () => { push += step(); touched = 0; };
      const move = t => {
        going = on && !document.hidden && alive();
        if (!going) return;
        const s = Math.min(.05, (t - last) / 1000), r = step() * cards.length;
        last = t;
        if (touched && t - touched < 1600) x = rail.scrollLeft;  // someone is swiping: follow, then carry on
        else if (r > 0) {
          speed += ((still() || over ? 0 : 46) - speed) * Math.min(1, s * 4);
          const part = push * Math.min(1, s * 7);
          push = Math.abs(push) < .5 ? 0 : push - part;
          x += speed * s + part;
          x = r + ((x - r) % r + r) % r;
          rail.scrollLeft = x;
        }
        requestAnimationFrame(move);
      };
      const wake = () => { if (on && !going) { going = true; last = performance.now(); requestAnimationFrame(move); } };
      watch(rail, v => { on = v; wake(); }, 0);
      onShow(wake);
    }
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
    $('pause').setAttribute('aria-label', v ? 'Play animations' : 'Pause animations');
  };
}
