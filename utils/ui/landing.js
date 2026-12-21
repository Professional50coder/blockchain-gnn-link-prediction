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

  /* headline typing: letters not typed yet keep their place, so nothing moves */
  if (!quiet) {
    const title = root.querySelector('h1'), words = title.textContent;
    const span = (cls, text = '') => { const n = document.createElement('span'); n.className = cls; n.textContent = text; return n; };
    const shown = span(''), caret = span('caret'), rest = span('rest', words), typed = span('');
    typed.setAttribute('aria-hidden', 'true');
    typed.append(shown, caret, rest);
    title.replaceChildren(span('sr', words), typed);
    const start = performance.now(), go = t => {
      const n = Math.min(words.length, Math.max(0, Math.floor((t - start) / 46)));
      shown.textContent = words.slice(0, n);
      rest.textContent = words.slice(n);
      if (n < words.length) requestAnimationFrame(go); else caret.remove();
    };
    requestAnimationFrame(go);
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
    let which = 0, way = 0, turn = 0, touched = false, seen = false, next = 0;
    const rows = [...$('signals').children];
    const verdict = x => {
      const high = x.p > .7, low = x.p < .4;
      if (x.real) return high ? 'This transfer is in the data, and the model finds it plausible. Swap the direction and see what changes.'
        : 'This transfer did happen, yet the model does not score it high. Quiet wallets are easy to miss.';
      if (high) return 'No transfer is recorded in this direction. The score is high because both wallets are busy in the right roles, which is a known weakness.';
      return low ? 'No transfer is recorded in this direction, and the model finds it unlikely.' : 'No transfer is recorded in this direction, and the model is unsure.';
    };
    const show = () => {
      const x = data.examples[which].ways[way], mine = ++turn, most = Math.max(4, ...x.signals.map(Math.abs));
      [...$('picks').children].forEach((b, i) => b.setAttribute('aria-pressed', i === which));
      $('from').textContent = x.from;
      $('to').textContent = x.to;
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
    watch($('try'), v => { seen = v; });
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
