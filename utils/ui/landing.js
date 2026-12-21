// Landing page. The graph shows real wallets; the example scores come from the trained model.
export default function ({ parentElement, data, setTriggerValue }) {
  const root = parentElement.querySelector('.lp'), $ = id => root.querySelector('#' + id);
  root.classList.toggle('dark', data.dark);
  $('theme').setAttribute('aria-checked', data.dark);
  $('miss').textContent = data.missed ? 'This wallet is not in the data. The live explorer can still look it up.' : '';
  root.trigger = setTriggerValue;
  if (root.ready) return;
  root.ready = true;

  // Everything below runs once. Loops stop by themselves when the page is left, because root is no longer connected.
  const quiet = matchMedia('(prefers-reduced-motion: reduce)').matches, still = () => root.classList.contains('still');
  const alive = () => root.isConnected;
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

  /* The scroll position belongs to the app frame, so without this the next screen would open part of the way down. */
  const frame = document.querySelector('[data-testid="stMain"]'), top = () => { if (frame) frame.scrollTop = 0; };
  const busy = b => { b.textContent = 'Opening'; b.classList.add('busy'); };
  const leave = (value, how = 'open') => {
    const wait = setInterval(() => { if (!alive()) { clearInterval(wait); top(); } }, 30);
    root.trigger(how, value);
  };
  top();
  const outline = document.querySelector('.lp-skel');  // shown by the app while the data loads
  if (outline) { outline.style.opacity = 0; outline.style.pointerEvents = 'none'; }

  /* clicks */
  root.addEventListener('click', e => {
    const open = e.target.closest('[data-open]'), to = e.target.closest('[data-to]');
    if (open) { if (open.classList.contains('btn')) busy(open); leave(open.dataset.open); }
    if (to) $(to.dataset.to).scrollIntoView({ behavior: quiet ? 'auto' : 'smooth' });
  });
  $('theme').onclick = () => {  // change at once, the app follows
    $('theme').setAttribute('aria-checked', root.classList.toggle('dark'));
    root.trigger('theme', true);
  };

  /* the pill behind the chosen tab glides to the next one */
  const glide = (box, chosen) => {
    const pill = box.querySelector('.pill'), place = () => {
      const b = chosen();
      pill.classList.toggle('on', !!b);
      if (b) { pill.style.setProperty('--x', b.offsetLeft + 'px'); pill.style.setProperty('--w', b.offsetWidth + 'px'); }
    };
    new ResizeObserver(place).observe(box);
    return place;
  };

  /* top bar: which section is on screen */
  const bar = root.querySelector('.nav'), tabs = [...bar.querySelectorAll('nav button')];
  {
    const place = glide(bar.querySelector('nav'), () => tabs.find(b => b.hasAttribute('aria-current')));
    const seen = new IntersectionObserver(all => {
      all.forEach(e => tabs.forEach(b => {
        if ((b.dataset.to || b.dataset.at) !== e.target.id) return;
        if (e.isIntersecting) b.setAttribute('aria-current', 'true'); else b.removeAttribute('aria-current');
      }));
      place();
    }, { rootMargin: '-40% 0px -59% 0px' });
    root.querySelectorAll('section[id]').forEach(s => seen.observe(s));
  }

  /* menu and search. Escape or a click elsewhere closes them. */
  const menu = $('menu'), more = $('more'), glass = $('glass'), q = $('q');
  let hide = 0;
  const toggleMenu = on => {
    if (on === (more.getAttribute('aria-expanded') === 'true')) return;
    more.setAttribute('aria-expanded', on);
    clearTimeout(hide);
    if (on) {
      menu.hidden = false; menu.classList.add('shut');
      const a = more.getBoundingClientRect();
      menu.style.setProperty('--o', a.left + a.width / 2 - (menu.parentElement.getBoundingClientRect().left + menu.offsetLeft) + 'px');
      menu.classList.remove('shut');
    } else {
      menu.classList.add('shut');
      hide = setTimeout(() => { menu.hidden = true; }, quiet ? 0 : 220);
    }
  };
  const toggleFind = on => {
    bar.classList.toggle('finding', on);
    glass.setAttribute('aria-expanded', on);
    q.tabIndex = on ? 0 : -1;
    if (on) { toggleMenu(false); q.focus(); } else { q.value = ''; $('miss').textContent = ''; }
  };
  more.onclick = () => toggleMenu(more.getAttribute('aria-expanded') !== 'true');
  $('find').onsubmit = e => {
    e.preventDefault();
    const text = q.value.trim().toLowerCase();
    if (!bar.classList.contains('finding')) return toggleFind(true);
    if (!text) return toggleFind(false);
    if (!/^0x[0-9a-f]{40}$/.test(text)) { $('miss').textContent = 'An address is 0x followed by 40 letters and digits.'; return; }
    $('miss').textContent = 'Looking';
    leave(text, 'find');
  };
  root.addEventListener('keydown', e => {
    if (e.key !== 'Escape') return;
    if (more.getAttribute('aria-expanded') === 'true') { toggleMenu(false); more.focus(); }
    if (bar.classList.contains('finding')) { toggleFind(false); glass.focus(); }
  });
  root.addEventListener('pointerdown', e => {
    if (!e.target.closest('#menu,#more')) toggleMenu(false);
    if (!e.target.closest('#find')) toggleFind(false);
  });

  /* pointer feel: the main button leans towards the pointer, cards tilt with its speed */
  if (!quiet && matchMedia('(hover: hover)').matches) {
    const pull = root.querySelector('.acts .main'), hero = $('top');
    hero.addEventListener('pointermove', e => {
      const b = pull.parentElement.getBoundingClientRect(), x = e.clientX - b.left - pull.offsetWidth / 2, y = e.clientY - b.top - pull.offsetHeight / 2;
      const near = Math.abs(x) < pull.offsetWidth / 2 + 36 && Math.abs(y) < pull.offsetHeight / 2 + 36;
      pull.style.translate = near ? `${x * .1}px ${y * .2}px` : '';
    });
    hero.addEventListener('pointerleave', () => { pull.style.translate = ''; });
    root.querySelectorAll('.grid button').forEach(card => {
      let rest = 0;
      const tilt = (x, y) => { card.style.setProperty('--ry', x + 'deg'); card.style.setProperty('--rx', -y + 'deg'); };
      const cap = v => Math.max(-4, Math.min(4, v * .35));
      card.addEventListener('pointermove', e => {
        tilt(cap(e.movementX), cap(e.movementY));
        clearTimeout(rest); rest = setTimeout(tilt, 90, 0, 0);
      });
      card.addEventListener('pointerleave', () => { clearTimeout(rest); tilt(0, 0); });
    });
  }

  $('nwallets').textContent = data.facts[0].toLocaleString('en');

  /* review queue: the open wallet and its busiest partners. Transfers move along the lines from sender to receiver. */
  {
    const Q = data.queue, cv = $('net'), g = cv.getContext('2d'), rows = $('queue'), side = [...$('side').querySelectorAll('dd')];
    const tint = { Critical: 4, High: 3, Medium: 2, Low: 1 }, ink = {}, idle = 'Point at a wallet', short = a => a.slice(0, 10) + '…' + a.slice(-6);
    let w = 0, h = 0, now = 0, open = 0, clock = 0, last = 0, on = false, going = false, hot = -1;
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
        const q = (clock * .16 + k * .377) % 2.6;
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
    /* saved wallets stay in this browser */
    let kept = [], timer = 0;
    try { kept = JSON.parse(localStorage.getItem('chainintel-saved')) || []; } catch { /* storage is off */ }
    const mark = () => {
      const is = kept.includes(Q[now].nodes[0].address), n = kept.length;
      $('save').setAttribute('aria-pressed', is);
      $('save').lastElementChild.textContent = is ? 'Saved' : 'Save';
      [...rows.children].forEach((b, i) => b.classList.toggle('kept', kept.includes(Q[i].nodes[0].address)));
      $('clear').hidden = !n;
      $('clear').textContent = `Hold to clear ${n} saved`;
    };
    const keep = list => { kept = list; try { localStorage.setItem('chainintel-saved', JSON.stringify(kept)); } catch { /* storage is off */ } mark(); };
    $('save').onclick = () => { const a = Q[now].nodes[0].address; keep(kept.includes(a) ? kept.filter(x => x !== a) : [...kept, a]); };
    const down = () => { $('clear').classList.add('down'); clearTimeout(timer); timer = setTimeout(() => { up(); keep([]); }, 900); };
    const up = () => { $('clear').classList.remove('down'); clearTimeout(timer); };
    $('clear').addEventListener('pointerdown', down);
    ['pointerup', 'pointerleave', 'pointercancel', 'blur', 'keyup'].forEach(n => $('clear').addEventListener(n, up));
    $('clear').addEventListener('keydown', e => { if (!e.repeat && (e.key === 'Enter' || e.key === ' ')) down(); });

    const show = i => {
      now = i; open = quiet ? 1 : 0; hot = -1;
      const x = Q[i], v = [x.nodes[0].score, x.sent, x.received, x.partners, x.flagged];
      [...rows.children].forEach((b, k) => b.setAttribute('aria-pressed', k === i));
      $('addr').textContent = x.nodes[0].address;
      $('lvl').textContent = x.nodes[0].level;
      $('lvl').style.setProperty('--c', paint(x.nodes[0].level));
      $('tip').textContent = idle;
      mark();
      grow(700, k => { if (now === i) side.forEach((d, n) => { d.textContent = Math.round(v[n] * k).toLocaleString('en'); }); });
      if (quiet) { colours(); draw(); }
    };
    rows.append(...Q.map((x, i) => {
      const b = document.createElement('button'), a = document.createElement('code'), l = document.createElement('span'), s = document.createElement('span'), n = x.nodes[0];
      b.type = 'button'; a.textContent = short(n.address); s.textContent = n.score;
      l.className = 'lvl'; l.textContent = n.level; l.style.setProperty('--c', paint(n.level));
      b.append(a, l, s);
      b.onclick = () => show(i);
      return b;
    }));
    $('count').textContent = `${data.facts[2].toLocaleString('en')} wallets flagged`;
    $('look').onclick = () => { busy($('look')); leave('🌐 Network Visualization|' + Q[now].nodes[0].id); };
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
      const n = Q[now].nodes[hot];
      $('tip').textContent = n ? short(n.address) + (tint[n.level] ? ', ' + n.level.toLowerCase() : ', not flagged') : idle;
      if (quiet) draw();
    });
    cv.addEventListener('pointerleave', () => { hot = -1; $('tip').textContent = idle; if (quiet) draw(); });
  }

  /* example pairs */
  {
    let which = 0, way = 0, turn = 0;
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
      rows.forEach((r, i) => {
        r.classList.toggle('neg', x.signals[i] < 0);
        r.querySelector('b').textContent = (x.signals[i] > 0 ? '+' : '') + x.signals[i].toFixed(1);
        r.querySelector('i').style.setProperty('--v', Math.abs(x.signals[i]) / most);
      });
      $('fill').style.transform = `scaleX(${x.p})`;
      $('verdict').textContent = verdict(x);
      $('answer').textContent = x.p > .7 ? 'Plausible' : x.p < .4 ? 'Unlikely' : 'Unsure';
      $('answer').classList.toggle('no', x.p <= .7);
      grow(500, k => { if (mine === turn) $('p').textContent = (x.p * k).toFixed(3); });
    };
    $('picks').append(...data.examples.map((ex, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = ex.name;
      b.onclick = () => { which = i; way = 0; show(); };
      return b;
    }));
    $('swap').onclick = () => { way = 1 - way; show(); };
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
      picks.forEach((b, i) => b.setAttribute('aria-pressed', i === test));
      place();
      $('note').textContent = `${tests[test][1]} Scores are ROC-AUC, the mean of ${data.runs} runs.`;
    };
    const picks = tests.map(([name], i) => {
      const b = document.createElement('button');
      b.type = 'button'; b.textContent = name; b.onclick = () => { test = i; show(); };
      return b;
    }), place = glide($('seg'), () => picks[test]);
    $('seg').append(...picks);
    show();
    watch($('bars'), v => { if (v && !seen) { seen = true; show(); } }, .2);
  }

  /* steps: the deck goes round by itself while it is on screen, until someone steers or pauses it */
  {
    const cards = [...$('deck').children], n = cards.length;
    let now = 0, timer = 0, on = false, over = false, run = !quiet;
    root.querySelectorAll('[data-fact]').forEach(s => { s.textContent = data.facts[s.dataset.fact].toLocaleString('en'); });
    const spots = cards.map((card, i) => {
      const li = document.createElement('li'), b = document.createElement('button'), dot = document.createElement('i');
      b.type = 'button'; dot.textContent = i + 1;
      b.append(dot, card.querySelector('h3').textContent);
      b.onclick = () => steer(i);
      card.onclick = () => { if (i !== now) steer(i); };
      li.append(b);
      return b;
    });
    $('rail').append(...spots.map(b => b.parentElement));
    const show = i => {
      now = (i + n) % n;
      cards.forEach((card, k) => {
        const d = (k - now + n + 2) % n - 2;  // the shortest way round
        // a card that wraps from one end to the other is invisible, so it may jump
        if (Math.abs(d - card.dataset.d) > 2) { card.style.transition = 'none'; card.style.setProperty('--d', d); card.offsetWidth; card.style.transition = ''; }
        card.style.setProperty('--d', d);
        card.dataset.d = d;
        card.setAttribute('aria-hidden', d !== 0);
      });
      spots.forEach((b, k) => {
        b.classList.toggle('past', k < now);
        if (k === now) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
      });
      $('rail').style.setProperty('--v', now / (n - 1));
      wait();
    };
    const wait = () => {
      clearTimeout(timer);
      if (run && on && !over) timer = setTimeout(() => { if (alive()) show(now + 1); }, 5500);
    };
    const play = v => {
      run = v;
      $('play').classList.toggle('off', !v);
      $('play').setAttribute('aria-label', v ? 'Pause the steps' : 'Play the steps');
      wait();
    };
    const steer = i => { play(false); show(i); };
    $('prev').onclick = () => steer(now - 1);
    $('next').onclick = () => steer(now + 1);
    $('play').onclick = () => play(!run);
    $('deck').addEventListener('pointerenter', () => { over = true; wait(); });
    $('deck').addEventListener('pointerleave', () => { over = false; wait(); });
    watch($('deck'), v => { on = v; wait(); }, .4);
    play(run);
    show(0);
  }

  $('pause').hidden = quiet;
  $('pause').onclick = () => {
    const v = root.classList.toggle('still');
    $('pause').setAttribute('aria-pressed', v);
    $('pause').textContent = v ? 'Play motion' : 'Pause motion';
  };
}
