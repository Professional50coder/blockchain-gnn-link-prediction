// Flip cards: a question in front, the answer behind.
export default function ({ parentElement, data }) {
  const root = parentElement.querySelector('.fl');
  root.classList.toggle('dark', data.dark);
  const deck = root.querySelector('.deck'), all = root.querySelector('.all'), key = JSON.stringify(data.cards);
  if (deck.dataset.key === key) return;
  deck.dataset.key = key;
  const el = (tag, cls, text) => { const n = document.createElement(tag); n.className = cls; n.textContent = text || ''; return n; };
  const say = () => { all.textContent = cards.every(c => c.getAttribute('aria-pressed') === 'true') ? 'Turn all back' : 'Turn all over'; };
  const turn = (c, on) => {
    c.setAttribute('aria-pressed', on);
    c.querySelector('.f').setAttribute('aria-hidden', on);
    c.querySelector('.k').setAttribute('aria-hidden', !on);
  };
  const cards = data.cards.map(([q, a, formula]) => {
    const c = el('button', 'card'), inner = el('span', 'in'), f = el('span', 'f', q), k = el('span', 'k', a);
    c.type = 'button';
    f.append(el('small', '', 'Turn over for the answer'));
    if (formula) k.append(el('code', '', formula));
    inner.append(f, k); c.append(inner); turn(c, false);
    c.onclick = () => { turn(c, c.getAttribute('aria-pressed') !== 'true'); say(); };
    return c;
  });
  deck.replaceChildren(...cards);
  all.onclick = () => { const on = all.textContent === 'Turn all over'; cards.forEach((c, i) => setTimeout(() => turn(c, on), i * 90)); setTimeout(say, cards.length * 90); };
  say();
}
