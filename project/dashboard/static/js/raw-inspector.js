// raw-inspector.js — collapsible JSON tree.

export function renderRaw(value, topic) {
  const root = document.createElement('div');
  root.className = 'raw-inspector';
  root.appendChild(_node(value, topic));
  return root;
}

function _node(v, topic, key=null) {
  const el = document.createElement('div');
  if (v && typeof v === 'object' && v._truncated) {
    el.innerHTML = `<b>${key ?? ''}</b> [${v._len} entries, truncated] `;
    const btn = document.createElement('button');
    btn.textContent = `show all ${v._len} (heavy)`;
    btn.onclick = async () => {
      const r = await fetch(`/api/history?topic=${encodeURIComponent(topic)}&n=1`);
      const j = await r.json();
      el.innerHTML = '';
      el.appendChild(_node(j.points?.[0]?.msg ?? v, topic, key));
    };
    el.appendChild(btn);
    return el;
  }
  if (v && typeof v === 'object' && !Array.isArray(v)) {
    const summary = document.createElement('summary');
    summary.textContent = key != null ? `${key}` : 'object';
    const details = document.createElement('details');
    details.appendChild(summary);
    for (const [k, sub] of Object.entries(v)) details.appendChild(_node(sub, topic, k));
    el.appendChild(details);
    return el;
  }
  if (Array.isArray(v)) {
    el.textContent = `${key ?? ''}: [${v.map(x => JSON.stringify(x)).join(', ')}]`;
    return el;
  }
  el.textContent = key != null ? `${key}: ${JSON.stringify(v)}` : JSON.stringify(v);
  return el;
}
