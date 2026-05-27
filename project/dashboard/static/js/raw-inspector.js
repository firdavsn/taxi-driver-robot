// raw-inspector.js -- collapsible JSON tree.
//
// State persistence: callers pass `opts.openPaths` (a Set) so the inspector
// can record which <details> nodes are open and reapply that state on the
// next rebuild. Without this, a topic update tears down the whole tree and
// snaps every expanded key shut.

export function renderRaw(value, topic, opts = {}) {
  const openPaths = opts.openPaths instanceof Set ? opts.openPaths : new Set();
  const root = document.createElement('div');
  root.className = 'raw-inspector';
  root.appendChild(_node(value, topic, null, '', openPaths));
  return root;
}

function _node(v, topic, key, path, openPaths) {
  const el = document.createElement('div');

  // Truncated marker (msg_to_dict.py wraps long arrays in this shape).
  if (v && typeof v === 'object' && v._truncated) {
    el.innerHTML = `<b>${key ?? ''}</b> [${v._len} entries, truncated] `;
    const btn = document.createElement('button');
    btn.textContent = `show all ${v._len} (heavy)`;
    btn.onclick = async () => {
      const r = await fetch(`/api/history?topic=${encodeURIComponent(topic)}&n=1`);
      const j = await r.json();
      el.innerHTML = '';
      el.appendChild(_node(j.points?.[0]?.msg ?? v, topic, key, path, openPaths));
    };
    el.appendChild(btn);
    return el;
  }

  // Object -> collapsible <details>. Path is dot-joined for stable identity.
  if (v && typeof v === 'object' && !Array.isArray(v)) {
    const details = document.createElement('details');
    if (openPaths.has(path)) details.open = true;
    details.addEventListener('toggle', () => {
      if (details.open) openPaths.add(path);
      else openPaths.delete(path);
    });
    const summary = document.createElement('summary');
    summary.textContent = key != null ? `${key}` : 'object';
    details.appendChild(summary);
    for (const [k, sub] of Object.entries(v)) {
      const childPath = path ? `${path}.${k}` : k;
      details.appendChild(_node(sub, topic, k, childPath, openPaths));
    }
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
