// main.js — dashboard boot.
import {connect} from './ws.js';
import './panels/index.js';
import {allPanels, loadLayout, saveLayout, resetLayout} from './registry.js';
import {GenericPanel} from './panels/index.js';

const state = { topics: new Map(), nodes: new Map(), layout: null, panels: new Map() };

function applyTopic(topic, entry) {
  const prev = state.topics.get(topic);
  if (prev && entry.cursor_to !== undefined && entry.cursor_to <= prev.cursor) return;
  state.topics.set(topic, {
    last_msg: entry.last_msg, cursor: entry.cursor_to ?? entry.cursor ?? 0,
    rate_hz: entry.rate_hz ?? 0, last_seen: entry.last_seen ?? 0,
    age_s: entry.age_s ?? 0,
  });
  window.dispatchEvent(new CustomEvent('topic-update', {detail: {topic, entry: state.topics.get(topic)}}));
}

function setStatus(s) {
  const el = document.getElementById('conn-status');
  const dot = s === 'connected' ? 'green' : s === 'disconnected' ? 'red' : 'yellow';
  el.innerHTML = `<span class="dot ${dot}"></span> ${s === 'connected' ? 'connected' : s === 'disconnected' ? 'disconnected' : 'connecting…'}`;
}
function applyNodes(nodes) {
  state.nodes = new Map(Object.entries(nodes || {}));
  const alive = [...state.nodes.values()].filter(n => n.alive).length;
  document.getElementById('nodes-summary').textContent = `nodes ${alive}/${state.nodes.size}`;
}

const conn = connect({
  onStatus: setStatus,
  onSnapshot(m) { for (const [t, e] of Object.entries(m.topics||{})) applyTopic(t, e); applyNodes(m.nodes); },
  onDelta(m)    { for (const [t, e] of Object.entries(m.topics||{})) applyTopic(t, e); applyNodes(m.nodes); },
});

function buildPanels() {
  state.layout = loadLayout();
  for (const P of allPanels()) {
    const cfg = state.layout.panels[P.id];
    const panel = new P(cfg, {
      onPin: panel => togglePin(panel),
      onReorder: (panel, delta) => reorder(panel, delta),
      onExpand: panel => { state.layout.panels[panel.constructor.id].expanded = panel.cfg.expanded; saveLayout(state.layout); },
    });
    state.panels.set(P.id, panel);
    // pre-subscribe to required topics
    for (const t of P.topics) conn.sub(t.name);
  }
  renderLayout();
}

function togglePin(panel) {
  const id = panel.constructor.id;
  const cfg = state.layout.panels[id];
  cfg.placement = cfg.placement === 'hero' ? 'library' : 'hero';
  panel.root.querySelector('.pin').classList.toggle('pinned', cfg.placement === 'hero');
  saveLayout(state.layout);
  renderLayout();
}

function reorder(panel, delta) {
  const cfg = state.layout.panels[panel.constructor.id];
  if (cfg.placement !== 'hero') return;
  cfg.order = (cfg.order ?? 0) + delta * 1.5;   // gap to allow re-sort
  // re-pack
  const ids = Object.entries(state.layout.panels)
    .filter(([_, c]) => c.placement === 'hero')
    .sort((a, b) => a[1].order - b[1].order)
    .map(([id]) => id);
  ids.forEach((id, i) => state.layout.panels[id].order = i);
  saveLayout(state.layout);
  renderLayout();
}

function renderLayout() {
  const hero = document.getElementById('hero'); hero.innerHTML = '';
  const lib  = document.getElementById('library'); lib.innerHTML = '';
  const heroSorted = [...state.panels.values()]
    .filter(p => state.layout.panels[p.constructor.id].placement === 'hero')
    .sort((a, b) => state.layout.panels[a.constructor.id].order - state.layout.panels[b.constructor.id].order);
  for (const p of heroSorted) hero.appendChild(p.root);

  const libSorted = [...state.panels.values()]
    .filter(p => state.layout.panels[p.constructor.id].placement === 'library')
    .sort((a, b) => a.constructor.id.localeCompare(b.constructor.id));
  for (const p of libSorted) {
    p.root.classList.add('library-row');
    lib.appendChild(p.root);
  }
}

document.getElementById('reset-layout').onclick = () => {
  if (!confirm('Reset all panel layout to defaults?')) return;
  resetLayout();
  location.reload();
};

buildPanels();

// Off-screen / collapsed panels skip render. Each panel exposes setVisible().
const io = new IntersectionObserver(entries => {
  for (const e of entries) {
    const id = e.target.dataset.panelId;
    const panel = state.panels.get(id);
    if (panel) panel.setVisible(e.isIntersecting);
  }
}, {root: null, threshold: 0.05});
for (const p of state.panels.values()) io.observe(p.root);

document.addEventListener('visibilitychange', () => {
  const hidden = document.visibilityState === 'hidden';
  for (const p of state.panels.values()) p.setVisible(!hidden);
});

// show_topics toggle in DashboardNodeConfig: skip instantiating the all-topics
// inspector entirely + hide its host div so the page doesn't reserve space.
if (window.__dashCfg?.show_topics !== false) {
  const {AllTopicsInspector} = await import('./panels/all-topics.js');
  new AllTopicsInspector(document.getElementById('all-topics-host'), conn);
} else {
  document.getElementById('all-topics-host').style.display = 'none';
}

setInterval(() => {
  const d = new Date();
  document.getElementById('clock').textContent =
    `${d.getHours()}:${String(d.getMinutes()).padStart(2,'0')}:${String(d.getSeconds()).padStart(2,'0')}`;
}, 1000);

// Rev 1: poll /api/health every 5s; toggle the no-ROS-graph banner.
async function pollHealth() {
  try {
    const r = await fetch('/api/health');
    if (!r.ok) throw 0;
    const h = await r.json();
    document.getElementById('ros-graph-banner').hidden = h.ros_graph_visible;
  } catch (_) {
    document.getElementById('ros-graph-banner').hidden = false;
  }
}
pollHealth();
setInterval(pollHealth, 5000);

window.__dash = {state, conn};
