// all-topics.js — Stratum 3 inspector; auto-discovered topic list w/ filter + groups.
import {renderRaw} from '../raw-inspector.js';

const MAX_OPEN = 5;

export class AllTopicsInspector {
  constructor(host, conn) {
    this.host = host; this.conn = conn;
    this._filter = '';
    this._opened = new Set();
    this._lastTopics = {};
    this._build();
    this._timer = setInterval(() => this._refresh(), 2000);
    this._refresh();
    window.addEventListener('topic-update', e => {
      if (this._opened.has(e.detail.topic)) this._renderRow(e.detail.topic, e.detail.entry, true);
    });
  }

  _build() {
    this.host.innerHTML = `
      <h3>All topics <span id="all-topics-count">(—)</span></h3>
      <input id="all-topics-filter" placeholder="filter…" style="background:#1a1a1a; color:#ddd; border:1px solid #333; padding:2px 6px; font:inherit; width:100%; margin-bottom:6px;">
      <div id="all-topics-list"></div>`;
    this.host.querySelector('#all-topics-filter').oninput = e => { this._filter = e.target.value.toLowerCase(); this._renderList(); };
  }

  async _refresh() {
    try {
      const r = await fetch('/api/topics');
      const next = await r.json();
      const prevKeys = new Set(Object.keys(this._lastTopics));
      const nextKeys = new Set(Object.keys(next));
      this._lastTopics = next;
      this.host.querySelector('#all-topics-count').textContent = `(${nextKeys.size})`;
      // Only rebuild the list if the topic-name SET changed. Otherwise
      // header/rate updates flow via the topic-update listener (_renderRow),
      // and expanded rows stay expanded.
      const sameTopics = prevKeys.size === nextKeys.size
        && [...prevKeys].every(k => nextKeys.has(k));
      if (!sameTopics) this._renderList();
    } catch (_) {}
  }

  _renderList() {
    const list = this.host.querySelector('#all-topics-list');
    list.innerHTML = '';
    const grouped = {};
    for (const [topic, entry] of Object.entries(this._lastTopics)) {
      if (this._filter && !topic.toLowerCase().includes(this._filter)) continue;
      const seg = topic.split('/').filter(Boolean)[0] || '(root)';
      (grouped[seg] = grouped[seg] || []).push([topic, entry]);
    }
    for (const seg of Object.keys(grouped).sort()) {
      const h = document.createElement('h4'); h.textContent = `/${seg}/`; h.style.cssText = 'margin-top:6px; color:#888; font-size:0.85em;';
      list.appendChild(h);
      for (const [topic, entry] of grouped[seg]) {
        const row = document.createElement('div');
        row.dataset.topic = topic; row.className = 'panel library-row';
        row.innerHTML = `<div class="panel-header" style="cursor:pointer;"><span class="dot ${_color(entry.age_s)}"></span><span class="name">${topic}</span><span class="rate">${(entry.rate_hz||0).toFixed(1)} Hz</span><button class="expand">▾</button></div><div class="panel-body" style="display:none;"></div>`;
        row.querySelector('.expand').onclick = e => { e.stopPropagation(); this._toggle(topic, row); };
        row.querySelector('.panel-header').onclick = () => this._toggle(topic, row);
        list.appendChild(row);
        // Restore "open" state across re-renders (filter change, new topic).
        if (this._opened.has(topic)) {
          const body = row.querySelector('.panel-body');
          body.style.display = 'block';
          if (entry?.last_msg) body.appendChild(renderRaw(entry.last_msg, topic));
        }
      }
    }
  }

  _toggle(topic, row) {
    const body = row.querySelector('.panel-body');
    const open = body.style.display !== 'none';
    if (!open && this._opened.size >= MAX_OPEN) {
      if (!confirm(`Already viewing ${MAX_OPEN} topics; open another anyway?`)) return;
    }
    if (open) {
      this._opened.delete(topic); this.conn.unsub(topic);
      body.style.display = 'none'; body.innerHTML = '';
    } else {
      this._opened.add(topic); this.conn.sub(topic);
      body.style.display = 'block';
      const entry = this._lastTopics[topic];
      if (entry?.last_msg) body.appendChild(renderRaw(entry.last_msg, topic));
    }
  }

  _renderRow(topic, entry, alreadyOpen) {
    const row = this.host.querySelector(`[data-topic="${CSS.escape(topic)}"]`);
    if (!row) return;
    row.querySelector('.dot').className = `dot ${_color(entry.age_s)}`;
    row.querySelector('.rate').textContent = `${(entry.rate_hz||0).toFixed(1)} Hz`;
    if (alreadyOpen && entry.last_msg) {
      const body = row.querySelector('.panel-body');
      body.innerHTML = ''; body.appendChild(renderRaw(entry.last_msg, topic));
    }
  }
}

function _color(age) {
  if (age == null) return 'unknown';
  if (age <= 0.2) return 'green'; if (age <= 2.0) return 'yellow'; return 'red';
}
