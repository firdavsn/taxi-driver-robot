// panel-base.js — PanelBase: header, freshness, pin, expand, body host.
import {renderRaw} from './raw-inspector.js';

function colorAge(age_s) {
  if (age_s == null) return 'unknown';
  if (age_s <= 0.2) return 'green';
  if (age_s <= 2.0) return 'yellow';
  return 'red';
}

export class PanelBase {
  static id = 'base';
  static displayName = 'base';
  static topics = [];
  static defaultPlacement = 'library';

  constructor(layoutCfg, hooks) {
    this.cfg = layoutCfg;
    this.hooks = hooks;  // {onPin, onExpand, onReorder}
    this.root = document.createElement('div');
    this.root.className = 'panel';
    this.root.dataset.panelId = this.constructor.id;
    // Init state BEFORE _build so the initial renderSummary call has a Map.
    this._visible = true;
    this._lastByTopic = new Map();
    // Persistent set of <details>-paths open in the raw inspector. Survives
    // re-renders so a user-expanded tree node doesn't snap shut every topic
    // tick. Mutated by raw-inspector.js via the openPaths argument.
    this._rawOpenPaths = new Set();
    this._build();
    window.addEventListener('topic-update', e => this._onTopicUpdate(e.detail));
    // Defer initial paint so subclass constructors finish setting their own
    // state (e.g. odometry._trail, gyro._history) BEFORE renderSummary runs.
    setTimeout(() => { try { this.renderSummary(); } catch (e) { console.error(`panel ${this.constructor.id}:`, e); } }, 0);
  }

  _build() {
    const P = this.constructor;
    this.root.innerHTML = `
      <div class="panel-header">
        <span class="dot unknown"></span>
        <span class="name">${P.displayName}</span>
        <span class="rate"></span>
        <span class="controls">
          <button class="up">▲</button>
          <button class="down">▼</button>
          <button class="pin">📌</button>
          <button class="expand">▾</button>
        </span>
      </div>
      <div class="panel-body"></div>
    `;
    this.dot = this.root.querySelector('.dot');
    this.rateEl = this.root.querySelector('.rate');
    this.body = this.root.querySelector('.panel-body');
    this.root.querySelector('.pin').classList.toggle('pinned', this.cfg.placement === 'hero');
    if (!this.cfg.expanded) this.root.classList.add('collapsed');

    this.root.querySelector('.pin').onclick = e => { e.stopPropagation(); this.hooks.onPin(this); };
    this.root.querySelector('.expand').onclick = e => { e.stopPropagation(); this.toggle(); };
    this.root.querySelector('.up').onclick   = e => { e.stopPropagation(); this.hooks.onReorder(this, -1); };
    this.root.querySelector('.down').onclick = e => { e.stopPropagation(); this.hooks.onReorder(this, +1); };
    // Header itself is a click target — buttons above stopPropagation, so this
    // only fires when clicking the empty header area (name/dot/rate).
    this.root.querySelector('.panel-header').onclick = () => this.toggle();
    this.root.querySelector('.panel-header').style.cursor = 'pointer';
    // NB: initial renderSummary is deferred from constructor (see above).
  }

  toggle() {
    this.cfg.expanded = !this.cfg.expanded;
    this.root.classList.toggle('collapsed', !this.cfg.expanded);
    // Re-render in the correct mode after the visual switch.
    if (this.cfg.expanded) this.renderExpanded();
    else this.renderSummary();
    this.hooks.onExpand?.(this);
  }

  // child overrides
  renderSummary() { this.body.innerHTML = '<div class="placeholder">no widget</div>'; }
  renderExpanded() {
    // Default expanded view = the panel's normal summary visuals, then the
    // raw inspector for the primary topic below. Without this layering,
    // panels that don't override renderExpanded (autodrive, planner, gyro,
    // etc.) would show ONLY the raw JSON tree when expanded -- the user
    // loses their badges/bars/canvas. The raw inspector's <details> open
    // state survives re-renders via this._rawOpenPaths.
    this.renderSummary();
    const primary = this.constructor.topics[0]?.name;
    if (!primary) return;
    const entry = this._lastByTopic.get(primary);
    if (!entry?.last_msg) return;
    const sep = document.createElement('div');
    sep.style.cssText = 'margin-top:10px; padding-top:6px; border-top:1px solid #222; font-size:0.8em; color:#666;';
    sep.textContent = `raw ${primary}`;
    this.body.appendChild(sep);
    this.body.appendChild(renderRaw(entry.last_msg, primary,
                                    {openPaths: this._rawOpenPaths}));
  }

  _onTopicUpdate({topic, entry}) {
    if (!this.constructor.topics.some(t => t.name === topic)) return;
    this._lastByTopic.set(topic, entry);
    this._updateHeader(entry);
    // When expanded, refresh the expanded view (NOT renderSummary -- that
    // would clobber whatever the panel chose to show in expanded mode,
    // including the raw inspector's open <details> state).
    if (this._visible) {
      if (this.cfg.expanded) this.renderExpanded();
      else this.renderSummary();
    }
  }

  setVisible(v) {
    this._visible = !!v;
    if (v) {
      if (this.cfg.expanded) this.renderExpanded();
      else this.renderSummary();
    }
  }

  _updateHeader(entry) {
    this.dot.className = `dot ${colorAge(entry.age_s)}`;
    const rate = entry.rate_hz ? `${entry.rate_hz.toFixed(1)} Hz` : '';
    const lag = (entry.lag_s != null && Math.abs(entry.lag_s) > 0.01)
      ? ` · lag ${(entry.lag_s * 1000).toFixed(0)} ms` : '';
    this.rateEl.textContent = rate + lag;
  }
}
