// brain.js -- hero panel for the high-level strategy node.
// Backed by /brain/status (std_msgs/String JSON, ~2 Hz). When expanded the
// panel shows the cleaned /game_state and /taxi_state views in addition.
import {PanelBase} from '../panel-base.js';

const STATE_COLORS = {
  GAME_OFF:           '#555',
  WAITING_INITIALPOSE:'#d29922',
  WAITING_PRM:        '#d29922',
  WAITING_GAME:       '#d29922',
  IDLE:               '#1f6feb',
  DRIVING:            '#3fb950',
  PLAN_DONE:          '#3fb950',
  UNKNOWN:            '#444',
};

let _cssInjected = false;
function _injectCss() {
  if (_cssInjected) return;
  _cssInjected = true;
  const style = document.createElement('style');
  style.textContent = `
    .brain-panel .brain-badge { display:inline-block; padding:2px 8px; border-radius:3px; font-weight:bold; color:#fff; }
    .brain-panel .brain-row   { margin-top:4px; font-size:0.85em; color:#bbb; }
    .brain-panel .brain-secondary { color:#888; }
    .brain-panel .brain-plan { margin:8px 0 0 0; }
    .brain-panel .brain-plan-current { display:flex; justify-content:space-between; align-items:baseline; padding:5px 8px; border-left:3px solid #3fb950; background:#0d1f0d; color:#e6edf3; font-weight:bold; font-size:1em; }
    .brain-panel .brain-plan-current .brain-plan-coords { font-size:0.8em; color:#7ee787; font-weight:normal; }
    .brain-panel ol.brain-plan-steps { list-style:none; padding:0; margin:2px 0 0 0; font-size:0.85em; }
    .brain-panel ol.brain-plan-steps li { display:flex; justify-content:space-between; align-items:baseline; padding:2px 8px; color:#bbb; border-left:3px solid transparent; }
    .brain-panel ol.brain-plan-steps li .brain-plan-coords { color:#666; font-size:0.85em; }
    .brain-panel .brain-plan-none { padding:4px 8px; font-size:0.85em; color:#666; font-style:italic; }
    .brain-panel table.brain-rides { width:100%; border-collapse:collapse; font-size:0.85em; margin-top:6px; }
    .brain-panel table.brain-rides th, .brain-panel table.brain-rides td { padding:2px 6px; text-align:left; }
    .brain-panel table.brain-rides th { color:#888; font-weight:normal; border-bottom:1px solid #333; }
    .brain-panel table.brain-rides td { color:#bbb; }
    .brain-panel h4.brain-section { margin:10px 0 2px 0; font-size:0.85em; color:#888; font-weight:normal; text-transform:uppercase; letter-spacing:0.05em; }
    .brain-panel .brain-restrat { margin-top:4px; padding:3px 8px; border-left:3px solid #d29922; background:#1a1500; color:#d29922; font-size:0.85em; }
  `;
  document.head.appendChild(style);
}

export default class BrainPanel extends PanelBase {
  static id = 'brain';
  static displayName = 'brain';
  static defaultPlacement = 'hero';
  // Only subscribe to topics the panel actually renders. /brain/status carries
  // recent_pickups in its JSON, so subscribing to /picked_up here would just
  // trigger redundant full DOM rebuilds. The map canvas was removed, so the
  // panel no longer needs /pose_estimate either (50 Hz -> wasted re-renders).
  static topics = [
    {name: '/brain/status'},
    {name: '/game_state'},
    {name: '/taxi_state'},
  ];

  constructor(...args) {
    super(...args);
    _injectCss();
    this.root.classList.add('brain-panel');
  }

  _parseStatus() {
    const raw = this._lastByTopic.get('/brain/status')?.last_msg?.data;
    if (typeof raw !== 'string') return null;
    try { return JSON.parse(raw); } catch (_) { return null; }
  }

  _stateLabel(s) {
    if (!s) return ['UNKNOWN', 'no /brain/status yet'];
    if (!s.play_game)                    return ['GAME_OFF',            'game off'];
    if (!s.initialpose_received)         return ['WAITING_INITIALPOSE', 'waiting for initialpose'];
    if ((s.graph?.prm_nodes ?? 0) === 0) return ['WAITING_PRM',         'waiting for PRM'];
    if (!s.game)                         return ['WAITING_GAME',        'waiting for game state'];
    if (s.plan && s.plan.seq && s.plan.seq.length === 0)
                                         return ['PLAN_DONE',           'plan done'];
    if (s.leg_state === 'driving')       return ['DRIVING',             'driving'];
    return ['IDLE', 'idle'];
  }

  _fmtTime(s) {
    if (s == null || !isFinite(s)) return '—';
    const sec = Math.max(0, Math.floor(s));
    const m = Math.floor(sec / 60);
    const r = sec - m * 60;
    return `${m}:${String(r).padStart(2, '0')}`;
  }

  renderSummary() {
    this.body.innerHTML = '';
    const s = this._parseStatus();
    const [key, label] = this._stateLabel(s);

    // ---- state badge ----
    const badge = document.createElement('div');
    badge.className = 'brain-badge';
    badge.style.background = STATE_COLORS[key] || STATE_COLORS.UNKNOWN;
    badge.textContent = label;
    this.body.appendChild(badge);

    if (s && s.leg_state_since_ns != null && s.t_ns != null) {
      const dt = (s.t_ns - s.leg_state_since_ns) * 1e-9;
      const tt = document.createElement('span');
      tt.className = 'brain-secondary';
      tt.style.marginLeft = '6px';
      tt.style.fontSize = '0.85em';
      tt.textContent = `${dt.toFixed(1)}s in state`;
      this.body.appendChild(tt);
    }

    // ---- restrategize banner (shown for 15s after event) ----
    const rs = s?.restrategize;
    if (rs && rs.age_s < 15) {
      const row = document.createElement('div');
      row.className = 'brain-restrat';
      row.textContent = `restrategizing: ${rs.reason || 'unknown'} (${rs.age_s.toFixed(1)}s ago)`;
      this.body.appendChild(row);
    }

    // ---- current target ----
    const tgt = s?.current_target;
    const tgtRow = document.createElement('div');
    tgtRow.className = 'brain-row';
    if (tgt) {
      const lbl = tgt.label || tgt.kind;
      tgtRow.innerHTML = `target: <b>${tgt.kind} ${lbl}</b> at (${tgt.x.toFixed(2)}, ${tgt.y.toFixed(2)}), heading ${tgt.theta_deg.toFixed(0)}°`;
    } else {
      tgtRow.innerHTML = '<span class="brain-secondary">target: none</span>';
    }
    this.body.appendChild(tgtRow);

    // ---- scoreboard (labeled, no decorative emoji) ----
    if (s?.game) {
      const g = s.game;
      const score = s.plan?.score;
      const scoreStr = (score == null) ? '—' : score.toFixed(2);
      const cab    = (g.cab && g.cab.length) ? g.cab.join(', ') : 'empty';
      const sb = document.createElement('div');
      sb.className = 'brain-row';
      sb.innerHTML =
        `score <b>${g.score ?? '—'}</b>` +
        ` &nbsp;·&nbsp; rides remaining <b>${g.rides_remaining}</b>` +
        ` &nbsp;·&nbsp; time left <b>${this._fmtTime(g.time_left_s)}</b>` +
        ` &nbsp;·&nbsp; carrying ${cab}` +
        ` &nbsp;·&nbsp; score ${scoreStr}`;
      this.body.appendChild(sb);
    }

    // ---- plan list ----
    this._renderPlanList(s);

    // ---- gating ----
    const gatingRow = document.createElement('div');
    gatingRow.className = 'brain-row';
    if (!s) {
      gatingRow.innerHTML = '<span class="brain-secondary">gating: —</span>';
    } else if (!s.initialpose_received) {
      gatingRow.innerHTML = '<span class="brain-secondary">gating: waiting for initialpose</span>';
    } else if (s.goal_sent_age_s == null) {
      gatingRow.innerHTML = '<span class="brain-secondary">gating: no goal sent yet</span>';
    } else {
      gatingRow.innerHTML = `gating: waiting for pickup (${s.goal_sent_age_s.toFixed(1)}s since goal sent)`;
    }
    this.body.appendChild(gatingRow);

    // ---- recent pickups (count + ages, no glyph clutter) ----
    if (s?.recent_pickups?.length) {
      const row = document.createElement('div');
      row.className = 'brain-row';
      row.innerHTML = 'recent pickups: ' + s.recent_pickups.map(p => {
        const id  = p?.id ?? '?';
        const age = (typeof p?.age_s === 'number') ? p.age_s.toFixed(1) : '—';
        const tag = p?.after_goal === false ? ' (ignored: pre-goal)' : '';
        return `#${id} ${age}s ago${tag}`;
      }).join(' &nbsp;·&nbsp; ');
      this.body.appendChild(row);
    }
  }

  _renderPlanList(s) {
    const wrap = document.createElement('div');
    wrap.className = 'brain-plan';

    if (!s) {
      const d = document.createElement('div');
      d.className = 'brain-plan-none';
      d.textContent = 'waiting for brain...';
      wrap.appendChild(d);
      this.body.appendChild(wrap);
      return;
    }

    const seq = s.plan?.seq ?? [];
    if (seq.length === 0) {
      const d = document.createElement('div');
      d.className = 'brain-plan-none';
      const status = s.plan_status;
      if (!s.initialpose_received)              d.textContent = 'waiting for initialpose';
      else if ((s.graph?.prm_nodes ?? 0) === 0) d.textContent = 'waiting for PRM graph';
      else if (!s.game)                         d.textContent = 'waiting for game state';
      else if (status === 'done')               d.textContent = 'plan complete';
      else                                      d.textContent = 'waiting for rides';
      wrap.appendChild(d);
      this.body.appendChild(wrap);
      return;
    }

    // Current step (index 0) -- large, bold, unmissable
    const cur = seq[0];
    const curDiv = document.createElement('div');
    curDiv.className = 'brain-plan-current';
    curDiv.innerHTML =
      `<span>${cur.kind.toUpperCase()} ${cur.label}</span>` +
      `<span class="brain-plan-coords">(${cur.x.toFixed(2)}, ${cur.y.toFixed(2)})</span>`;
    wrap.appendChild(curDiv);

    // Remaining steps
    if (seq.length > 1) {
      const ol = document.createElement('ol');
      ol.className = 'brain-plan-steps';
      for (let i = 1; i < seq.length; i++) {
        const step = seq[i];
        if (step.kind === 'start' || step.kind === 'abandon') continue;
        const li = document.createElement('li');
        li.innerHTML =
          `<span>${i}. ${step.kind} ${step.label}</span>` +
          `<span class="brain-plan-coords">(${step.x.toFixed(2)}, ${step.y.toFixed(2)})</span>`;
        ol.appendChild(li);
      }
      wrap.appendChild(ol);
    }

    this.body.appendChild(wrap);
  }

  // Expanded view: same summary widget at the top, then the cleaned
  // /game_state and /taxi_state breakdowns below.
  renderExpanded() {
    this.renderSummary();
    this._renderGameDetail();
    this._renderTaxiDetail();
  }

  _renderGameDetail() {
    const gs = this._lastByTopic.get('/game_state')?.last_msg;
    const status = this._parseStatus();
    const h = document.createElement('h4');
    h.className = 'brain-section';
    h.textContent = '/game_state';
    this.body.appendChild(h);
    if (!gs) {
      const p = document.createElement('div');
      p.className = 'brain-row brain-secondary';
      p.textContent = 'not received yet';
      this.body.appendChild(p);
      return;
    }
    const tl = gs.game_time_left;
    const tlSec = (tl && tl.sec != null)
      ? (tl.sec + (tl.nanosec ?? 0) * 1e-9) : null;
    const meta = document.createElement('div');
    meta.className = 'brain-row';
    meta.innerHTML = `time left <b>${this._fmtTime(tlSec)}</b> &nbsp;·&nbsp; ${gs.rides?.length ?? 0} ride(s) outstanding`;
    this.body.appendChild(meta);

    if (gs.rides?.length) {
      // ride_labels.game is parallel to gs.rides -- brain assigns time-based
      // stable ids so P/D/C share the same i per passenger across lifecycle.
      const labels = status?.ride_labels?.game ?? [];
      this.body.appendChild(this._ridesTable(gs.rides, labels, 'P'));
    }
  }

  _renderTaxiDetail() {
    const ts = this._lastByTopic.get('/taxi_state')?.last_msg;
    const status = this._parseStatus();
    const h = document.createElement('h4');
    h.className = 'brain-section';
    h.textContent = '/taxi_state';
    this.body.appendChild(h);
    if (!ts) {
      const p = document.createElement('div');
      p.className = 'brain-row brain-secondary';
      p.textContent = 'not received yet';
      this.body.appendChild(p);
      return;
    }
    const meta = document.createElement('div');
    meta.className = 'brain-row';
    meta.innerHTML = `score <b>${ts.score ?? 0}</b> &nbsp;·&nbsp; ready ${ts.ready ? 'yes' : 'no'} &nbsp;·&nbsp; carrying ${ts.rides?.length ?? 0}/2`;
    this.body.appendChild(meta);

    if (ts.rides?.length) {
      const labels = status?.ride_labels?.cab ?? [];
      this.body.appendChild(this._ridesTable(ts.rides, labels, 'C'));
    }
  }

  _ridesTable(rides, labels, prefix) {
    const tbl = document.createElement('table');
    tbl.className = 'brain-rides';
    const head = document.createElement('tr');
    head.innerHTML = '<th>id</th><th>price</th><th>time left</th><th>pickup</th><th>dropoff</th>';
    tbl.appendChild(head);
    rides.forEach((r, i) => {
      const tr = document.createElement('tr');
      const tl = r.ride_time_left;
      const tlSec = (tl && tl.sec != null) ? (tl.sec + (tl.nanosec ?? 0) * 1e-9) : null;
      const sp = r.start_point ?? {x: 0, y: 0};
      const ep = r.end_point   ?? {x: 0, y: 0};
      // Fallback to positional label only if brain hasn't tagged this ride
      // yet (one-tick race between cb_game/cb_taxi and the next telemetry pub).
      const tag = labels[i] || `${prefix}?`;
      tr.innerHTML =
        `<td>${tag}</td>` +
        `<td>${r.price ?? '—'}</td>` +
        `<td>${this._fmtTime(tlSec)}</td>` +
        `<td>(${sp.x?.toFixed?.(2) ?? '—'}, ${sp.y?.toFixed?.(2) ?? '—'})</td>` +
        `<td>(${ep.x?.toFixed?.(2) ?? '—'}, ${ep.y?.toFixed?.(2) ?? '—'})</td>`;
      tbl.appendChild(tr);
    });
    return tbl;
  }
}
