// brain.js — hero panel for the high-level strategy node.
// Backed by /brain/status (std_msgs/String JSON, ~2 Hz).
import {PanelBase} from '../panel-base.js';
import {createCanvas} from '../charts.js';
import {drawMarkerArray} from '../markers.js';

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
    .brain-panel .brain-mute  { color:#888; }
    .brain-panel ol.brain-plan { list-style:none; padding:0; margin:6px 0 0 0; font-size:0.85em; }
    .brain-panel ol.brain-plan li { padding:2px 4px 2px 14px; border-left:2px solid transparent; color:#888; }
    .brain-panel ol.brain-plan li.done    { color:#666; }
    .brain-panel ol.brain-plan li.current { color:#e6edf3; border-left-color:#3fb950; background:#1a1a1a; font-weight:bold; }
    .brain-panel ol.brain-plan li.todo    { color:#bbb; }
    .brain-panel ol.brain-plan li .glyph  { display:inline-block; width:14px; margin-left:-14px; }
    .brain-panel .brain-pickups span.ok   { color:#3fb950; }
    .brain-panel .brain-pickups span.skip { color:#888; }
  `;
  document.head.appendChild(style);
}

export default class BrainPanel extends PanelBase {
  static id = 'brain';
  static displayName = 'brain';
  static defaultPlacement = 'hero';
  static topics = [
    {name: '/brain/status'},
    {name: '/brain_rides_marker'},
    {name: '/brain_target_marker'},
    {name: '/pose_estimate'},
    {name: '/game_state'},
    {name: '/taxi_state'},
    {name: '/picked_up'},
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
    if (!s.play_game)                    return ['GAME_OFF',            'GAME OFF'];
    if (!s.initialpose_received)         return ['WAITING_INITIALPOSE', 'WAITING INITIALPOSE'];
    if ((s.graph?.prm_nodes ?? 0) === 0) return ['WAITING_PRM',         'WAITING PRM'];
    if (!s.game)                         return ['WAITING_GAME',        'WAITING GAME STATE'];
    if (s.plan && s.plan.seq && s.plan.cursor >= s.plan.seq.length)
                                         return ['PLAN_DONE',           'PLAN DONE'];
    if (s.leg_state === 'driving')       return ['DRIVING',             'DRIVING'];
    return ['IDLE', 'IDLE'];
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

    // ---- badge ----
    const badge = document.createElement('div');
    badge.className = 'brain-badge';
    badge.style.background = STATE_COLORS[key] || STATE_COLORS.UNKNOWN;
    badge.textContent = label;
    this.body.appendChild(badge);

    // time-in-state appended next to badge
    if (s && s.leg_state_since_ns != null && s.t_ns != null) {
      const dt = (s.t_ns - s.leg_state_since_ns) * 1e-9;
      const tt = document.createElement('span');
      tt.className = 'brain-mute';
      tt.style.marginLeft = '6px';
      tt.style.fontSize = '0.85em';
      tt.textContent = `${dt.toFixed(1)}s in state`;
      this.body.appendChild(tt);
    }

    // ---- current target ----
    const tgt = s?.current_target;
    const tgtRow = document.createElement('div');
    tgtRow.className = 'brain-row';
    if (tgt) {
      tgtRow.innerHTML = `target: <b>${tgt.label || tgt.kind}</b> (${tgt.kind}) @ (${tgt.x.toFixed(2)}, ${tgt.y.toFixed(2)}, ${tgt.theta_deg.toFixed(0)}°)`;
    } else {
      tgtRow.innerHTML = '<span class="brain-mute">target: —</span>';
    }
    this.body.appendChild(tgtRow);

    // ---- scoreboard ----
    if (s?.game) {
      const g = s.game;
      const sb = document.createElement('div');
      sb.className = 'brain-row';
      const cost = s.plan?.cost;
      const costStr = (cost == null) ? '—' : `${cost.toFixed(2)} m`;
      const cabStr = (g.cab && g.cab.length) ? `[${g.cab.join(',')}]` : '[]';
      sb.innerHTML =
        `score <b>${g.score ?? '—'}</b> · ` +
        `rides <b>${g.rides_remaining}</b> · ` +
        `⏱ ${this._fmtTime(g.time_left_s)} · ` +
        `cab ${cabStr} · ` +
        `cost ${costStr}`;
      this.body.appendChild(sb);
    }

    // ---- map canvas ----
    const {ctx, w, h} = createCanvas(this.body, {width: 220, height: 160});
    this._drawMap(ctx, w, h, s);

    // ---- plan list ----
    this._renderPlanList(s);

    // ---- gating ----
    const gatingRow = document.createElement('div');
    gatingRow.className = 'brain-row';
    if (!s) {
      gatingRow.innerHTML = '<span class="brain-mute">gating: —</span>';
    } else if (!s.initialpose_received) {
      gatingRow.innerHTML = '<span class="brain-mute">gating: waiting for initialpose</span>';
    } else if (s.goal_sent_age_s == null) {
      gatingRow.innerHTML = '<span class="brain-mute">gating: no goal sent yet</span>';
    } else {
      gatingRow.innerHTML = `gating: armed (${s.goal_sent_age_s.toFixed(1)}s since goal)`;
    }
    this.body.appendChild(gatingRow);

    // ---- recent pickups ----
    if (s?.recent_pickups?.length) {
      const row = document.createElement('div');
      row.className = 'brain-row brain-pickups';
      row.innerHTML = 'recent: ' + s.recent_pickups.map(p =>
        `<span class="${p.after_goal ? 'ok' : 'skip'}">#${p.id} ${p.after_goal ? '✓' : '✗'} ${p.age_s.toFixed(1)}s</span>`
      ).join(' · ');
      this.body.appendChild(row);
    }
  }

  _renderPlanList(s) {
    const ol = document.createElement('ol');
    ol.className = 'brain-plan';
    if (!s || !s.plan || !s.plan.seq || s.plan.seq.length === 0) {
      const li = document.createElement('li');
      li.innerHTML = '<span class="brain-mute">no plan yet</span>';
      ol.appendChild(li);
      this.body.appendChild(ol);
      return;
    }
    const seq = s.plan.seq;
    const cur = s.plan.cursor;
    for (let i = 0; i < seq.length; i++) {
      const step = seq[i];
      const li = document.createElement('li');
      let cls;
      let glyph;
      if (i < cur)        { cls = 'done';    glyph = '✓'; }
      else if (i === cur) { cls = 'current'; glyph = '▶'; }
      else                { cls = 'todo';    glyph = ' '; }
      li.className = cls;
      const text = step.kind === 'start'
        ? 'start'
        : `${step.kind} ${step.label}`;
      li.innerHTML = `<span class="glyph">${glyph}</span>${text} <span class="brain-mute">(${step.x.toFixed(2)}, ${step.y.toFixed(2)})</span>`;
      ol.appendChild(li);
    }
    this.body.appendChild(ol);
  }

  // world (x, y) [m] -> canvas (px). Centered, 5 px/m. Rotation deg from
  // DashboardNodeConfig.map_rotation_deg (default 180). Matches planner.js so
  // the two map overlays stay consistent.
  _project(w, h) {
    const rot = (window.__dashCfg?.map_rotation_deg ?? 180) * Math.PI / 180;
    const c = Math.cos(rot), s = Math.sin(rot);
    return (x, y) => [w/2 + (c*x - s*y) * 5, h/2 - (s*x + c*y) * 5];
  }

  _drawMap(ctx, w, h, s) {
    ctx.fillStyle = '#111';
    ctx.fillRect(0, 0, w, h);
    const project = this._project(w, h);

    // 1) rides markers (green pickup dots + orange dropoff dots)
    const rides = this._lastByTopic.get('/brain_rides_marker')?.last_msg;
    if (rides) drawMarkerArray(ctx, rides, project);

    // 2) plan polyline -- faded for done legs, bold for active leg, thin for future
    if (s?.plan?.seq && s.plan.seq.length > 1) {
      const seq = s.plan.seq;
      const cur = s.plan.cursor;
      for (let i = 1; i < seq.length; i++) {
        const [x0, y0] = project(seq[i-1].x, seq[i-1].y);
        const [x1, y1] = project(seq[i].x,   seq[i].y);
        if (i < cur) {
          ctx.strokeStyle = '#33444a'; ctx.lineWidth = 1;  // done -- faded
        } else if (i === cur) {
          ctx.strokeStyle = '#3fb950'; ctx.lineWidth = 2;  // active -- bold
        } else {
          ctx.strokeStyle = '#1f6feb'; ctx.lineWidth = 1;  // future -- thin
        }
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
      }
    }

    // 3) brain target marker (red dot)
    const tgtMarker = this._lastByTopic.get('/brain_target_marker')?.last_msg;
    if (tgtMarker) drawMarkerArray(ctx, tgtMarker, project);

    // 4) cab position (blue dot) from /pose_estimate
    const pose = this._lastByTopic.get('/pose_estimate')?.last_msg?.pose?.position;
    if (pose) {
      const [px, py] = project(pose.x, pose.y);
      ctx.fillStyle = '#1f6feb';
      ctx.beginPath();
      ctx.arc(px, py, 4, 0, 2*Math.PI);
      ctx.fill();
    }
  }
}
