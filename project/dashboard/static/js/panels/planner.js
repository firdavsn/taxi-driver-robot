// planner.js — hero default panel. Inferred state from topic activity.
import {PanelBase} from '../panel-base.js';
import {createCanvas} from '../charts.js';
import {drawMarkerArray} from '../markers.js';

const RECENT_S = 1.0;

export default class PlannerPanel extends PanelBase {
  static id = 'planner';
  static displayName = 'plan';
  static topics = [
    {name: '/path'}, {name: '/obstacle_map'},
    {name: '/path_markers'}, {name: '/prm_samples_markers'},
    {name: '/dynamic_obstacles_markers'},
    {name: '/trajopt/qp_infeasible'}, {name: '/trajopt/traj_states'},
    {name: '/trajopt/diag'},
    {name: '/pose_estimate'},
  ];
  static defaultPlacement = 'hero';

  renderSummary() {
    this.body.innerHTML = '';
    const badge = document.createElement('div');
    badge.style.cssText = 'display:inline-block; padding:2px 8px; border-radius:3px; font-weight:bold;';
    const state = this._inferState();
    const color = {
      NO_GOAL:     '#444',
      SAMPLING:    '#a371f7',
      PLANNING:    '#1f6feb',
      TRACKING:    '#3fb950',
      INFEASIBLE:  '#f85149',
    }[state] || '#444';
    badge.style.background = color;
    badge.textContent = state;
    this.body.appendChild(badge);

    const stats = document.createElement('div');
    const path = this._lastByTopic.get('/path')?.last_msg;
    const pathLen = this._pathLength(path);
    stats.style.cssText = 'margin-top:4px; font-size:0.85em; color:#888;';
    stats.textContent = pathLen != null ? `path: ${pathLen.toFixed(2)} m` : 'no path';
    this.body.appendChild(stats);

    // MPC diag is meaningless when the autodrive node isn't configured to
    // use trajopt at all -- plan.py still publishes /trajopt/diag (with
    // skip-count metadata) but the user shouldn't see MPC chrome on a
    // cos_scale or rotate_then_drive run.
    if (window.__dashCfg?.autodrive_driving_strategy === 'trajopt') {
      this._renderMpcDiag();
    }

    const {ctx, w, h} = createCanvas(this.body, {width: 180, height: 140});
    this._drawMap(ctx, w, h);
  }

  _renderMpcDiag() {
    // /trajopt/diag = Float64MultiArray; field order in plan.py pub_mpc_diag.
    const diag = this._lastByTopic.get('/trajopt/diag')?.last_msg?.data;
    if (!Array.isArray(diag) || diag.length < 11) return;
    const [
      solveMean, solveMax,
      dtMean, dtStd,
      nominalMs,
      skips, warmInval, waypts, consecInfeas, slack, tickCount,
    ] = diag;

    const box = document.createElement('div');
    box.style.cssText = 'margin-top:6px; padding:6px; background:#1a1a1a; border:1px solid #333; border-radius:3px; font-size:0.8em; line-height:1.4;';

    // Health summary line — color rolls up worst signal.
    const idle = nominalMs > 0 && dtMean > nominalMs * 1.5;
    const healthColor = (
      consecInfeas > 5 || (warmInval > 50 && dtStd > nominalMs * 0.5) ? '#f85149'
      : (consecInfeas > 0 || slack > 0.5 || idle) ? '#d29922'
      : '#3fb950'
    );
    const healthLabel = (
      consecInfeas > 0 ? `INFEASIBLE × ${consecInfeas|0}`
      : slack > 0.5 ? 'slack engaged'
      : idle ? 'idle/skipping'
      : 'healthy'
    );
    const header = document.createElement('div');
    header.style.cssText = 'display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;';
    header.innerHTML = `<b style="color:${healthColor};">MPC: ${healthLabel}</b><span style="color:#888;">tick #${tickCount|0}</span>`;
    box.appendChild(header);

    // Grid of metrics — 2 columns.
    const grid = document.createElement('div');
    grid.style.cssText = 'display:grid; grid-template-columns:1fr 1fr; gap:2px 8px; color:#bbb;';
    const dtColor = nominalMs > 0 && Math.abs(dtMean - nominalMs) > nominalMs * 0.3 ? '#d29922' : '#bbb';
    const solveColor = solveMax > nominalMs * 0.9 ? '#d29922' : '#bbb';
    const warmColor = warmInval > 20 ? '#d29922' : '#bbb';
    grid.innerHTML = `
      <div>solve <span style="color:${solveColor};">${solveMean.toFixed(1)} / ${solveMax.toFixed(1)} ms</span></div>
      <div>tick <span style="color:${dtColor};">${dtMean.toFixed(1)} ± ${dtStd.toFixed(1)} ms</span></div>
      <div>nominal <span style="color:#888;">${nominalMs.toFixed(0)} ms</span></div>
      <div>skips <span style="color:#888;">${skips|0}</span></div>
      <div>warm inval <span style="color:${warmColor};">${warmInval|0}</span></div>
      <div>waypts <span style="color:#888;">${waypts|0}</span></div>
    `;
    box.appendChild(grid);

    if (slack > 0.5) {
      const slackEl = document.createElement('div');
      slackEl.style.cssText = 'margin-top:4px; color:#d29922; font-size:0.85em;';
      slackEl.textContent = 'obstacle-slack engaged — path hugging walls within dsafe';
      box.appendChild(slackEl);
    }

    this.body.appendChild(box);
  }

  _inferState() {
    const now = (this._lastByTopic.get('/pose_estimate')?.last_seen) || 0;
    const qp = this._lastByTopic.get('/trajopt/qp_infeasible')?.last_msg;
    if (qp?.data === true) return 'INFEASIBLE';
    const hasPath = this._lastByTopic.has('/path');
    if (!hasPath) return 'NO_GOAL';
    const samplesAge = (now - (this._lastByTopic.get('/prm_samples_markers')?.last_seen ?? -1));
    if (samplesAge >= 0 && samplesAge < RECENT_S) return 'SAMPLING';
    const pathAge = now - (this._lastByTopic.get('/path')?.last_seen ?? -1);
    if (pathAge < RECENT_S) return 'PLANNING';
    return 'TRACKING';
  }

  _pathLength(path) {
    if (!path?.poses || !Array.isArray(path.poses)) return null;
    let L = 0;
    for (let i = 1; i < path.poses.length; i++) {
      const a = path.poses[i-1].pose.position;
      const b = path.poses[i].pose.position;
      L += Math.hypot(b.x - a.x, b.y - a.y);
    }
    return L;
  }

  async _fetchObstacleMapFull() {
    // Rev 1: /obstacle_map array is always truncated in normal payloads.
    // One-shot fetch via /api/snapshot?full=true; cache locally.
    if (this._obstacleMapCache) return this._obstacleMapCache;
    try {
      const r = await fetch('/api/snapshot?subs=' + encodeURIComponent('/obstacle_map') + '&full=true');
      const j = await r.json();
      this._obstacleMapCache = j.topics?.['/obstacle_map'] || null;
    } catch (_) {}
    if (this._obstacleMapCache) this.renderSummary();   // re-render once loaded
    return this._obstacleMapCache;
  }

  _project(w, h) {
    // world (x, y) in meters -> canvas (px). Centered, 5 px/m. Rotation deg
    // (CCW) comes from DashboardNodeConfig.map_rotation_deg; default 180 so
    // RViz "up" lines up with panel "up" on the lab map.
    const rot = (window.__dashCfg?.map_rotation_deg ?? 180) * Math.PI / 180;
    const c = Math.cos(rot), s = Math.sin(rot);
    return (x, y) => [w/2 + (c*x - s*y) * 5, h/2 - (s*x + c*y) * 5];
  }

  _drawMap(ctx, w, h) {
    ctx.fillStyle = '#111'; ctx.fillRect(0, 0, w, h);
    const og = this._obstacleMapCache || this._lastByTopic.get('/obstacle_map')?.last_msg;
    if (og?.info && Array.isArray(og.data)) {
      const W = og.info.width, H = og.info.height;
      const sx = w / W, sy = h / H;
      for (let i = 0; i < og.data.length; i++) {
        const v = og.data[i];
        if (v <= 0) continue;
        const x = (i % W) * sx, y = h - (Math.floor(i / W) + 1) * sy;
        ctx.fillStyle = `rgba(255,255,255,${v/100*0.4})`;
        ctx.fillRect(x, y, sx, sy);
      }
    } else if (og?.data?._truncated && !this._obstacleMapFetchStarted) {
      this._obstacleMapFetchStarted = true;
      this._fetchObstacleMapFull();
    }

    const project = this._project(w, h);

    // markers (PRM samples, dynamic obstacles, path markers)
    for (const t of ['/prm_samples_markers', '/dynamic_obstacles_markers', '/path_markers']) {
      const ma = this._lastByTopic.get(t)?.last_msg;
      if (ma) drawMarkerArray(ctx, ma, project);
    }

    // robot
    const pose = this._lastByTopic.get('/pose_estimate')?.last_msg?.pose?.position;
    if (pose) {
      ctx.fillStyle = '#3fb950';
      const [px, py] = project(pose.x, pose.y);
      ctx.beginPath(); ctx.arc(px, py, 3, 0, 2*Math.PI); ctx.fill();
    }
    // path polyline
    const path = this._lastByTopic.get('/path')?.last_msg?.poses;
    if (Array.isArray(path) && path.length > 1) {
      ctx.strokeStyle = '#1f6feb'; ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i < path.length; i++) {
        const p = path[i].pose.position;
        const [x, y] = project(p.x, p.y);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
  }
}
