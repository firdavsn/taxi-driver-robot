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

    const {ctx, w, h} = createCanvas(this.body, {width: 180, height: 140});
    this._drawMap(ctx, w, h);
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
    // world (x, y) in meters -> canvas (px). Centered, 5 px/m scale.
    return (x, y) => [w/2 + x * 5, h/2 - y * 5];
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
