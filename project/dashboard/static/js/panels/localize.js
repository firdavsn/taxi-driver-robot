// localize.js — hero default panel.
import {PanelBase} from '../panel-base.js';
import {createCanvas} from '../charts.js';
import {drawMarkerArray} from '../markers.js';

export default class LocalizePanel extends PanelBase {
  static id = 'localize';
  static displayName = 'localize';
  static topics = [
    {name: '/pose_estimate'},
    {name: '/visualization_marker_array'},   // shared RViz topic; filter by ns
    {name: '/odom'},
  ];
  static defaultPlacement = 'hero';

  renderSummary() {
    this.body.innerHTML = '';
    const pose = this._lastByTopic.get('/pose_estimate')?.last_msg?.pose;
    const odom = this._lastByTopic.get('/odom')?.last_msg?.pose?.pose;

    const readout = document.createElement('div');
    readout.style.cssText = 'font-size:0.9em; line-height:1.3;';
    if (pose) {
      const p = pose.position, q = pose.orientation;
      const yaw = q ? Math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)) : 0;
      readout.innerHTML = `<b>est:</b> x=${p.x.toFixed(2)} y=${p.y.toFixed(2)} θ=${(yaw*180/Math.PI).toFixed(1)}°`;
    } else {
      readout.textContent = 'no pose estimate yet';
    }
    this.body.appendChild(readout);

    if (pose && odom) {
      const dx = pose.position.x - odom.position.x;
      const dy = pose.position.y - odom.position.y;
      const drift = Math.hypot(dx, dy);
      const driftEl = document.createElement('div');
      driftEl.style.cssText = 'margin-top:3px; font-size:0.85em;';
      const color = drift < 0.05 ? '#3fb950' : drift < 0.2 ? '#d29922' : '#f85149';
      driftEl.innerHTML = `drift vs /odom: <span style="color:${color}">${drift.toFixed(3)} m</span>`;
      this.body.appendChild(driftEl);
    }

    // covariance ellipse
    const {ctx, w, h} = createCanvas(this.body, {width: 120, height: 100});
    ctx.fillStyle = '#1a1a1a'; ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = '#3fb950'; ctx.lineWidth = 1;
    const cov = this._lastByTopic.get('/pose_estimate')?.last_msg?.pose?.covariance;
    if (Array.isArray(cov) && cov.length >= 8) {
      const sx = Math.sqrt(Math.max(cov[0], 1e-6)) * 50;
      const sy = Math.sqrt(Math.max(cov[7], 1e-6)) * 50;
      ctx.beginPath(); ctx.ellipse(w/2, h/2, Math.min(sx, w/2-2), Math.min(sy, h/2-2), 0, 0, 2*Math.PI); ctx.stroke();
    }
    ctx.strokeStyle = '#888'; ctx.beginPath(); ctx.moveTo(w/2-3, h/2); ctx.lineTo(w/2+3, h/2); ctx.moveTo(w/2, h/2-3); ctx.lineTo(w/2, h/2+3); ctx.stroke();

    // Rev 1: render shared /visualization_marker_array, filtered to localize's namespace
    // (this topic is RViz default and may carry markers from other nodes).
    const ma = this._lastByTopic.get('/visualization_marker_array')?.last_msg;
    if (ma) {
      const project = (x, y) => [w/2 + x*40, h/2 - y*40];
      drawMarkerArray(ctx, ma, project, {ns_filter: 'localize'});
    }
  }
}
