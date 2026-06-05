// odometry.js — library default.
import {PanelBase} from '../panel-base.js';
import {createCanvas} from '../charts.js';

export default class OdometryPanel extends PanelBase {
  static id = 'odometry';
  static displayName = 'odometry';
  static topics = [{name: '/odom'}];
  static defaultPlacement = 'library';

  constructor(...a) { super(...a); this._trail = []; }

  _onTopicUpdate(detail) {
    super._onTopicUpdate(detail);
    if (detail.topic !== '/odom') return;
    const p = detail.entry.last_msg?.pose?.pose?.position;
    if (!p) return;
    this._trail.push({x: p.x, y: p.y});
    if (this._trail.length > 600) this._trail.shift();   // ~30s @ 20Hz
  }

  renderSummary() {
    this.body.innerHTML = '';
    const m = this._lastByTopic.get('/odom')?.last_msg;
    const p = m?.pose?.pose?.position;
    const v = m?.twist?.twist;
    const readout = document.createElement('div');
    readout.style.fontSize = '0.85em';
    if (p) readout.innerHTML = `x=${p.x.toFixed(2)} y=${p.y.toFixed(2)} · vx=${(v?.linear?.x ?? 0).toFixed(2)} ωz=${(v?.angular?.z ?? 0).toFixed(2)}`;
    else readout.textContent = 'no odom';
    this.body.appendChild(readout);

    const {ctx, w, h} = createCanvas(this.body, {width: 180, height: 90});
    ctx.fillStyle = '#1a1a1a'; ctx.fillRect(0,0,w,h);
    if (this._trail.length > 1) {
      ctx.strokeStyle = '#3fb950'; ctx.lineWidth = 1;
      const xs = this._trail.map(t=>t.x), ys = this._trail.map(t=>t.y);
      const xmin = Math.min(...xs), xmax = Math.max(...xs);
      const ymin = Math.min(...ys), ymax = Math.max(...ys);
      const sx = (w - 8) / Math.max(xmax-xmin, 0.01);
      const sy = (h - 8) / Math.max(ymax-ymin, 0.01);
      const s = Math.min(sx, sy);
      ctx.beginPath();
      for (let i = 0; i < this._trail.length; i++) {
        const x = 4 + (this._trail[i].x - xmin)*s;
        const y = h - 4 - (this._trail[i].y - ymin)*s;
        if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
      }
      ctx.stroke();
    }
  }
}
