// gyro.js — virtual library panel; reads /wheel_state.velocity[i] where name=='gyro'.
import {PanelBase} from '../panel-base.js';
import {createCanvas} from '../charts.js';

export default class GyroPanel extends PanelBase {
  static id = 'gyro';
  static displayName = 'gyro';
  static topics = [{name: '/wheel_state'}, {name: '/stationary'}];
  static defaultPlacement = 'library';

  constructor(...a) { super(...a); this._history = []; }

  _onTopicUpdate(detail) {
    super._onTopicUpdate(detail);
    if (detail.topic !== '/wheel_state') return;
    const m = detail.entry.last_msg;
    if (!m?.name || !m?.velocity) return;
    const i = m.name.indexOf('gyro');
    if (i < 0) return;
    const w = m.velocity[i];
    this._history.push({t: detail.entry.last_seen, v: w});
    if (this._history.length > 300) this._history.shift();
  }

  renderSummary() {
    this.body.innerHTML = '';
    const m = this._lastByTopic.get('/wheel_state')?.last_msg;
    const stationary = this._lastByTopic.get('/stationary')?.last_msg?.data === true;
    const i = m?.name?.indexOf('gyro') ?? -1;
    const wz = (i >= 0) ? m.velocity[i] : null;
    const phi = (i >= 0) ? m.position[i] : null;
    const readout = document.createElement('div');
    readout.style.fontSize = '0.85em';
    readout.innerHTML = `ωz=${wz!=null?wz.toFixed(3):'—'} rad/s · φ=${phi!=null?(phi*180/Math.PI).toFixed(1):'—'}° · ` +
      `<span style="color:${stationary?'#3fb950':'#888'};">${stationary?'STATIONARY':'moving'}</span>`;
    this.body.appendChild(readout);

    // gauge
    const {ctx, w, h} = createCanvas(this.body, {width: 100, height: 60});
    ctx.fillStyle = '#1a1a1a'; ctx.fillRect(0,0,w,h);
    ctx.strokeStyle = '#444'; ctx.beginPath(); ctx.arc(w/2, h, 35, Math.PI, 2*Math.PI); ctx.stroke();
    if (wz != null) {
      const a = Math.PI + Math.max(-1, Math.min(1, wz/2)) * Math.PI;
      ctx.strokeStyle = '#d29922'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(w/2, h); ctx.lineTo(w/2 + Math.cos(a)*30, h + Math.sin(a)*30); ctx.stroke();
    }

    // Rev 1: drift sparkline only shown while /stationary == true, per spec.
    if (stationary) {
      const {ctx: ctx2, w: w2, h: h2} = createCanvas(this.body, {width: 180, height: 30});
      ctx2.fillStyle = '#1a1a1a'; ctx2.fillRect(0,0,w2,h2);
      if (this._history.length > 1) {
        const vs = this._history.map(p=>p.v);
        const min = Math.min(...vs), max = Math.max(...vs), span = (max-min) || 1;
        ctx2.strokeStyle = '#3fb950';
        ctx2.beginPath();
        for (let i = 0; i < this._history.length; i++) {
          const x = (i/this._history.length)*w2;
          const y = h2 - ((this._history[i].v-min)/span)*h2;
          if (i===0) ctx2.moveTo(x,y); else ctx2.lineTo(x,y);
        }
        ctx2.stroke();
      }
    } else {
      const placeholder = document.createElement('div');
      placeholder.style.cssText = 'font-size:0.75em; color:#666;';
      placeholder.textContent = '(drift view: stationary required)';
      this.body.appendChild(placeholder);
    }
  }
}
