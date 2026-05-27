// autodrive.js — hero default panel.
import {PanelBase} from '../panel-base.js';
import {createCanvas} from '../charts.js';

const STATES = {0: 'IDLE', 1: 'DRIVING', 2: 'BLOCKED', 3: 'DONE', 4: 'GAVE_UP'};
const STATE_COLORS = {0: '#444', 1: '#1f6feb', 2: '#d29922', 3: '#3fb950', 4: '#f85149'};

export default class AutodrivePanel extends PanelBase {
  static id = 'autodrive';
  static displayName = 'autodrive';
  static topics = [
    {name: '/cmd_vel'}, {name: '/odom'}, {name: '/scan'},
    {name: '/autodrive/corridor_marker'}, {name: '/autodrive/goal_marker'},
    {name: '/autodrive_status'}, {name: '/autodrive/strategy'},
  ];
  static defaultPlacement = 'hero';

  renderSummary() {
    this.body.innerHTML = '';
    const status = this._lastByTopic.get('/autodrive_status')?.last_msg?.data;
    const stateCode = Array.isArray(status) ? status[0] : 0;
    const pathId    = Array.isArray(status) ? status[1] : null;

    const badge = document.createElement('div');
    badge.style.cssText = 'display:inline-block; padding:2px 8px; border-radius:3px; font-weight:bold;';
    badge.style.background = STATE_COLORS[stateCode] || '#444';
    badge.textContent = STATES[stateCode] || '?';
    this.body.appendChild(badge);

    const id = document.createElement('span');
    id.style.cssText = 'margin-left:8px; color:#888; font-size:0.85em;';
    id.textContent = pathId != null ? `path_id=${pathId}` : '';
    this.body.appendChild(id);

    const strategy = this._lastByTopic.get('/autodrive/strategy')?.last_msg?.data;
    const stratEl = document.createElement('div');
    stratEl.style.cssText = 'margin-top:4px; font-size:0.85em;';
    if (strategy) {
      // "(fallback)" only makes sense when the autodrive node was *configured*
      // for trajopt and is currently running something else -- otherwise the
      // configured strategy IS the primary, not a fallback.
      const configured = window.__dashCfg?.autodrive_driving_strategy;
      const isFallback = configured === 'trajopt' && strategy !== 'trajopt';
      const stratColor = strategy === 'trajopt' ? '#3fb950'
                       : strategy === 'always_drive_cos_scale' ? '#d29922'
                       : strategy === 'rotate_then_drive' ? '#a371f7'
                       : '#888';
      stratEl.innerHTML = `<span style="color:#888;">strategy:</span> <span style="color:${stratColor}; font-weight:bold;">${strategy}</span>${isFallback ? ' <span style="color:#888;">(fallback)</span>' : ''}`;
    } else {
      stratEl.innerHTML = '<span style="color:#666;">strategy: —</span>';
    }
    this.body.appendChild(stratEl);

    const twist = this._lastByTopic.get('/cmd_vel')?.last_msg;
    const vx = twist?.linear?.x ?? 0;
    const wz = twist?.angular?.z ?? 0;
    const bars = document.createElement('div');
    bars.style.cssText = 'margin-top:6px; font-size:0.85em;';
    bars.innerHTML = `vx: ${this._bar(vx, 0.3)}<br>ωz: ${this._bar(wz, 1.0)}`;
    this.body.appendChild(bars);

    const {ctx, w, h} = createCanvas(this.body, {width: 180, height: 24});
    this._drawScanStrip(ctx, w, h);
  }

  _bar(val, mag) {
    const pct = Math.max(-1, Math.min(1, val / mag));
    const left = pct < 0 ? `${50 - Math.abs(pct)*50}%` : '50%';
    const w = `${Math.abs(pct)*50}%`;
    const color = pct < 0 ? '#d29922' : '#3fb950';
    return `<div style="position:relative; height:8px; background:#1a1a1a; border:1px solid #333;">
      <div style="position:absolute; left:${left}; width:${w}; height:100%; background:${color};"></div>
      <div style="position:absolute; left:50%; top:0; bottom:0; border-left:1px dashed #555;"></div>
    </div><span style="color:#888;">${val.toFixed(3)}</span>`;
  }

  _drawScanStrip(ctx, w, h) {
    ctx.fillStyle = '#1a1a1a'; ctx.fillRect(0, 0, w, h);
    const scan = this._lastByTopic.get('/scan')?.last_msg;
    if (!scan?.ranges) return;
    const ranges = Array.isArray(scan.ranges) ? scan.ranges : (scan.ranges.first || []);
    if (!ranges.length) return;
    const amin = scan.angle_min ?? -Math.PI;
    const ainc = scan.angle_increment ?? (2*Math.PI/ranges.length);
    let minR = Infinity;
    const conicalHalf = 0.52;  // ~30 deg
    for (let i = 0; i < ranges.length; i++) {
      const a = amin + i * ainc;
      if (Math.abs(a) < conicalHalf) minR = Math.min(minR, ranges[i] || Infinity);
    }
    const color = minR < 0.4 ? '#f85149' : minR < 0.8 ? '#d29922' : '#3fb950';
    ctx.fillStyle = color; ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = '#000'; ctx.font = '12px monospace';
    ctx.fillText(`fwd min: ${minR.toFixed(2)} m`, 6, 16);
  }
}
