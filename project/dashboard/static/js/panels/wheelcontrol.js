// wheelcontrol.js — library default. cmd vs actual.
import {PanelBase} from '../panel-base.js';
import {createCanvas} from '../charts.js';

export default class WheelcontrolPanel extends PanelBase {
  static id = 'wheelcontrol';
  static displayName = 'wheelcontrol';
  static topics = [{name: '/wheel_command'}, {name: '/wheel_desired'}, {name: '/wheel_state'}];
  static defaultPlacement = 'library';

  constructor(...a) { super(...a); this._h = {cmd: [], des: [], act: []}; }

  _onTopicUpdate(detail) {
    super._onTopicUpdate(detail);
    const {topic, entry} = detail;
    const m = entry.last_msg;
    if (!m?.name) return;
    const li = m.name.indexOf('lwheel');
    const ri = m.name.indexOf('rwheel');
    if (li < 0 || ri < 0) return;
    const t = entry.last_seen;
    const v = [m.velocity?.[li], m.velocity?.[ri]];
    const tag = topic === '/wheel_command' ? 'cmd'
              : topic === '/wheel_desired' ? 'des'
              : topic === '/wheel_state'   ? 'act' : null;
    if (!tag) return;
    this._h[tag].push({t, v});
    if (this._h[tag].length > 200) this._h[tag].shift();
  }

  renderSummary() {
    this.body.innerHTML = '';
    for (const wheel of ['L', 'R']) {
      const idx = wheel === 'L' ? 0 : 1;
      const {ctx, w, h} = createCanvas(this.body, {width: 240, height: 60});
      ctx.fillStyle = '#1a1a1a'; ctx.fillRect(0,0,w,h);
      const draw = (arr, color) => {
        if (arr.length < 2) return;
        ctx.strokeStyle = color; ctx.lineWidth = 1;
        ctx.beginPath();
        const t0 = arr[0].t, tN = arr[arr.length-1].t;
        const span = (tN - t0) || 1;
        let mn = Infinity, mx = -Infinity;
        for (const p of arr) { mn = Math.min(mn, p.v[idx]); mx = Math.max(mx, p.v[idx]); }
        const vspan = (mx-mn) || 1;
        for (let i = 0; i < arr.length; i++) {
          const x = ((arr[i].t-t0)/span)*w;
          const y = h - ((arr[i].v[idx]-mn)/vspan)*h;
          if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
        }
        ctx.stroke();
      };
      draw(this._h.cmd, '#888');
      draw(this._h.des, '#1f6feb');
      draw(this._h.act, '#3fb950');
      const lbl = document.createElement('div');
      lbl.style.cssText = 'font-size:0.75em; color:#888;';
      lbl.textContent = `${wheel}: cmd grey · des blue · act green`;
      this.body.appendChild(lbl);
    }
  }
}
