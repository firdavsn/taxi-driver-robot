// generic.js — fallback panel (no custom widget).
import {PanelBase} from '../panel-base.js';

export default class GenericPanel extends PanelBase {
  static id = '__generic__';
  static displayName = '(generic)';
  static topics = [];
  static defaultPlacement = 'library';

  constructor(layoutCfg, hooks, topicName) {
    super(layoutCfg, hooks);
    this._topic = topicName;
    this.constructor.topics = [{name: topicName}];
    this.root.querySelector('.name').textContent = topicName;
  }

  renderSummary() {
    const e = this._lastByTopic.get(this._topic);
    if (!e?.last_msg) { this.body.innerHTML = '<div class="placeholder">waiting…</div>'; return; }
    const lines = Object.entries(e.last_msg).slice(0, 3)
      .map(([k, v]) => `<div><b>${k}</b>: ${typeof v === 'object' ? '…' : JSON.stringify(v)}</div>`).join('');
    this.body.innerHTML = lines || '<div class="placeholder">(empty)</div>';
  }
}
