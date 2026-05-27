// detect.js — library default. minimal summary; raw inspector covers depth.
import {PanelBase} from '../panel-base.js';

export default class DetectPanel extends PanelBase {
  static id = 'detect';
  static displayName = 'detect';
  static topics = [{name: '/robot_detections'}, {name: '/robot_detections_markers'}];
  static defaultPlacement = 'library';

  renderSummary() {
    this.body.innerHTML = '';
    const m = this._lastByTopic.get('/robot_detections')?.last_msg;
    const n = Array.isArray(m?.poses) ? m.poses.length : 0;
    const div = document.createElement('div');
    div.style.fontSize = '0.85em';
    div.textContent = `n_detections: ${n}`;
    this.body.appendChild(div);
  }
}
