// panels/index.js — register every panel module.
// Boot order: fetches /api/config (DashboardNodeConfig) BEFORE registering any
// panel, so disabled nodes never get instantiated or sub'd. Result stashed on
// window.__dashCfg for runtime reads (e.g. map_rotation_deg in planner.js +
// brain.js). main.js statically imports this module, so its top-level await
// gates the whole boot sequence.
import {registerPanel} from '../registry.js';
import GenericPanel from './generic.js';

// hero defaults
import PlannerPanel    from './planner.js';
import AutodrivePanel  from './autodrive.js';
import LocalizePanel   from './localize.js';
import BrainPanel      from './brain.js';

// library defaults
import OdometryPanel     from './odometry.js';
import GyroPanel         from './gyro.js';
import WheelcontrolPanel from './wheelcontrol.js';
import DetectPanel       from './detect.js';

// Default-permissive: any fetch failure => show every panel (matches prior
// behavior before DashboardNodeConfig existed). Empty object treats every
// `show_node_*` key as missing -> defaults to true via `!== false`.
let cfg = {};
try {
  const r = await fetch('/api/config');
  if (r.ok) cfg = await r.json();
} catch (_) { /* default-permissive */ }
window.__dashCfg = cfg;

const ALL = [
  PlannerPanel, AutodrivePanel, LocalizePanel, BrainPanel,
  OdometryPanel, GyroPanel, WheelcontrolPanel, DetectPanel,
];
for (const P of ALL) {
  if (cfg[`show_node_${P.id}`] === false) continue;
  registerPanel(P);
}

export {GenericPanel};
