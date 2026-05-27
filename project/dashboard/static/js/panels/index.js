// panels/index.js — register every panel module.
import {registerPanel} from '../registry.js';
import GenericPanel from './generic.js';

// hero defaults
import PlannerPanel    from './planner.js';
import AutodrivePanel  from './autodrive.js';
import LocalizePanel   from './localize.js';

// library defaults
import OdometryPanel     from './odometry.js';
import GyroPanel         from './gyro.js';
import WheelcontrolPanel from './wheelcontrol.js';
import DetectPanel       from './detect.js';

[PlannerPanel, AutodrivePanel, LocalizePanel,
 OdometryPanel, GyroPanel, WheelcontrolPanel, DetectPanel].forEach(registerPanel);

export {GenericPanel};
