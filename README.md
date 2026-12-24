# Taxi-Driver Robot

An autonomous robot for a competitive taxi game: six robots share one map, race to pick up passengers, and earn fares by dropping them off on time. We wrote the ROS 2 autonomy stack ourselves, with no pre-built planner or navigation package.

![A mid-game moment: our taxi, its route, waiting passengers, drop-offs, and rival robots on the course map](docs/game_state.png)

*A simulated moment. The map, route, trajectory, and pickup order come from the robot's own code; the passengers and rivals are made up.*

## How it works

- **Strategy:** a branch-and-bound search picks the order of pickups and drop-offs that earns the most, given fares, deadlines, two seats, and nearby rivals. It replans as the game changes.
- **Global planning:** a probabilistic roadmap (PRM), cached ahead of time, finds a route around walls and other robots.
- **Trajectory optimization:** model predictive control (MPC), re-solved at 10 Hz, turns the route into smooth, drivable motion.
- **Localization:** wheel odometry and a gyro, corrected by matching lidar scans to the known map.
- **Robot detection:** finds rival robots in the lidar scan so the planner can avoid them.
- **Wheel control:** a 200 Hz motor loop.
- **Dashboard:** live telemetry in the browser.

## Code

| Part | Where |
|---|---|
| Strategy | [`brain.py`](project/nodes/brain.py), [`brain_logic.py`](project/lowlevel/brain_logic.py) |
| Planning and MPC | [`plan.py`](project/nodes/plan.py), [`planner.py`](project/lowlevel/planner.py), [`mpc.py`](project/lowlevel/mpc.py), [`trajopt_solver.py`](project/lowlevel/trajopt_solver.py) |
| Driving | [`autodrive.py`](project/nodes/autodrive.py), [`wheelcontrol.py`](project/nodes/wheelcontrol.py) |
| Sensing | [`localize.py`](project/nodes/localize.py), [`odometry.py`](project/nodes/odometry.py), [`detect.py`](project/nodes/detect.py) |
| Dashboard | [`dashboard/`](project/dashboard) |

## Running it

```bash
ros2 launch project drivesystem.launch.py   # on the robot
ros2 launch project offload.launch.py       # on a laptop: planning, strategy, dashboard
```

This needs the course's own ROS packages (`shared169`, `bot_description`, `game_msgs`), which aren't included here.

## Team

Firdavs Nasriddinov, Zachary Pestrikov, and Daniel Khalil. Built for ME 169 (Mobile Robots) at Caltech, Spring 2026.

`master` has one commit per milestone; the `final` branch has the full history.
