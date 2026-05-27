# Dashboard Smoke Procedure

## Setup
On Pi:
```
cd ~/Documents/me169
colcon build --packages-select project
source install/setup.bash
ros2 launch project drivesystem.launch.py
```

On laptop (must have ROS_DOMAIN_ID matching Pi, ROS_LOCALHOST_ONLY=0):
```
cd ~/Documents/me169
colcon build --packages-select project
source install/setup.bash
ros2 launch project offload.launch.py
open http://localhost:9876
```

## Smoke checks
1. Hero panels (plan, autodrive, localize) populate within ~500 ms.
2. `ros2 node kill /planner` → plan panel header dot turns red within 2 s; nodes summary updates.
3. Click 📌 on `wheelcontrol` row → moves to hero. Reload page → still in hero.
4. Click ▲ on a hero panel → reorders. Reload → order persists.
5. Click "Reset layout" → confirm dialog → defaults reappear.
6. Open `/scan` from All Topics → see lidar data. Close → after 30 s, `ros2 topic info /scan --verbose` shows the dashboard sub gone.
7. Open `/obstacle_map` raw inspector → see `_truncated: true`, click "show all" → full data fetched once.
8. Background the laptop tab for 30 s → `ssh robot@<pi>.local 'top -bn1 -p $(pgrep -f dashboard) | tail -1'` shows reduced CPU; foreground → resumes.
9. Set `ROS_DOMAIN_ID=99` on laptop → dashboard shows "no ROS graph visible" banner.

## Performance budget
- Pi idle, all panels: <2% CPU, <50 MB RSS.
- Frontend: Chrome DevTools Perf, 10 s sample, FPS ≥ 50.
