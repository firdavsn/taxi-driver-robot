#!/usr/bin/env python3
"""server.py

DashboardNode: rclpy node + FastAPI + WS. Owns TopicRegistry, HistoryStore,
SubscriberManager, HealthMonitor. MTE + ReentrantCallbackGroup so the bridge
queue drain timer can coexist w/ topic callbacks.

Node:        /dashboard
HTTP:        :9876 (configurable via DASHBOARD_PORT env)
"""
import asyncio
import os
import signal
import socket
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
import uvicorn

from project.dashboard.msg_to_dict import msg_to_dict
from project.dashboard.topic_registry import TopicRegistry
from project.dashboard.history_store import HistoryStore
from project.dashboard.health_monitor import HealthMonitor
from project.dashboard.subscriber_manager import SubscriberManager


PORT = int(os.environ.get('DASHBOARD_PORT', '9876'))
STATIC_DIR = Path(__file__).parent / 'static'

ALWAYS_ON_TOPICS = [
    '/wheel_state', '/wheel_command', '/wheel_desired',
    '/odom', '/cmd_vel', '/pose_estimate', '/stationary',
    '/autodrive_status', '/path', '/trajopt/qp_infeasible',
    '/brain/status',
]

shutdown_event: asyncio.Event = None  # set in lifespan


def _lan_ip() -> str:
    """Primary LAN IP via dummy UDP connect (no packets sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('10.255.255.255', 1))    # non-routable; just picks the egress iface
        return s.getsockname()[0]
    except OSError:
        return '127.0.0.1'
    finally:
        s.close()


class DashboardNode(Node):
    def __init__(self) -> None:
        super().__init__('dashboard')
        self.cb_group = ReentrantCallbackGroup()
        self.registry = TopicRegistry()
        self.history = HistoryStore()
        self.health = HealthMonitor()
        self.sub_mgr = SubscriberManager(self, on_msg=self._on_topic_msg)
        self.ws_clients: list = []     # populated by ws_protocol on connect
        self.last_raw_msg: dict[str, Any] = {}    # topic -> raw rclpy msg (for /api/snapshot?full=true)

        # 50 Hz: drain bridge queue (sub/unsub requests from WS handlers)
        self.create_timer(0.02, self.sub_mgr.process_pending, callback_group=self.cb_group)
        # 1 Hz: discover topics + nodes, run grace cleanup
        self.create_timer(1.0, self._discovery_tick, callback_group=self.cb_group)

        # auto-sub always-on topics (no client_id needed; uses synthetic 'always-on')
        for t in ALWAYS_ON_TOPICS:
            self.sub_mgr.sub('__alwayson__', t)

        self.get_logger().info(
            f'Dashboard at http://127.0.0.1:{PORT}  +  http://{_lan_ip()}:{PORT}')

    def _on_topic_msg(self, topic: str, msg) -> None:
        msg_type = self.sub_mgr.msg_type_for(topic) or 'unknown'    # cached, O(1)
        self.last_raw_msg[topic] = msg     # for /api/snapshot?full=true (rev 1)
        d = msg_to_dict(msg)
        now_mono = time.monotonic(); now_wall = time.time()
        cursor = self.registry.record(topic, msg_type, d,
                                       recv_mono=now_mono, recv_wall=now_wall)
        entry = self.registry.entry(topic) or {}
        self.history.append(topic, cursor, d,
                            rate_hz_hint=max(entry.get('rate_hz', 0.0), 1.0))
        for cli in list(self.ws_clients):
            try: cli.on_topic_delta(topic, cursor, d, entry)
            except Exception: pass

    def _discovery_tick(self) -> None:
        names = [n for n, _ns in self.get_node_names_and_namespaces()]
        self.health.update(names, now=time.monotonic())
        # SubscriberManager uses a per-instance _t0 baseline; pass elapsed()
        # so the clock matches the relative deadlines stored in _teardown_at.
        self.sub_mgr.cleanup_grace(now=self.sub_mgr.elapsed())
        self.sub_mgr.retry_pending_attach()


# ---- FastAPI app -----------------------------------------------------------
node: DashboardNode = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global shutdown_event
    shutdown_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    def _on_signal():
        shutdown_event.set()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try: loop.add_signal_handler(sig, _on_signal)
        except (NotImplementedError, OSError): pass
    yield
    shutdown_event.set()


app = FastAPI(lifespan=lifespan)


def main(args=None):
    global node
    rclpy.init(args=args)
    node = DashboardNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    # mount static after node so endpoints registered in other modules attach
    from project.dashboard import ws_protocol  # noqa: registers endpoints
    ws_protocol.attach(app, node, ALWAYS_ON_TOPICS)
    app.mount('/static', StaticFiles(directory=str(STATIC_DIR)), name='static')

    @app.get('/')
    async def index():
        from fastapi.responses import HTMLResponse
        return HTMLResponse((STATIC_DIR / 'index.html').read_text())

    try:
        uvicorn.run(app, host='0.0.0.0', port=PORT, log_level='warning')
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
