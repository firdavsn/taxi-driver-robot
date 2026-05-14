#!/usr/bin/env python3
"""
server.py

ROS2 node + FastAPI server for live wheel viz. Subs wheel topics + pushes
to browser via WebSocket.

Node:      /dashboard
Subscribe: /wheel_command, /wheel_desired, /wheel_state  sensor_msgs/JointState
HTTP:      GET / -> index.html;  WS /ws -> JSON stream
"""
import asyncio
import json
import threading
import time
from collections import deque
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import uvicorn


BUFFER_MAX = 10000
WS_PUSH_INTERVAL = 0.1  # seconds between WebSocket pushes
PORT = 8080

TEMPLATE_DIR = Path(__file__).parent / 'templates'


class DashboardNode(Node):
    """Buffers wheel msgs in deques; serves new-data deltas via cursor."""

    def __init__(self) -> None:
        super().__init__('dashboard')
        self.data_lock = threading.Lock()
        self.data = {
            'wheel_command': deque(maxlen=BUFFER_MAX),
            'wheel_desired': deque(maxlen=BUFFER_MAX),
            'wheel_state':   deque(maxlen=BUFFER_MAX),
        }
        self._counts = {t: 0 for t in self.data}

        for topic in self.data:
            self.create_subscription(
                JointState, topic,
                lambda msg, t=topic: self._cb(t, msg), 10)

        self.get_logger().info(f'Dashboard node ready, serving on port {PORT}')

    def _cb(self, topic: str, msg: JointState) -> None:
        """Append msg as point to topic deque + bump count."""
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        point = {
            'time': t,
            'pos':    list(msg.position) if msg.position else [],
            'vel':    list(msg.velocity) if msg.velocity else [],
            'effort': list(msg.effort)   if msg.effort   else [],
        }
        with self.data_lock:
            self.data[topic].append(point)
            self._counts[topic] += 1

    def get_new_data(self, cursors: dict) -> dict | None:
        """Pts newer than cursors; updates cursors in-place. None if no new."""
        with self.data_lock:
            result = {}
            has_new = False
            for topic, buf in self.data.items():
                total = self._counts[topic]
                prev = cursors.get(topic, 0)
                if total > prev:
                    n_new = min(total - prev, len(buf))
                    new_points = list(buf)[-n_new:] if n_new < len(buf) else list(buf)
                    result[topic] = new_points
                    cursors[topic] = total
                    has_new = True
                else:
                    result[topic] = []
            return result if has_new else None


# Global node reference (set in main)
node: DashboardNode = None

app = FastAPI()


@app.get('/')
async def index() -> HTMLResponse:
    """Serve dashboard HTML."""
    html_path = TEMPLATE_DIR / 'index.html'
    return HTMLResponse(html_path.read_text())


@app.websocket('/ws')
async def websocket_endpoint(ws: WebSocket) -> None:
    """WS push loop: send delta JSON every WS_PUSH_INTERVAL."""
    await ws.accept()
    cursors = {}
    try:
        while True:
            data = node.get_new_data(cursors)
            if data is not None:
                await ws.send_text(json.dumps(data))
            await asyncio.sleep(WS_PUSH_INTERVAL)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


def main(args=None):
    global node
    rclpy.init(args=args)
    node = DashboardNode()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    try:
        uvicorn.run(app, host='0.0.0.0', port=PORT, log_level='warning')
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
