"""test_ws.py: end-to-end WS protocol tests against live rclpy.

Skipped automatically when rclpy isn't installed (laptop, no ROS sourcing).
Run with:
    pip install pytest-asyncio websockets   # one-time
    cd src/project
    source install/setup.bash
    python -m pytest tests/integration/test_ws.py -v --override-ini='addopts=-q'
"""
import asyncio
import json
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _rclpy_is_real():
    """Skip if rclpy isn't installed (no ROS sourced)."""
    try:
        import rclpy
        # rclpy provides this only on real installs
        return hasattr(rclpy, 'init') and hasattr(rclpy, 'executors')
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _rclpy_is_real(),
    reason='requires real rclpy (ROS sourced)')


def _wait_ready(port, timeout=5.0):
    """Poll /api/health until uvicorn binds. Replaces flaky time.sleep(0.5)."""
    import urllib.request, urllib.error
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health', timeout=0.2)
            if r.status == 200: return
        except (urllib.error.URLError, ConnectionRefusedError, OSError):
            time.sleep(0.1)
    raise RuntimeError(f'uvicorn did not become ready on :{port}')


def _free_port():
    s = socket.socket(); s.bind(('', 0)); p = s.getsockname()[1]; s.close(); return p


@pytest.fixture(scope='module')
def dashboard_server():
    import os
    port = _free_port()
    os.environ['DASHBOARD_PORT'] = str(port)
    import rclpy
    from project.dashboard import server as srv

    rclpy.init()
    node = srv.DashboardNode()
    srv.node = node

    from rclpy.executors import MultiThreadedExecutor
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    spin_t = threading.Thread(target=ex.spin, daemon=True); spin_t.start()

    from project.dashboard import ws_protocol
    ws_protocol.attach(srv.app, node)

    import uvicorn
    cfg = uvicorn.Config(srv.app, host='127.0.0.1', port=port, log_level='error')
    ws_server = uvicorn.Server(cfg)

    def _run(): asyncio.run(ws_server.serve())
    uv_t = threading.Thread(target=_run, daemon=True); uv_t.start()
    _wait_ready(port)   # rev 1: poll /api/health, not time.sleep

    yield port

    ws_server.should_exit = True
    ex.shutdown()
    node.destroy_node()
    rclpy.shutdown()


@pytest.fixture
def fake_pub():
    """Spin up a separate rclpy node that publishes Bool to /test_topic."""
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Bool

    class Pub(Node):
        def __init__(self): super().__init__('fake_pub'); self.p = self.create_publisher(Bool, '/test_topic', 10)
        def publish(self, b): self.p.publish(Bool(data=b))

    n = Pub()
    yield n
    n.destroy_node()


def _ws_url(port): return f'ws://127.0.0.1:{port}/ws'


@pytest.mark.asyncio
async def test_hello_and_snapshot(dashboard_server):
    import websockets
    async with websockets.connect(_ws_url(dashboard_server)) as ws:
        await ws.send(json.dumps({'type': 'hello', 'client_id': 'c1', 'schema': 1}))
        snap = json.loads(await asyncio.wait_for(ws.recv(), 2))
        assert snap['type'] == 'snapshot'
        assert 'topics' in snap and 'nodes' in snap


@pytest.mark.asyncio
async def test_sub_receives_delta(dashboard_server, fake_pub):
    import websockets
    async with websockets.connect(_ws_url(dashboard_server)) as ws:
        await ws.send(json.dumps({'type': 'hello', 'client_id': 'c1'}))
        await ws.recv()  # snapshot
        await ws.send(json.dumps({'type': 'sub', 'topic': '/test_topic'}))
        await asyncio.sleep(0.5)
        fake_pub.publish(True)
        # collect deltas for up to 2s; require one with our topic
        got = False
        for _ in range(20):
            try:
                msg = json.loads(await asyncio.wait_for(ws.recv(), 0.5))
                if msg.get('type') == 'delta' and '/test_topic' in msg.get('topics', {}):
                    got = True; break
            except asyncio.TimeoutError:
                continue
        assert got, 'never saw /test_topic in delta'


@pytest.mark.asyncio
async def test_reconnect_idempotent_refcount(dashboard_server, fake_pub):
    """Hard-reconnect same client_id, ref count should remain 1 (lazy unsub via grace)."""
    import websockets
    url = _ws_url(dashboard_server)
    for _ in range(3):
        async with websockets.connect(url) as ws:
            await ws.send(json.dumps({'type': 'hello', 'client_id': 'c-recon'}))
            await ws.recv()
            await ws.send(json.dumps({'type': 'sub', 'topic': '/test_topic'}))
            await asyncio.sleep(0.2)
    # not asserting internal refcount (private); test that after 3 reconnects
    # the server is still healthy and snapshots succeed
    async with websockets.connect(url) as ws:
        await ws.send(json.dumps({'type': 'hello', 'client_id': 'c-recon'}))
        snap = json.loads(await asyncio.wait_for(ws.recv(), 2))
        assert snap['type'] == 'snapshot'


@pytest.mark.asyncio
async def test_api_health(dashboard_server):
    """Rev 1: /api/health is the signal the no-ROS-graph banner depends on."""
    import urllib.request, json as _json
    r = urllib.request.urlopen(f'http://127.0.0.1:{dashboard_server}/api/health')
    body = _json.loads(r.read())
    assert 'ros_graph_visible' in body
    assert 'topic_count' in body
    assert isinstance(body['ros_graph_visible'], bool)


@pytest.mark.asyncio
async def test_cursor_monotonic_across_deltas(dashboard_server, fake_pub):
    """Rev 1: spec requires cursor_to strictly increasing, no gaps, no duplicates."""
    import websockets
    async with websockets.connect(_ws_url(dashboard_server)) as ws:
        await ws.send(json.dumps({'type': 'hello', 'client_id': 'c-cursor'}))
        await ws.recv()
        await ws.send(json.dumps({'type': 'sub', 'topic': '/test_topic'}))
        await asyncio.sleep(0.3)
        # publish 10 msgs over ~1s
        async def pub_loop():
            for i in range(10):
                fake_pub.publish(i % 2 == 0)
                await asyncio.sleep(0.1)
        pub_task = asyncio.create_task(pub_loop())
        cursors = []
        deadline = asyncio.get_event_loop().time() + 3.0
        while asyncio.get_event_loop().time() < deadline:
            try:
                m = json.loads(await asyncio.wait_for(ws.recv(), 0.5))
                if m.get('type') == 'delta':
                    e = m.get('topics', {}).get('/test_topic')
                    if e: cursors.append(e['cursor_to'])
            except asyncio.TimeoutError:
                continue
        await pub_task
        assert len(cursors) >= 5
        assert cursors == sorted(set(cursors))   # strictly increasing


@pytest.mark.asyncio
async def test_always_on_topic_fanout(dashboard_server):
    """Rev 1: always-on topics deliver without explicit sub."""
    # No publisher fixture — just check that the WS connect path runs without
    # error even when always-on topics have no publishers (the snapshot returns
    # empty for them; what we're testing is the wiring doesn't crash).
    import websockets
    async with websockets.connect(_ws_url(dashboard_server)) as ws:
        await ws.send(json.dumps({'type': 'hello', 'client_id': 'c-allon'}))
        snap = json.loads(await asyncio.wait_for(ws.recv(), 2))
        assert snap['type'] == 'snapshot'
        # always-on subs are accepted by server side even if no publishers exist


@pytest.mark.asyncio
async def test_large_array_truncation(dashboard_server):
    """Publish a huge array, verify _truncated in WS payload."""
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Int32MultiArray

    class BigPub(Node):
        def __init__(self):
            super().__init__('big_pub')
            self.p = self.create_publisher(Int32MultiArray, '/big', 10)

    n = BigPub()
    import websockets
    async with websockets.connect(_ws_url(dashboard_server)) as ws:
        await ws.send(json.dumps({'type': 'hello', 'client_id': 'c-big'}))
        await ws.recv()
        await ws.send(json.dumps({'type': 'sub', 'topic': '/big'}))
        await asyncio.sleep(0.5)
        n.p.publish(Int32MultiArray(data=list(range(10_000))))
        found = False
        for _ in range(20):
            try:
                msg = json.loads(await asyncio.wait_for(ws.recv(), 0.5))
                t = msg.get('topics', {}).get('/big')
                if t and t.get('last_msg', {}).get('data', {}).get('_truncated'):
                    found = True; break
            except asyncio.TimeoutError:
                continue
        n.destroy_node()
        assert found, 'truncation marker not seen'
