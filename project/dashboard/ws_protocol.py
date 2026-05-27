"""ws_protocol.py: FastAPI REST + WS handlers; ClientQueue per WS client."""
import asyncio
import dataclasses
import json
import threading
import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from project.config import AUTODRIVE_CONFIG, DASHBOARD_CONFIG
from project.dashboard.client_queue import ClientQueue


PUSH_HZ = 10.0
PUSH_INTERVAL = 1.0 / PUSH_HZ
INITIAL_SUB_WINDOW_S = 0.2     # how long to wait after hello before sending snapshot

# Same constant as server.py -- but injected by attach() to avoid circular import
ALWAYS_ON_TOPICS: set[str] = set()


class WsClient:
    def __init__(self, client_id: str, ws: WebSocket):
        self.client_id = client_id
        self.ws = ws
        self.q = ClientQueue(maxsize=200)
        # always-on topics fan out without explicit sub
        self.subs: set[str] = set(ALWAYS_ON_TOPICS)
        self._pending: dict[str, dict] = {}
        self._pending_lock = threading.Lock()    # spin-thread writes, asyncio reads

    def on_topic_delta(self, topic, cursor, msg_dict, entry):
        """Called from spin thread; locked because asyncio thread reads/clears."""
        if topic not in self.subs:
            return
        with self._pending_lock:
            self._pending[topic] = {
                'cursor_to': cursor,
                'last_msg': msg_dict,
                'rate_hz': entry.get('rate_hz', 0.0),
                'last_seen': entry.get('last_seen', 0.0),
                'lag_s': entry.get('lag_s'),
            }

    def drain_pending(self) -> dict:
        with self._pending_lock:
            out = self._pending
            self._pending = {}
            return out


def attach(app: FastAPI, node, always_on: set[str]) -> None:
    """Called from server.main(). always_on is server.ALWAYS_ON_TOPICS."""
    global ALWAYS_ON_TOPICS
    ALWAYS_ON_TOPICS = set(always_on)

    @app.get('/api/health')
    def _health():
        names_types = node.get_topic_names_and_types()
        return {'ros_graph_visible': len(names_types) > 0, 'topic_count': len(names_types)}

    @app.get('/api/config')
    def _config():
        """DashboardNodeConfig (+ a few cross-cut fields) as JSON. Browser
        fetches at boot to filter panels and gate strategy-specific UI."""
        out = dataclasses.asdict(DASHBOARD_CONFIG)
        # Cross-cut: the brain panel and planner panel need to know what the
        # autodrive node was configured with so they can gate MPC/fallback UI.
        out['autodrive_driving_strategy']  = AUTODRIVE_CONFIG.driving_strategy
        out['autodrive_fallback_strategy'] = AUTODRIVE_CONFIG.fallback_strategy
        return out

    @app.get('/api/topics')
    def _topics():
        return node.registry.snapshot()

    @app.get('/api/nodes')
    def _nodes():
        return node.health.snapshot(now=time.monotonic())

    @app.get('/api/snapshot')
    def _snapshot(subs: str = '', full: bool = False):
        """Returns latest msg for requested topics. ?full=true bypasses array truncation."""
        topic_list = [t for t in subs.split(',') if t]
        if full:
            # one-shot full re-fetch for /map etc. -- bypass msg_to_dict truncation
            # by reading directly from history (last raw msg, no truncation in store)
            from project.dashboard.msg_to_dict import msg_to_dict
            topics_out = {}
            for t in topic_list:
                pts = node.history.last_n(t, 1)
                if pts:
                    # history stores the already-truncated dict; for the full path,
                    # we re-walk the most recent raw msg if the node kept it.
                    # Simplest: re-record via msg_to_dict with much higher cap.
                    # For v1, server keeps last_raw_msg per topic in registry for full=true.
                    last_raw = node.last_raw_msg.get(t)
                    if last_raw is not None:
                        topics_out[t] = msg_to_dict(last_raw, max_array_len=200_000)
            return {'type': 'snapshot_full', 'topics': topics_out}
        snap = node.registry.snapshot()
        return {
            'type': 'snapshot',
            'topics': {t: snap[t] for t in topic_list if t in snap},
            'nodes':  node.health.snapshot(now=time.monotonic()),
        }

    @app.get('/api/history')
    def _history(topic: str, n: int = 200):
        n = min(n, 1024)
        return {'topic': topic, 'points': node.history.last_n(topic, n)}

    @app.websocket('/ws')
    async def _ws(ws: WebSocket):
        from project.dashboard.server import shutdown_event
        await ws.accept()
        try:
            hello = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
        except Exception:
            await ws.close(); return
        if hello.get('type') != 'hello' or 'client_id' not in hello:
            await ws.close(); return
        cli = WsClient(hello['client_id'], ws)
        # sub the always-on set on the server side too (server-side ref count)
        for t in ALWAYS_ON_TOPICS:
            node.sub_mgr.sub(cli.client_id, t)
        node.ws_clients.append(cli)

        # Rev 1: wait INITIAL_SUB_WINDOW_S for any subs from localStorage replay
        # before sending the snapshot. Avoids "snapshot computed before subs arrive" race.
        deadline = asyncio.get_event_loop().time() + INITIAL_SUB_WINDOW_S
        while asyncio.get_event_loop().time() < deadline:
            try:
                msg = await asyncio.wait_for(ws.receive_json(),
                                             timeout=max(0.01, deadline - asyncio.get_event_loop().time()))
            except asyncio.TimeoutError:
                break
            except WebSocketDisconnect:
                node.ws_clients.remove(cli); return
            _handle_client_msg(node, cli, msg)

        snap = node.registry.snapshot()
        await ws.send_text(json.dumps({
            'type': 'snapshot',
            'topics': {t: snap[t] for t in cli.subs if t in snap},
            'nodes':  node.health.snapshot(now=time.monotonic()),
        }))

        push_task = asyncio.create_task(_push_loop(cli))
        try:
            while not shutdown_event.is_set():
                try:
                    msg = await asyncio.wait_for(ws.receive_json(), timeout=PUSH_INTERVAL)
                except asyncio.TimeoutError:
                    continue
                except WebSocketDisconnect:
                    break
                _handle_client_msg(node, cli, msg)
        finally:
            push_task.cancel()
            try: await push_task
            except asyncio.CancelledError: pass
            for t in list(cli.subs):
                node.sub_mgr.unsub(cli.client_id, t)
            if cli in node.ws_clients: node.ws_clients.remove(cli)


def _handle_client_msg(node, cli: WsClient, msg: dict) -> None:
    t = msg.get('type')
    if t == 'sub':
        topic = msg.get('topic')
        if topic and topic not in cli.subs:
            cli.subs.add(topic)
            node.sub_mgr.sub(cli.client_id, topic)
    elif t == 'unsub':
        topic = msg.get('topic')
        if topic and topic in cli.subs and topic not in ALWAYS_ON_TOPICS:
            cli.subs.discard(topic)
            node.sub_mgr.unsub(cli.client_id, topic)
    elif t == 'rate':
        topic = msg.get('topic'); hz = float(msg.get('max_hz', 0))
        if topic: cli.q.set_rate(topic, hz)


async def _push_loop(cli: WsClient) -> None:
    while True:
        await asyncio.sleep(PUSH_INTERVAL)
        pending = cli.drain_pending()
        if not pending: continue
        now = time.monotonic()
        kept = {}
        for topic, payload in pending.items():
            if cli.q.try_push(topic, payload, now=now):
                kept[topic] = payload
        if not kept: continue
        try:
            await cli.ws.send_text(json.dumps({
                'type': 'delta',
                't': time.time(),
                'topics': kept,
            }))
        except Exception:
            return
