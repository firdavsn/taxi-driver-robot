// ws.js — WebSocket client w/ hello, snapshot, delta, exp-backoff reconnect.

export function connect({onSnapshot, onDelta, onStatus}) {
  const client_id = getOrCreateClientId();
  let ws = null;
  let backoff = 250;
  let activeSubs = new Set();
  const rateRequests = new Map();   // topic -> max_hz

  function getOrCreateClientId() {
    let id = localStorage.getItem('me169.dashboard.client_id');
    if (!id) {
      id = crypto.randomUUID();
      localStorage.setItem('me169.dashboard.client_id', id);
    }
    return id;
  }

  function open() {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onopen = async () => {
      onStatus('connecting');
      ws.send(JSON.stringify({type: 'hello', client_id, schema: 1}));
      // resend active subs from localStorage BEFORE the server's deferred snapshot.
      for (const t of activeSubs) ws.send(JSON.stringify({type: 'sub', topic: t}));
      for (const [t, hz] of rateRequests) ws.send(JSON.stringify({type: 'rate', topic: t, max_hz: hz}));
      backoff = 250;
      // Belt-and-suspenders: also fetch /api/snapshot?subs=... so panels render
      // even if the server's 200ms sub-drain window expired before we sent subs.
      if (activeSubs.size > 0) {
        try {
          const q = encodeURIComponent([...activeSubs].join(','));
          const r = await fetch(`/api/snapshot?subs=${q}`);
          if (r.ok) onSnapshot(await r.json());
        } catch (_) {}
      }
    };
    ws.onmessage = ev => {
      const m = JSON.parse(ev.data);
      if (m.type === 'snapshot') { onStatus('connected'); onSnapshot(m); }
      else if (m.type === 'delta') onDelta(m);
    };
    ws.onclose = () => {
      onStatus('disconnected');
      backoff = Math.min(backoff * 2, 4000);
      setTimeout(open, backoff);
    };
    ws.onerror = () => ws.close();
  }
  open();

  return {
    sub(topic)   { activeSubs.add(topic);    if (ws?.readyState===1) ws.send(JSON.stringify({type:'sub',   topic})); },
    unsub(topic) { activeSubs.delete(topic); if (ws?.readyState===1) ws.send(JSON.stringify({type:'unsub', topic})); },
    rate(topic, max_hz) {
      rateRequests.set(topic, max_hz);
      if (ws?.readyState===1) ws.send(JSON.stringify({type:'rate', topic, max_hz}));
    },
    client_id,
  };
}
