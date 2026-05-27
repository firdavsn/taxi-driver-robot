// charts.js — minimal canvas helpers (DPR scaling, sparkline, RAF wrapper).

export function createCanvas(parent, {width=200, height=80}={}) {
  const dpr = window.devicePixelRatio || 1;
  const canvas = document.createElement('canvas');
  canvas.style.width = width + 'px';
  canvas.style.height = height + 'px';
  canvas.width = Math.floor(width * dpr);
  canvas.height = Math.floor(height * dpr);
  parent.appendChild(canvas);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  return {canvas, ctx, w: width, h: height, dpr};
}

export function sparkline(ctx, w, h, points, opts={}) {
  ctx.clearRect(0, 0, w, h);
  if (!points || points.length < 2) return;
  const vs = points.map(p => p.v);
  const min = Math.min(...vs), max = Math.max(...vs);
  const span = (max - min) || 1;
  const ts = points.map(p => p.t);
  const t0 = ts[0], tN = ts[ts.length-1];
  const tspan = (tN - t0) || 1;
  ctx.strokeStyle = opts.color || '#3fb950';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let i = 0; i < points.length; i++) {
    const x = ((points[i].t - t0) / tspan) * w;
    const y = h - ((points[i].v - min) / span) * h;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

export function requestPaint(fn) {
  let raf = requestAnimationFrame(function loop() {
    fn();
    raf = requestAnimationFrame(loop);
  });
  return () => cancelAnimationFrame(raf);
}
