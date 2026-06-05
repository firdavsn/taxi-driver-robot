// markers.js — minimal MarkerArray renderer (2D projection).
// Supported Marker.type: ARROW(0), CUBE_LIST(6), LINE_LIST(5), LINE_STRIP(4),
//                        SPHERE_LIST(7), POINTS(8). Others count-only.

const ARROW = 0, LINE_STRIP = 4, LINE_LIST = 5, CUBE_LIST = 6, SPHERE_LIST = 7, POINTS = 8;

export function drawMarkerArray(ctx, markerArray, project, opts={}) {
  /**
   * project(x, y) -> [px, py]  (caller's world -> canvas pixel transform)
   * markerArray:  {markers: [{type, points, color, ns, scale}, ...]}  (msg_to_dict output)
   * Returns:      {drawn: N, skipped: {typeCode: count}}
   */
  const out = {drawn: 0, skipped: {}};
  const nsFilter = opts.ns_filter;
  if (!markerArray?.markers || !Array.isArray(markerArray.markers)) return out;
  for (const m of markerArray.markers) {
    if (nsFilter && m.ns !== nsFilter) continue;
    const t = m.type, c = m.color, pts = m.points;
    const color = c ? `rgba(${(c.r*255)|0},${(c.g*255)|0},${(c.b*255)|0},${c.a ?? 1})` : '#888';
    if (t === LINE_STRIP || t === LINE_LIST) {
      if (!Array.isArray(pts) || pts.length < 2) continue;
      ctx.strokeStyle = color; ctx.lineWidth = 1;
      if (t === LINE_STRIP) {
        ctx.beginPath();
        for (let i = 0; i < pts.length; i++) {
          const [x, y] = project(pts[i].x, pts[i].y);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
      } else {
        for (let i = 0; i + 1 < pts.length; i += 2) {
          const [x1, y1] = project(pts[i].x, pts[i].y);
          const [x2, y2] = project(pts[i+1].x, pts[i+1].y);
          ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        }
      }
      out.drawn++;
    } else if (t === POINTS || t === SPHERE_LIST) {
      if (!Array.isArray(pts)) continue;
      ctx.fillStyle = color;
      const r = t === POINTS ? 1.5 : 3;
      for (const p of pts) {
        const [x, y] = project(p.x, p.y);
        ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill();
      }
      out.drawn++;
    } else if (t === CUBE_LIST) {
      if (!Array.isArray(pts)) continue;
      ctx.fillStyle = color;
      const s = (m.scale?.x ?? 0.05) * 50;   // crude pixel scale
      for (const p of pts) {
        const [x, y] = project(p.x, p.y);
        ctx.fillRect(x - s/2, y - s/2, s, s);
      }
      out.drawn++;
    } else if (t === ARROW) {
      if (!Array.isArray(pts) || pts.length < 2) continue;
      const [x1, y1] = project(pts[0].x, pts[0].y);
      const [x2, y2] = project(pts[1].x, pts[1].y);
      ctx.strokeStyle = color; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      out.drawn++;
    } else {
      out.skipped[t] = (out.skipped[t] ?? 0) + 1;
    }
  }
  return out;
}
