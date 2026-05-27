// registry.js — panel registry + localStorage layout persistence.

const SCHEMA = 1;
const KEY = 'me169.dashboard.layout';

const _panels = new Map();   // id -> PanelClass

export function registerPanel(PanelClass) {
  _panels.set(PanelClass.id, PanelClass);
}
export function allPanels() { return [..._panels.values()]; }

export function loadLayout() {
  let raw;
  try { raw = localStorage.getItem(KEY); } catch (_) { raw = null; }
  if (!raw) return defaultLayout();
  let parsed;
  try { parsed = JSON.parse(raw); } catch (_) { return defaultLayout(); }
  if (parsed.schema !== SCHEMA) {
    console.warn('dashboard: layout schema mismatch, resetting');
    return defaultLayout();
  }
  // drop unknown panel ids
  const known = {};
  for (const [id, cfg] of Object.entries(parsed.panels || {})) {
    if (_panels.has(id)) known[id] = cfg;
  }
  // re-seed any registered panel not in storage
  for (const P of _panels.values()) {
    if (!(P.id in known)) {
      known[P.id] = {placement: P.defaultPlacement, expanded: P.defaultPlacement === 'hero'};
    }
  }
  return {schema: SCHEMA, panels: known, subs: parsed.subs || []};
}

export function saveLayout(layout) {
  try { localStorage.setItem(KEY, JSON.stringify({...layout, schema: SCHEMA})); }
  catch (e) { console.warn('dashboard: layout save failed', e); }
}

export function resetLayout() {
  try { localStorage.removeItem(KEY); } catch (_) {}
}

function defaultLayout() {
  const panels = {};
  let heroOrder = 0;
  for (const P of _panels.values()) {
    panels[P.id] = {
      placement: P.defaultPlacement,
      order: P.defaultPlacement === 'hero' ? heroOrder++ : 999,
      expanded: P.defaultPlacement === 'hero',
    };
  }
  return {schema: SCHEMA, panels, subs: []};
}
