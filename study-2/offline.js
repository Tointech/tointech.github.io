/* Static package (GitHub Pages): answers the requests of annot.js from data.js and keeps the answers in this browser. Same replies as the server.
   The participant downloads a CSV file and sends it; app/package.py reads it. The same file can be opened here to go on in another browser. */
'use strict';
(() => {
const D = window.STUDY, key = h => `dc-${D.study}-${h}`, WHO = `dc-${D.study}-who`, ID = D.intro.id, ROUNDS = 200000;
let who = store.get(WHO), rec = null;
/* read again before every step: the study can be open in two tabs */
const load = () => { rec = null; if (!who || !D.plans[who]) return; try { rec = JSON.parse(store.get(key(who)) || 'null'); } catch (e) { rec = null; } if (rec) rec.back = rec.back || {}; };
const save = () => { if (!store.set(key(who), JSON.stringify(rec))) throw new ApiError('storage_blocked', 507); };
const hex = b => [...new Uint8Array(b)].map(x => x.toString(16).padStart(2, '0')).join(''), bytes = s => new TextEncoder().encode(s);
const slow = async s => hex(await crypto.subtle.deriveBits({ name: 'PBKDF2', hash: 'SHA-256', salt: bytes(D.study), iterations: ROUNDS }, await crypto.subtle.importKey('raw', bytes(s), 'PBKDF2', false, ['deriveBits']), 256));

if ('serviceWorker' in navigator && !D.demo && !D.trial) navigator.serviceWorker.register('sw.js').catch(() => {});

window.OFFLINE = async (method, path, body) => {
  if (path === '/api/login') {
    const c = body.code.trim().toUpperCase().replace(/ /g, ''), h = await slow(c);
    if (!D.plans[h]) throw new ApiError('wrong_code', 401);
    who = h; load();
    if (!rec) {
      const old = key(hex(await crypto.subtle.digest('SHA-256', bytes(c)))), was = store.get(old);      // work begun in a package made before 2026-12-30
      try { rec = JSON.parse(was || 'null'); } catch (e) { rec = null; }
      rec = { started: false, answers: [], opens: {}, ...(rec || {}), back: {} }; delete rec.code;
      save(); if (was) store.del(old);
    }
    store.set(WHO, h);
    if (navigator.storage && navigator.storage.persist) navigator.storage.persist().catch(() => {});      // asks the browser not to clean this up
    return { ok: true };
  }
  load();
  if (!rec) throw new ApiError('login_needed', 401);
  if ((rec.levels || 3) !== D.intro.conf_levels) {                      // answers on another scale of confidence cannot be mixed: they are put aside, not deleted
    if (rec.answers.length) store.set(key(who) + '-before', JSON.stringify(rec));
    rec = { started: false, answers: [], opens: {}, back: {}, levels: D.intro.conf_levels }; save();
  }
  const P = D.plans[who], T = P.tasks, base = `/api/me/studies/${ID}`, A = new Map(rec.answers.map(a => [a.pos, a])), i = T.findIndex(t => !A.has(t.pos)), t = T[i];
  const n = T.filter(x => A.has(x.pos)).length, before = i < 0 ? T[T.length - 1] : T[i - 1];
  const canUndo = !!before && A.has(before.pos) && !(t && rec.back[t.pos]);
  if (path === '/api/me') return { code: P.code, name: '', studies: [{ id: ID, name: D.intro.name, kind: D.intro.kind, status: 'open', due: D.intro.due, images: D.intro.images, minutes: D.intro.minutes, total: rec.started ? T.length : null, done: n, finished: rec.started && i < 0 }] };
  if (path === '/api/me/logout') { store.del(WHO); who = rec = null; return { ok: true }; }
  if (path === base) return { ...D.intro, images: D.intro.kind === 'label' ? T.length : D.intro.images, order: P.order, started: rec.started };
  if (path === base + '/start') { rec.started = true; if (!rec.agreed) { rec.agreed = new Date().toISOString(); rec.version = D.intro.words[body.lang || D.intro.lang].version; } save(); return { ok: true }; }
  if (path === base + '/undo') {
    if (!canUndo) throw new ApiError('nothing_to_undo', 409);
    const a = A.get(before.pos), b = a.body, S = b.steps;
    rec.back[before.pos] = { undone: [...(b.undone || []), S], prior: S.length ? { ms: S.map(s => s.ms), first: S.map(s => s.ms_first), tms: S.reduce((x, s) => x + (s.test_ms || 0), 0), hid: b.hidden_ms, redo: b.restarts, br: b.breaks, paused: b.paused_ms, zoom: b.zoomed } : null };
    rec.answers = rec.answers.filter(x => x !== a); save();
    return { ok: true };
  }
  if (path === base + '/next') {
    if (!t) return { done: true, can_undo: canUndo };
    rec.opens[t.pos] = (rec.opens[t.pos] || 0) + 1; save();
    ahead(T.slice(i + 1, i + 21));
    return { id: t.pos, pos: i + 1, total: T.length, form: t.form, pub: t.pub, order: t.order, info: t.info, preload: T[i + 1] && T[i + 1].pub, can_undo: canUndo, prior: rec.back[t.pos] && rec.back[t.pos].prior };
  }
  if (path.startsWith(base + '/tasks/')) {
    if (!t || +path.split('/').pop() !== t.pos) throw new ApiError('not_current_task', 409);
    const b = rec.back[t.pos];
    rec.answers.push({ pos: t.pos, pub: t.pub, at: new Date().toISOString(), opens: rec.opens[t.pos] || 1, body: b ? { ...body, undone: b.undone } : body });
    delete rec.back[t.pos]; save();
    return {};
  }
  throw new ApiError('not_found', 404);
};

/* fetch the next images one after the other; the service worker keeps them */
let queue = Promise.resolve(); const asked = new Set();
const ahead = L => { if (navigator.serviceWorker && navigator.serviceWorker.controller) L.forEach(t => D.intro.views.forEach(v => { const u = `img/${t.pub}-${v.key}.jpg`; if (!asked.has(u)) { asked.add(u); queue = queue.then(() => fetch(u)).then(r => { if (!r.ok) asked.delete(u); }, () => { asked.delete(u); }); } })); };

// ---------------------------------------------------------------- the CSV file
const COLS = ['study', 'person', 'key', 'agreed_at', 'agreed_version', 'pos', 'phase', 'asked', 'image', 'taken_back', 'step', 'form', 'picks', 'confidence', 'want_test', 'tests', 'test_note', 'test_ms', 'ms', 'ms_first', 'hidden_ms', 'restarts', 'breaks', 'paused_ms', 'zoomed', 'image_failed', 'problem', 'problem_note', 'opens', 'answered_at', 'confidence_levels', 'language', 'button_order'];
const cell = x => { x = x === true ? '1' : x === false ? '0' : String(x ?? ''); if (/^[=+\-@]/.test(x)) x = "'" + x; return /[",;\t\r\n]/.test(x) ? `"${x.replace(/"/g, '""')}"` : x; };
const agreedTo = () => rec.version || D.intro.words[D.intro.lang].version;             // before the language could be switched there was one text
function toCSV() {
  const T = new Map(D.plans[who].tasks.map(t => [t.pos, t])), head = ['s' + D.study, D.plans[who].code, 'k' + who.slice(0, 16), rec.agreed || '', rec.agreed ? agreedTo() : ''], R = [];
  [...rec.answers].sort((a, b) => a.pos - b.pos).forEach(a => {
    const t = T.get(a.pos) || {}, b = a.body, m = [b.hidden_ms || 0, b.restarts || 0, b.breaks || 0, b.paused_ms || 0, !!b.zoomed, !!b.image_failed, b.problem || '', (b.problem_note || '').replace(/\s+/g, ' '), a.opens, a.at, D.intro.conf_levels, b.lang || '', (b.order || []).join('+')];
    const put = (steps, back) => (steps.length ? steps : [null]).forEach((s, i) => R.push([...head, a.pos, t.phase, t.form, a.pub || t.pub, back, s ? i : '', ...(s ? [s.form, s.picks.join('+'), s.conf, s.want_test, (s.tests || []).join('+'), (s.test_note || '').replace(/\s+/g, ' '), s.test_ms || 0, s.ms, s.ms_first] : Array(9).fill('')), ...m]));
    put(b.steps, 0); (b.undone || []).forEach((u, i) => { if (u.length) put(u, i + 1); });
  });
  if (!R.length) R.push([...head, ...Array(COLS.length - head.length).fill('')]);
  return '\ufeff' + [COLS, ...R].map(r => r.map(cell).join(',')).join('\r\n') + '\r\n';
}
/* a trial run is served by the app itself to a signed-in admin: its answers go straight in, through the same door as a returned file */
if (D.trial) window.TRIAL = async () => {
  const r = await fetch('/api/admin/import', { method: 'POST', headers: { 'X-File-Name': `trial-${D.plans[who].code}.csv`, 'Content-Type': 'application/octet-stream' }, body: toCSV() });
  if (!r.ok) throw new Error('import');
  return `/admin#/study/${ID}/who/${(await r.json()).person}`;
};
function parse(text) {
  text = text.replace(/^\ufeff/, '');
  const line = text.split('\n', 1)[0], d = [',', ';', '\t'].sort((a, b) => line.split(b).length - line.split(a).length)[0], R = [[]]; let x = '', q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) { if (c !== '"') x += c; else if (text[i + 1] === '"') { x += '"'; i++; } else q = false; }
    else if (c === '"') q = true;
    else if (c === d) { R[R.length - 1].push(x); x = ''; }
    else if (c === '\n') { R[R.length - 1].push(x); x = ''; R.push([]); }
    else if (c !== '\r') x += c;
  }
  if (x || R[R.length - 1].length) R[R.length - 1].push(x);
  const h = R.shift();
  return R.filter(r => r.some(Boolean)).map(r => Object.fromEntries(h.map((k, i) => [k, r[i] ?? ''])));
}
window.OFFLINE.download = () => {
  load();
  const a = document.createElement('a'), n = rec.answers.length;
  a.href = URL.createObjectURL(new Blob([toCSV()], { type: 'text/csv;charset=utf-8' }));
  a.download = `${D.plans[who].code}-study-${ID}-${n}-of-${D.plans[who].tasks.length}-images.csv`; document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  rec.sent = n; save(); return a.download;
};
window.OFFLINE.unsaved = () => { load(); return rec ? rec.answers.length - Math.min(rec.sent || 0, rec.answers.length) : 0; };
/* go on from a file, e.g. on another computer. Returns the number of images in it; never replaces more work by less */
window.OFFLINE.open = async file => {
  load();
  const R = parse(await file.text()), T = new Map(D.plans[who].tasks.map(t => [t.pos, t])), num = x => Math.round(+x || 0), A = new Map();
  if (!R.length || !('answered_at' in R[0])) throw new ApiError('not_an_answer_file', 400);
  if (R.some(r => r.pos !== '' && (num(r.confidence_levels) || 3) !== D.intro.conf_levels)) throw new ApiError('other_scale', 400);
  if (R.some(r => r.study !== 's' + D.study || r.key !== 'k' + who.slice(0, 16))) throw new ApiError('other_file', 400);
  R.filter(r => r.pos !== '').forEach(r => {
    const p = num(r.pos), t = T.get(p); if (!t || t.pub !== r.image) return;
    if (!A.has(p)) A.set(p, { pos: p, pub: r.image, steps: {} });
    const a = A.get(p), k = num(r.taken_back);
    if (r.form) (a.steps[k] = a.steps[k] || [])[num(r.step)] = { form: r.form, picks: r.picks.split('+'), conf: num(r.confidence) || null, want_test: r.want_test === '1', tests: (r.tests || '').split('+').filter(Boolean), test_note: (r.test_note || '').replace(/^'(?=[=+\-@])/, ''), test_ms: num(r.test_ms), ms: num(r.ms), ms_first: r.ms_first === '' ? null : num(r.ms_first) };
    if (!k) { a.at = r.answered_at; a.opens = num(r.opens) || 1; a.body = { hidden_ms: num(r.hidden_ms), restarts: num(r.restarts), breaks: num(r.breaks), paused_ms: num(r.paused_ms), zoomed: r.zoomed === '1', image_failed: r.image_failed === '1', problem: r.problem, problem_note: r.problem_note.replace(/^'(?=[=+\-@])/, ''), lang: r.language || '', order: (r.button_order || '').split('+').filter(Boolean) }; }
  });
  const L = [...A.values()].filter(a => a.body).map(({ steps, body, ...a }) => { const u = Object.keys(steps).map(Number).filter(Boolean).sort((x, y) => x - y).map(k => steps[k]); return { ...a, body: { ...body, steps: steps[0] || [], ...(u.length ? { undone: u } : {}) } }; });
  if (L.length < rec.answers.length) throw new ApiError('less_in_file', 409);
  rec = { ...rec, started: !!R[0].agreed_at || rec.started, agreed: rec.agreed || R[0].agreed_at || undefined, version: rec.agreed ? rec.version : R[0].agreed_version || undefined, answers: L, levels: D.intro.conf_levels, back: {}, sent: L.length }; save();
  return L.length;
};
window.OFFLINE.reset = () => { store.del(key(who)); store.del(WHO); who = rec = null; };
})();
