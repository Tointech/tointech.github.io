/* Shared by both pages: escaping, language, requests, tooltip, image viewer. Classic scripts, no build step. */
'use strict';
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => '&#' + c.charCodeAt(0) + ';');
const store = {
  get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); return true; } catch (e) { return false; } },
  del(k) { try { localStorage.removeItem(k); } catch (e) { /* storage blocked */ } }
};
let lang = store.get('dc-lang') || 'vi';
const L = (vi, en) => lang === 'en' ? en : vi;
/* the levels of confidence: [name, what it means]. Five as in ExCL; studies made before 2026-12-30 had three */
const SURE = n => n === 3 ? [[L('Không chắc', 'Not sure')], [L('Khá chắc', 'Fairly sure')], [L('Rất chắc', 'Very sure')]] : [
  [L('Đoán', 'Guess'), L('Tôi chỉ đoán.', 'I am only guessing.')],
  [L('Ít chắc', 'Slightly sure'), L('Tôi nghiêng về câu trả lời này, nhưng rất dễ sai.', 'I lean towards this answer, but it could easily be wrong.')],
  [L('Khá chắc', 'Moderately sure'), L('Tôi nghĩ mình đúng nhiều hơn sai.', 'I think it is more likely right than wrong.')],
  [L('Rất chắc', 'Very sure'), L('Tôi chỉ còn chút nghi ngờ.', 'Only a small doubt is left.')],
  [L('Gần như chắc chắn', 'Almost certain'), L('Tôi sẽ ngạc nhiên nếu câu trả lời này sai.', 'I would be surprised if it were wrong.')]];

class ApiError extends Error { constructor(code, status) { super(code); this.status = status; } }
async function api(method, path, body) {
  if (window.OFFLINE) return window.OFFLINE(method, path, body);
  if (window.SNAPSHOT) {                                              // read-only copy: every reply was saved as a file
    const r = await fetch('data/' + (path.replace('/api/admin', '').replace(/[^a-z0-9]+/gi, '_') || '_') + '.json');
    if (method !== 'GET' || !r.ok) throw new ApiError('not_in_the_demo', 404);
    return r.json();
  }
  let r;
  try {
    r = await fetch(path, { method, headers: body ? { 'Content-Type': 'application/json' } : {}, body: body ? JSON.stringify(body) : undefined, credentials: 'same-origin', signal: path.startsWith('/api/me') && AbortSignal.timeout ? AbortSignal.timeout(20000) : undefined });
  } catch (e) { throw new ApiError('no_connection', 0); }
  const isJson = (r.headers.get('content-type') || '').includes('json');
  const j = isJson ? await r.json() : null;
  if (!r.ok) throw new ApiError(j && typeof j.detail === 'string' ? j.detail : 'error_' + r.status, r.status);
  return j;
}

/* full-screen viewer: wheel, pinch or +/- to zoom, drag to move, double click to reset, Esc to close */
function viewer(images, start = 0) {
  const d = document.createElement('dialog');
  d.className = 'viewer';
  d.innerHTML = `<div class="stage"><img alt=""></div><div class="vbar"><span class="cap"></span><span>${images.length > 1 ? `<button data-v="flip">⇄ ${L('Ảnh kia', 'Other photo')}</button>` : ''}<button data-v="-">−</button><button data-v="0">${L('Vừa khung', 'Fit')}</button><button data-v="+">+</button><button data-v="x">✕ ${L('Đóng', 'Close')}</button></span></div>`;
  document.body.append(d);
  const im = $('img', d), st = $('.stage', d);
  let i = start, z = 1, x = 0, y = 0, drag = null, gap = 0;
  const P = new Map(), pair = () => { const [a, b] = [...P.values()]; return { d: Math.hypot(a[0] - b[0], a[1] - b[1]), c: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] }; };          // fingers on the screen
  const put = () => { im.style.transform = `translate(${x}px,${y}px) scale(${z})`; };
  const load = () => { z = 1; x = y = 0; im.src = images[i].src; $('.cap', d).textContent = images[i].cap; put(); };
  const zoom = (f, cx = 0, cy = 0) => { const n = Math.min(12, Math.max(1, z * f)); x = cx - (cx - x) * n / z; y = cy - (cy - y) * n / z; z = n; if (z === 1) x = y = 0; put(); };
  const mid = e => { const b = st.getBoundingClientRect(); return [e.clientX - b.left - b.width / 2, e.clientY - b.top - b.height / 2]; };
  st.addEventListener('wheel', e => { e.preventDefault(); zoom(e.deltaY < 0 ? 1.2 : 1 / 1.2, ...mid(e)); }, { passive: false });
  st.addEventListener('dblclick', e => z > 1 ? zoom(0.0001) : zoom(3, ...mid(e)));
  st.addEventListener('pointerdown', e => { P.set(e.pointerId, mid(e)); if (P.size === 2) gap = pair().d; drag = [e.clientX - x, e.clientY - y]; st.setPointerCapture(e.pointerId); });
  st.addEventListener('pointermove', e => { if (P.has(e.pointerId)) P.set(e.pointerId, mid(e)); if (P.size === 2) { const p = pair(); if (gap) zoom(p.d / gap, ...p.c); gap = p.d; drag = null; return; } if (drag && z > 1) { x = e.clientX - drag[0]; y = e.clientY - drag[1]; put(); } });
  ['pointerup', 'pointercancel'].forEach(k => st.addEventListener(k, e => { P.delete(e.pointerId); drag = null; }));
  const act = { '+': () => zoom(1.4), '-': () => zoom(1 / 1.4), 0: () => zoom(0.0001), x: () => d.close(), flip: () => { i = (i + 1) % images.length; load(); } };
  d.addEventListener('click', e => { const b = e.target.closest('[data-v]'); if (b) act[b.dataset.v](); });
  d.addEventListener('keydown', e => { e.stopPropagation(); if (act[e.key]) act[e.key](); if ((e.key === 'ArrowRight' || e.key === 'ArrowLeft') && images.length > 1) act.flip(); });
  d.addEventListener('close', () => d.remove());
  load(); d.showModal();
}
