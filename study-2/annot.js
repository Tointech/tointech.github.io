/* The participant page. The wording follows the language that the study team fixed for the study, so that everyone reads the same questions. */
'use strict';
(() => {
const app = $('#app');
let me = null, st = null, plan = null;           // me: person, st: study intro, plan: running task state
const imgURL = (pub, view, size) => window.OFFLINE ? `img/${pub}-${view}.jpg` : `/api/me/img/${pub}/${view}?size=${size}`;
let quit = () => {};                            // what the running image must do before the page changes: keep the work, stop the clock
const show = html => { quit(); quit = () => {}; document.onkeydown = null; app.innerHTML = html; scrollTo(0, 0); const h = $('h1', app); if (h) { h.tabIndex = -1; h.focus({ preventScroll: true }); h.style.outline = 'none'; } };
const T = {
  wrong_code: ['Mã không đúng. Kiểm tra lại mã được gửi cho bạn.', 'This code is not right. Please check the code you were sent.'],
  too_many_attempts: ['Thử quá nhiều lần. Đợi 5 phút rồi thử lại.', 'Too many attempts. Please wait 5 minutes.'],
  no_connection: ['Mất kết nối. Câu trả lời trước đã được lưu. Thử lại sau giây lát.', 'No connection. Your earlier answers are saved. Please try again in a moment.'],
  no_images_left: ['Hiện không còn ảnh nào cần trả lời. Cảm ơn bạn!', 'There are no images left to answer. Thank you!'],
  study_not_open: ['Phần này đang tạm dừng.', 'This part is paused.'],
  not_an_answer_file: ['Đây không phải file câu trả lời của trang này.', 'This is not an answer file of this page.'],
  other_file: ['File này thuộc về người khác hoặc phần khác.', 'This file belongs to another person or another study.'],
  less_in_file: ['Trình duyệt này đang có nhiều câu trả lời hơn trong file, nên giữ nguyên.', 'This browser already has more answers than the file, so nothing was changed.'],
  nothing_to_undo: ['Không quay lại được ảnh trước.', 'The previous image cannot be opened again.'],
  storage_blocked: ['Trình duyệt không cho lưu dữ liệu. Hãy tắt chế độ ẩn danh hoặc dùng trình duyệt khác.', 'This browser does not allow saving. Please leave private mode or use another browser.']
};
const say = e => T[e.message] ? L(...T[e.message]) : L('Có lỗi: ', 'Something went wrong: ') + e.message;
const saveBtn = () => window.OFFLINE ? `<button id="file">${L('Tải câu trả lời (CSV)', 'Download my answers (CSV)')}</button>` : '';
const bindSave = () => { const b = $('#file'); if (b) b.onclick = () => { try { window.OFFLINE.download(); } catch (e) { alert(say(e)); } }; };
const day = d => new Date(d + 'T12:00').toLocaleDateString(lang === 'en' ? 'en-GB' : 'vi-VN', { day: 'numeric', month: 'long', year: 'numeric' });

async function boot() {
  const c = (location.hash.match(/code=([\w-]+)/) || [])[1];           // personal link; the part after # is never sent to a server log
  if (c) { history.replaceState(null, '', location.pathname); try { await api('POST', '/api/login', { code: c }); } catch (e) { return login(say(e)); } }
  try { me = await api('GET', '/api/me'); } catch (e) { return e.status === 401 ? login() : login(say(e)); }
  const want = +(location.hash.match(/s=(\d+)/) || [])[1];
  if (want && me.studies.some(s => s.id === want)) { history.replaceState(null, '', location.pathname); return open(want); }
  home();
}

function langBtn() { return `<button id="lang" class="sm">${lang === 'en' ? 'Tiếng Việt' : 'English'}</button>`; }
function bindLang(again) { $('#lang').onclick = () => { lang = lang === 'en' ? 'vi' : 'en'; store.set('dc-lang', lang); again(); }; }

function login(err = '') {
  const demo = window.STUDY && window.STUDY.demo;
  show(`<div class="narrow"><div class="row between" style="margin:6vh 0 22px"><div><h1 style="margin:0">QuEST</h1><span class="mut">${L('Trả lời câu hỏi về ảnh y khoa', 'Questions about medical images')}</span></div>${langBtn()}</div>
   ${demo ? `<div class="note">${L('Đây là bản demo. Không có gì được gửi đi: câu trả lời chỉ nằm trong trình duyệt của bạn.', 'This is a demo. Nothing is sent: your answers stay in your browser.')}</div>` : `<p>${L('Nhập mã cá nhân mà nhóm nghiên cứu đã gửi cho bạn.', 'Enter the personal code that the study team sent you.')}</p>`}
   <form id="f"><label class="f">${L('Mã của bạn', 'Your code')}<input type="text" id="code" autocomplete="off" autocapitalize="characters" spellcheck="false" placeholder="S01-XXXXXXXX" value="${esc(demo || '')}" required></label>
   <p class="err" role="alert" style="min-height:24px;margin:8px 0">${esc(err)}</p><button class="go">${demo ? L('Thử ngay', 'Try it') : L('Vào', 'Continue')}</button></form>${demo ? `<p style="margin-top:28px"><a href="admin.html">${L('Xem trang của nhóm nghiên cứu (dữ liệu mô phỏng)', 'See the study team’s page (simulated data)')}</a></p>` : ''}</div>`);
  $('#code').focus(); bindLang(login);
  $('#f').onsubmit = async e => { e.preventDefault(); try { await api('POST', '/api/login', { code: $('#code').value }); boot(); } catch (x) { $('.err').textContent = say(x); } };
}

function home() {
  const c = me.studies.map(s => `<div class="card"><div class="row between"><div><h2 style="margin:0">${esc(s.name)}</h2><span class="mut sm">${s.finished ? L('Đã xong', 'Finished') : s.status !== 'open' && s.status !== 'draft' ? L('Đang tạm dừng', 'Paused') : s.total ? L(`Đã làm ${s.done} / ${s.total} ảnh`, `${s.done} of ${s.total} images done`) : L('Chưa bắt đầu', 'Not started')}${s.due && !s.finished ? ` · ${L('hạn', 'please finish by')} ${day(s.due)}` : ''}</span></div>
    ${s.finished || (s.status !== 'open' && s.status !== 'draft') ? '' : `<button class="go" data-s="${s.id}">${s.done ? L('Làm tiếp', 'Continue') : L('Bắt đầu', 'Start')}</button>`}</div>${s.total && !s.finished ? `<div class="bar" style="margin-top:12px"><i style="width:${100 * s.done / s.total}%"></i></div>` : ''}</div>`).join('');
  const fin = window.OFFLINE && me.studies.some(s => s.finished);
  show(`<div class="narrow"><div class="row between"><div><h1>${L('Việc của bạn', 'Your tasks')}</h1><p class="mut">${esc(me.name || me.code)}</p></div><span class="row">${langBtn()}<button id="out" class="sm">${L('Thoát', 'Log out')}</button></span></div>
   ${c || `<p>${L('Bạn chưa được giao việc nào. Nhóm nghiên cứu sẽ báo khi có.', 'You have no tasks yet. The study team will let you know.')}</p>`}
   ${window.OFFLINE && me.studies.some(s => s.done) ? `<div class="note ${fin ? '' : 'warn'}"><p>${fin ? sendText() : L('Câu trả lời đang được lưu trong trình duyệt này. Hãy làm tiếp trên cùng máy và cùng trình duyệt; thỉnh thoảng tải file CSV về để dự phòng.', 'Your answers are kept in this browser. Please continue on the same computer and browser, and download the CSV file now and then as a spare copy.')}</p>${newer()}${saveBtn()}${window.STUDY.demo ? ` <button id="reset">${L('Làm lại từ đầu', 'Start over')}</button>` : ''}</div>` : ''}
   ${window.OFFLINE && !window.STUDY.demo ? `<p class="sm"><button id="load" class="quiet sm">${L('Đã làm ở máy khác? Mở file CSV để làm tiếp', 'Worked on another computer? Open your CSV file to go on')}</button></p><p class="err" id="le" role="alert"></p>` : ''}</div>`);
  if ($('#load')) $('#load').onclick = () => { const i = document.createElement('input'); i.type = 'file'; i.accept = '.csv,text/csv'; i.onchange = async () => { try { await window.OFFLINE.open(i.files[0]); boot(); } catch (e) { $('#le').textContent = say(e.status === undefined ? new ApiError('not_an_answer_file', 400) : e); } }; i.click(); };
  bindLang(home); bindSave();
  if ($('#reset')) $('#reset').onclick = () => { window.OFFLINE.reset(); boot(); };
  $$('[data-s]').forEach(b => b.onclick = () => open(+b.dataset.s));
  $('#out').onclick = async () => { await api('POST', '/api/me/logout'); boot(); };
}
const newer = () => { const n = window.OFFLINE.unsaved(); return n ? `<p class="sm">${L(`${n} ảnh chưa có trong file CSV nào bạn đã tải.`, `${n} images are not in any CSV file you downloaded yet.`)}</p>` : ''; };
const sendText = () => window.STUDY.demo ? L('Bản demo: file kết quả chỉ để bạn xem.', 'Demo: the file is only for you to look at.')
  : L('Bước cuối: tải câu trả lời (file CSV) và gửi cho nhóm nghiên cứu', 'Last step: download your answers (a CSV file) and send the file to the study team') + ((window.STUDY.intro.return_to) ? `: <b>${esc(window.STUDY.intro.return_to)}</b>` : '.');

async function open(id) {
  try { st = await api('GET', `/api/me/studies/${id}`); } catch (e) { return fail(e, () => open(id)); }
  lang = st.lang; document.documentElement.lang = lang;               // fixed wording inside a study
  if (st.started) return next();
  const list = st.info.split('\n').filter(x => x.trim());
  show(`<div class="narrow"><h1>${esc(st.name)}</h1><p>${esc(list[0])}</p><ul>${list.slice(1).map(x => `<li>${esc(x)}</li>`).join('')}</ul>
   <p class="mut">${st.kind === 'entry' ? L(`Trước hết là phần hướng dẫn, sau đó là entry test gồm ${st.images} ảnh.`, `First the instructions, then the entry test with ${st.images} images.`) : L(`Trước hết là phần hướng dẫn, sau đó tối đa ${st.images} ảnh.`, `First the instructions, then up to ${st.images} images.`)} ${L(`Khoảng ${st.minutes} phút, có thể tạm dừng bất cứ lúc nào.`, `About ${st.minutes} minutes; you can pause at any time.`)}${st.due ? ` ${L('Hạn', 'Please finish by')}: ${day(st.due)}.` : ''}</p>
   <p class="mut phone">${L('Ảnh xem trên máy tính sẽ rõ hơn điện thoại.', 'The images are easier to judge on a computer than on a phone.')}</p>
   <label class="c"><input type="checkbox" id="ok"><span>${L('Tôi đã đọc thông tin về nghiên cứu và đồng ý tham gia.', 'I have read the study information and I agree to take part.')}</span></label>
   <p style="margin-top:18px"><button class="go" id="g" disabled>${L('Tiếp tục', 'Continue')}</button> <button id="b">${L('Quay lại', 'Back')}</button></p></div>`);
  $('#ok').onchange = e => { $('#g').disabled = !e.target.checked; };
  $('#g').onclick = () => learn(0); $('#b').onclick = back;
}
const back = () => { lang = store.get('dc-lang') || lang; boot(); };

const caption = (v, info) => esc(v[st.lang]) + (info && v === st.views[0] ? `. ${info.age} ${L('tuổi', 'years')}, ${esc(L({ male: 'nam', female: 'nữ' }[info.sex] || info.sex, info.sex))}, ${esc(info.site)}` : '');
const shots = (pub, info) => st.views.map(v => ({ src: imgURL(pub, v.key, 'l'), cap: caption(v, info).replace(/&#39;/g, "'") }));
/* The instructions: the images, the questions, one page per type, then a check that everything was read. Only that last page opens the test.
   This is a document, not a test: nothing is asked and nothing is scored. `again` = opened from the last page, to read it once more. */
const TYPE0 = 2;                                                           // the first page about a type
const title = i => i === 0 ? L('Các ảnh', 'The images') : i === 1 ? L('Các câu hỏi', 'The questions') : st.text[st.order[i - TYPE0]][0];
function aboutPage() {
  return `${st.about.map(x => `<p>${esc(x)}</p>`).join('')}<p>${L(`Mỗi ảnh thuộc một trong ${st.order.length} loại:`, `Every case is one of these ${st.order.length} types:`)}</p><ul>${st.order.map(k => `<li>${esc(st.text[k][0])}</li>`).join('')}</ul><p>${L('Mỗi loại có một trang mô tả ở phần sau.', 'Each type has its own page further on.')}</p>`;
}
function questionPage() {
  const H = { exclude: L(`Chọn 1 đến ${st.exclude_max} loại mà bạn chắc chắn không phải.`, `Choose 1 to ${st.exclude_max} types that you are sure it is not.`), top2: L('Chọn đúng hai loại.', 'Choose exactly two types.'), name: L('Chọn một loại.', 'Choose one type.') }, F = st.forms;
  const mix = st.chain && st.single ? L('Có ảnh được hỏi cả ba câu theo thứ tự này; có ảnh chỉ được hỏi một câu.', 'Some images ask all three, in this order. Other images ask only one of them.') : st.chain ? L('Mỗi ảnh được hỏi cả ba câu theo thứ tự này.', 'Every image asks all three, in this order.') : F.length > 1 ? L('Mỗi ảnh chỉ được hỏi một trong các câu này.', 'Every image asks one of them.') : '';
  return `<ul class="asks">${F.map(f => `<li><b>${Q(f)}</b><br>${H[f]}</li>`).join('')}</ul>${mix ? `<p>${mix}</p>` : ''}
   ${st.chain ? `<p>${L('Khi hỏi cả ba câu: loại đã bị loại trừ thì không chọn được ở câu sau, và tên phải là một trong hai loại bạn vừa chọn.', 'When all three are asked, a type that you ruled out cannot be chosen afterwards, and the last answer must be one of the two types you chose just before.')}</p>` : ''}
   ${st.confidence ? `<p>${L('Sau mỗi câu, bạn cho biết mình chắc đến mức nào: không chắc, khá chắc hoặc rất chắc.', 'After every question you say how sure you are: not sure, fairly sure or very sure.')}</p>` : ''}
   ${st.want_test && F.includes('name') ? `<p>${L('Sau khi chọn tên, bạn cho biết có muốn thêm một xét nghiệm khác để xác nhận không. Sẽ không có xét nghiệm nào được làm.', 'After naming the type, you say whether you would want another test to confirm it. No test will be done.')}</p>` : ''}
   <p>${L('Bạn sẽ không được báo đúng hay sai. Thời gian trả lời được ghi lại, nhưng không có giới hạn. Muốn nghỉ, hãy bấm “Tạm dừng”: đồng hồ sẽ dừng.', 'You will not be told whether an answer is right. Answer times are recorded, but there is no time limit. To take a break, press “Pause”: the clock stops.')}</p>`;
}
function learn(i, again) {
  const N = TYPE0 + st.order.length, k = st.order[i - TYPE0], X = k ? st.examples.filter(x => x.label === k) : [];
  if (i >= N) return ready();
  show(`<div class="learn"><div class="top"><span class="mut sm">${L('Hướng dẫn', 'Instructions')} ${i + 1} / ${N}</span><div class="bar"><i style="width:${100 * (i + 1) / N}%"></i></div></div>
   <h1>${esc(title(i))}</h1>${i === 0 ? aboutPage() : i === 1 ? questionPage() : `<p>${esc(st.text[k][1])}</p>${X.length ? `<p class="mut sm" style="margin-bottom:6px">${L('Ảnh ví dụ của loại này (bấm để phóng to):', 'Examples of this type (click to enlarge):')}</p>` : ''}<div class="thumbs">${X.map(x => st.views.map((v, j) => `<button data-ex="${x.pub}" data-j="${j}" aria-label="${L('Phóng to', 'Enlarge')}: ${esc(v[st.lang])}"><img src="${imgURL(x.pub, v.key, 'm')}" alt=""></button>`).join('')).join('')}</div>`}
   <div class="row"><button class="go" id="g">${again ? L('Xong', 'Done') : L('Tiếp', 'Next')}</button>${i && !again ? `<button id="b">${L('Quay lại', 'Back')}</button>` : ''}</div></div>`);
  $$('[data-ex]').forEach(b => b.onclick = () => { const x = X.find(e => e.pub === b.dataset.ex); viewer(shots(x.pub, x.info), +b.dataset.j); });
  if ($('#b')) $('#b').onclick = () => learn(i - 1);
  $('#g').onclick = () => again ? ready() : learn(i + 1);
}
function ready() {
  const N = TYPE0 + st.order.length, test = st.kind === 'entry';
  show(`<div class="narrow" id="ready"><h1>${L('Bạn đã đọc hết hướng dẫn chưa?', 'Have you read all the instructions?')}</h1><p>${L('Bấm vào một trang để đọc lại. Khi đã bắt đầu thì không xem lại được các trang này.', 'Open a page to read it again. Once you start, you cannot come back to these pages.')}</p>
   <div class="opts">${Array.from({ length: N }, (_, i) => `<button data-p="${i}"><span class="ok">✓</span><span>${esc(title(i))}</span></button>`).join('')}</div>
   <label class="c"><input type="checkbox" id="read"><span>${L('Tôi đã đọc và hiểu toàn bộ hướng dẫn.', 'I have read and understood all the instructions.')}</span></label>
   <p style="margin-top:18px"><button class="go" id="g" disabled>${test ? L('Bắt đầu entry test', 'Start the entry test') : L('Bắt đầu', 'Start')}</button></p></div>`);
  $$('[data-p]').forEach(b => b.onclick = () => learn(+b.dataset.p, true));
  $('#read').onchange = e => { $('#g').disabled = !e.target.checked; };
  $('#g').onclick = async () => { $('#g').disabled = true; try { await api('POST', `/api/me/studies/${st.id}/start`, { agree: true }); st.started = true; next(); } catch (e) { fail(e, ready); } };
}
const keep = t => `dc-now-${me.code}-${t.pub}`;           // the unfinished image: choices and time so far
const undo = async () => { try { await api('POST', `/api/me/studies/${st.id}/undo`); next(); } catch (e) { fail(e, () => next()); } };
const Q = f => ({
  name: L('Đây là loại nào?', 'Which type is it?'),
  top2: L('Hai loại nào có khả năng nhất?', 'Which two types are most likely?'),
  exclude: L('Chắc chắn không phải loại nào?', 'Which types is it surely not?')
}[f]);

async function next() {
  let t;
  try { t = await api('GET', `/api/me/studies/${st.id}/next`); } catch (e) { return fail(e, next); }
  if (t.paused) return show(`<div class="narrow"><h1>${L('Đang tạm dừng', 'Paused')}</h1><p>${L('Nhóm nghiên cứu đang tạm dừng phần này. Câu trả lời của bạn đã được lưu.', 'The study team has paused this part. Your answers are saved.')}</p></div>`);
  if (t.done) return done(t.can_undo);
  ask(t);
}

function ask(t) {
  const forms = t.form === 'chain' ? ['exclude', 'top2', 'name'] : [t.form], K = st.order, KEY = keep(t), N = forms.length, touch = matchMedia('(hover: none)').matches;
  let was = null; try { was = JSON.parse(store.get(KEY) || 'null'); } catch (e) { /* unreadable: start the image again */ }
  /* W: everything about this image. It is written to the browser after every click, so a closed tab, a crash or a pause loses nothing.
     ms: time on each question while the image was on screen, added up over "redo", pauses and coming back */
  const W = { step: 0, part: 'pick', picks: [], conf: null, gone: [], two: null, out: [], ms: Array(N).fill(0), first: Array(N).fill(null), hid: 0, redo: 0, br: 0, paused: 0, zoom: false, problem: '', note: '', ...(t.prior || {}), ...(was || {}) };
  if (was) W.br++;
  let on = null, h0 = null, loaded = false, locked = false, sent = false, dead = false;                 // on: the clock runs since; part: pick -> sure -> test (naming only)
  const tick = () => { if (on !== null) { const x = performance.now(); W.ms[W.step] += x - on; on = x; } };
  const keepW = () => { if (loaded && !locked && !sent) { tick(); store.set(KEY, JSON.stringify(W)); } };
  show(`<div class="top"><span class="mut sm" style="white-space:nowrap">${L('Ảnh', 'Image')} ${t.pos} / ${t.total}</span><div class="bar"><i style="width:${100 * (t.pos - 1) / t.total}%"></i></div>${t.can_undo ? `<button id="prev" class="sm">↶ ${L('Sửa ảnh trước', 'Previous image')}</button>` : ''}<button id="rest" class="sm">❚❚ ${L('Tạm dừng', 'Pause')}</button></div>
   <div class="task"><div class="pics">${st.views.map((v, j) => `<figure><button data-z="${j}" aria-label="${L('Phóng to', 'Enlarge')}"><img src="${imgURL(t.pub, v.key, 'm')}" alt="${esc(v[st.lang])}"></button><figcaption>${caption(v, t.info)}</figcaption></figure>`).join('')}</div><div id="side"></div></div>`);
  if (t.preload) st.views.forEach(v => { new Image().src = imgURL(t.preload, v.key, 'm'); });
  const ims = $$('.pics img'); let left = ims.length;
  const ready = () => { if (--left === 0) { loaded = true; if (document.hidden) h0 = performance.now(); else on = performance.now(); keepW(); draw(); } };            // the clock starts when every image is on screen
  const vis = () => {
    if (!loaded || locked || $('#paused')) return;
    if (document.hidden) { keepW(); on = null; h0 = performance.now(); } else if (h0 !== null) { W.hid += performance.now() - h0; h0 = null; on = performance.now(); }
  };
  const net = () => ims.forEach(x => { if (!x.naturalWidth) x.dispatchEvent(new Event('again')); });                    // the connection is back: load what is missing
  document.addEventListener('visibilitychange', vis); addEventListener('pagehide', keepW); addEventListener('online', net);
  const beat = setInterval(keepW, 5000);
  quit = () => { keepW(); on = null; dead = true; clearInterval(beat); document.removeEventListener('visibilitychange', vis); removeEventListener('pagehide', keepW); removeEventListener('online', net); $$('dialog').forEach(d => d.close()); };
  $$('[data-z]').forEach(b => b.onclick = () => { W.zoom = true; viewer(shots(t.pub, t.info), +b.dataset.z); });
  if ($('#prev')) $('#prev').onclick = () => { if (!locked && confirm(L('Mở lại ảnh trước để trả lời lại? Câu trả lời cũ vẫn được ghi lại.', 'Open the previous image and answer it again? The earlier answer stays on record.'))) undo(); };

  /* pause: the images are covered and the clock stands still; the image goes on exactly where it was */
  $('#rest').onclick = () => {
    if (locked) return;
    keepW(); on = null; const p0 = performance.now(), d = document.createElement('dialog'); d.className = 'pause'; d.id = 'paused';
    d.innerHTML = `<div class="narrow"><h1>${L('Đang tạm dừng', 'Paused')}</h1><p>${window.OFFLINE ? L('Mọi thứ bạn đã làm được lưu trong trình duyệt này. Bạn có thể đóng trang và quay lại sau bằng cùng đường link, trên cùng máy và cùng trình duyệt.', 'Everything you did is saved in this browser. You can close the page and come back later with the same link, on the same computer and browser.') : L('Mọi thứ bạn đã làm được lưu. Bạn có thể đóng trang và quay lại sau.', 'Everything you did is saved. You can close the page and come back later.')}</p><p class="mut">${L('Đồng hồ đang dừng.', 'The clock is stopped.')}</p>${window.OFFLINE ? newer() : ''}<p class="row"><button class="go" id="res">${L('Làm tiếp', 'Continue')}</button>${saveBtn()}<button id="lv">${L('Về danh sách', 'Back to my tasks')}</button></p></div>`;
    document.body.append(d); bindSave();
    d.addEventListener('close', () => { d.remove(); if (dead) return; W.paused += performance.now() - p0; W.br++; if (loaded) { if (document.hidden) h0 = performance.now(); else { h0 = null; on = performance.now(); } } keepW(); });
    $('#res', d).onclick = () => d.close(); $('#lv', d).onclick = back;
    d.showModal(); $('#res', d).focus();
  };

  const f = () => forms[W.step], can = k => !W.gone.includes(k) && !(W.two && !W.two.includes(k));
  const enough = () => ({ name: W.picks.length === 1, top2: W.picks.length === 2, exclude: W.picks.length >= 1 })[f()];
  const LEVEL = [L('Không chắc', 'Not sure'), L('Khá chắc', 'Fairly sure'), L('Rất chắc', 'Very sure')];
  const fresh = () => { W.part = 'pick'; W.picks = []; W.conf = null; };
  const kbd = i => !touch && i < 9 ? `<kbd aria-hidden="true">${i + 1}</kbd>` : '';
  const hint = (...x) => touch ? '' : `<p class="keys mut">${L('Phím', 'Keys')}: ${x.filter(Boolean).join(' · ')}</p>`;

  /* one thing at a time: choose, then say how sure, then (when naming) whether another test is needed. Every type keeps its place and its key. */
  function draw() {
    if (dead) return;
    const q = f(), names = W.picks.map(k => esc(st.text[k][0])).join(', '), of = N > 1 ? `<p class="mut sm" style="margin:0 0 4px">${L('Câu', 'Question')} ${W.step + 1} / ${N}</p>` : '';
    const chosen = `<p class="chosen"><span class="mut sm">${q === 'exclude' ? L('Chắc chắn không phải', 'Surely not') : L('Bạn chọn', 'You chose')}</span><br>${names}</p>`, change = `<button id="undo" class="quiet">← ${L('Sửa', 'Change')}</button>`, bs = `Backspace ${L('sửa', 'change')}`;
    let h;
    if (locked) h = `<p class="mut" role="status">${L('Đang lưu…', 'Saving…')}</p>`;
    else if (W.part === 'pick') h = `${of}<p class="q">${Q(q)}</p>${q === 'exclude' ? `<p class="mut sm" style="margin:0">${L(`Chọn 1 đến ${st.exclude_max} loại`, `Choose 1 to ${st.exclude_max}`)}</p>` : ''}
      <div class="opts">${K.map((k, i) => `<button data-k="${k}" class="${W.picks.includes(k) ? q === 'exclude' ? 'x' : 'on' : ''}" aria-pressed="${W.picks.includes(k)}" ${can(k) ? '' : 'disabled'}>${kbd(i)}<span>${esc(st.text[k][0])}</span></button>`).join('')}</div>
      <div class="row">${q === 'exclude' || W.picks.length && enough() ? `<button class="go" id="go" ${enough() ? '' : 'disabled'}>${L('Tiếp', 'Next')}</button>` : ''}${W.step ? `<button id="re" class="quiet">${L('Làm lại ảnh này', 'Redo this image')}</button>` : ''}</div>${hint(`1–${Math.min(9, K.length)} ${L('chọn', 'choose')}`, q === 'exclude' && `Enter ${L('tiếp', 'next')}`)}`;
    else if (W.part === 'sure') h = `${of}${chosen}<p class="q">${L('Bạn chắc đến mức nào?', 'How sure are you?')}</p><div class="opts">${LEVEL.map((x, j) => `<button data-c="${j + 1}">${kbd(j)}<span>${x}</span></button>`).join('')}</div>${change}${hint('1–3', bs)}`;
    else h = `${of}${chosen}<p class="q">${L('Bạn có muốn thêm một xét nghiệm khác để xác nhận không?', 'Would you want another test to confirm this?')}</p><div class="opts"><button data-w="1">${kbd(0)}<span>${L('Có', 'Yes')}</span></button><button data-w="0">${kbd(1)}<span>${L('Không', 'No')}</span></button></div>${change}${hint('1–2', bs)}`;
    $('#side').innerHTML = `<div id="end">${h}</div><p class="err" role="alert" id="er"></p>${locked ? '' : `<p class="flag"><button id="bad" class="quiet sm">⚑ ${W.problem ? L('Đã báo ảnh có vấn đề (sửa)', 'Problem reported (change)') : L('Ảnh có vấn đề?', 'Problem with this image?')}</button></p>`}`;
    $$('[data-k]').forEach(b => b.onclick = () => press(b.dataset.k));
    $$('[data-c]').forEach(b => b.onclick = () => { W.conf = +b.dataset.c; onward(); });
    $$('[data-w]').forEach(b => b.onclick = () => ok(b.dataset.w === '1'));
    if ($('#go')) $('#go').onclick = onward;
    if ($('#undo')) $('#undo').onclick = () => { W.part = W.part === 'test' && st.confidence ? 'sure' : 'pick'; keepW(); draw(); };
    if ($('#re')) $('#re').onclick = () => { tick(); W.redo++; W.step = 0; W.gone = []; W.two = null; W.out = []; fresh(); keepW(); draw(); };
    if ($('#bad')) $('#bad').onclick = report;
  }
  function onward() {
    if (!enough()) return;
    if (W.part === 'pick' && st.confidence) W.part = 'sure';
    else if (W.part !== 'test' && f() === 'name' && st.want_test) W.part = 'test';
    else return ok(false);
    keepW(); draw();
  }
  function press(k) {
    if (locked || W.part !== 'pick' || !loaded || !can(k)) return;
    tick(); if (W.first[W.step] === null) W.first[W.step] = Math.round(W.ms[W.step]);
    const q = f(), i = W.picks.indexOf(k), max = { name: 1, top2: 2, exclude: st.exclude_max }[q];
    if (i >= 0) { W.picks.splice(i, 1); keepW(); return draw(); }
    if (W.picks.length < max) W.picks.push(k);
    else if (q === 'name') W.picks = [k];
    else { $('#er').textContent = L(`Tối đa ${max} loại. Bấm lại một loại để bỏ chọn.`, `At most ${max}. Click one again to remove it.`); return; }
    if (q !== 'exclude' && enough()) onward(); else { keepW(); draw(); }              // the last choice leads straight on; “Change” goes back
  }
  function ok(want) {
    if (locked || !loaded || !enough()) return;
    tick(); W.out.push({ form: f(), picks: [...W.picks], conf: W.conf, want_test: want });
    if (W.step < N - 1) {
      if (f() === 'exclude') W.gone = [...W.picks];
      if (f() === 'top2') W.two = [...W.picks];
      W.step++; fresh(); keepW(); return draw();
    }
    send({ steps: W.out.map((x, i) => ({ ...x, ms: Math.round(W.ms[i]), ms_first: W.first[i] })) });
  }
  function send(part) {
    const last = JSON.stringify({ ...W, out: W.out.slice(0, -1) });                                     // if the answer cannot be stored, the image is still there afterwards
    locked = true; on = null; draw();
    const body = { hidden_ms: Math.round(W.hid), restarts: W.redo, breaks: W.br, paused_ms: Math.round(W.paused), zoomed: W.zoom, problem: W.problem, problem_note: W.note, ...part };
    store.set(KEY, last);
    let tries = 0;
    const go = async () => {
      try {
        await api('POST', `/api/me/studies/${st.id}/tasks/${t.id}`, body);
        sent = true; store.del(KEY);
        if (dead) return;
        next();
      } catch (e) {
        if (dead) return;
        if (e.status === 409 && e.message === 'not_current_task') { sent = true; store.del(KEY); return next(); }            // already saved, e.g. in another tab
        if (e.status === 401) return boot();
        if (e.status === 0 && ++tries % 4) { $('#end').innerHTML = `<p class="mut" role="status">${L('Mạng chậm, đang gửi lại…', 'Slow connection, sending again…')}</p>`; return setTimeout(go, 1500 * (tries % 4)); }
        $('#end').innerHTML = `<p class="err">${esc(say(e))}</p><button class="go" id="ag">${L('Gửi lại', 'Send again')}</button>`; $('#ag').onclick = go;
      }
    };
    go();
  }
  /* the image is there but something is wrong with it: noted next to the answer */
  function report() {
    const d = document.createElement('dialog'); d.className = 'box'; d.style.width = 'min(460px,94vw)';
    d.innerHTML = `<form method="dialog"><h2>${L('Ảnh có vấn đề gì?', 'What is wrong with the image?')}</h2>${[['quality', L('Mờ, bị cắt hoặc không thấy rõ tổn thương', 'Blurred, cut off, or the finding cannot be seen')], ['other', L('Vấn đề khác', 'Something else')], ['', L('Không có vấn đề', 'No problem')]].map(([v, x]) => `<label class="c" style="margin:8px 0"><input type="radio" name="p" value="${v}" ${(W.problem || 'quality') === v ? 'checked' : ''}><span>${x}</span></label>`).join('')}<label class="f">${L('Ghi chú (không bắt buộc)', 'Note (optional)')}<input type="text" id="note" maxlength="300" value="${esc(W.note)}"></label><p class="mut sm" style="margin-top:10px">${L('Bạn vẫn trả lời ảnh này theo khả năng tốt nhất.', 'Please still answer this image as well as you can.')}</p><div class="row"><button class="go" value="ok">${L('Lưu', 'Save')}</button><button value="">${L('Huỷ', 'Cancel')}</button></div></form>`;
    document.body.append(d);
    d.addEventListener('close', () => { if (d.returnValue === 'ok' && !dead) { W.problem = $('[name=p]:checked', d).value; W.note = W.problem ? $('#note', d).value.trim() : ''; keepW(); draw(); } d.remove(); });
    d.showModal();
  }
  document.onkeydown = e => {                                                   // number = the button in that place, Enter = Next, Backspace = Change
    if (e.repeat || e.ctrlKey || e.metaKey || e.altKey || $('dialog[open]')) return;
    const hit = b => { if (b && !b.disabled) { e.preventDefault(); b.click(); } };
    if (+e.key >= 1) hit($$('.opts button')[+e.key - 1]);
    else if (e.key === 'Backspace') hit($('#undo'));
    else if (e.key === 'Enter' && !e.target.closest('button')) hit($('#ag') || $('#go'));
  };
  $('#side').innerHTML = `<p class="mut">${L('Đang tải ảnh…', 'Loading the images…')}</p>`;
  // last on purpose: an image from the cache is ready at once and draws the question immediately
  // an image that does not load is tried again; nobody is asked about an image they cannot see
  ims.forEach(x => {
    if (x.complete && x.naturalWidth) return ready();
    const src = x.getAttribute('src'); let n = 0;
    const again = () => { if (x.isConnected && !x.naturalWidth) x.src = `${src}${src.includes('?') ? '&' : '?'}r=${++n}`; };
    x.onload = ready;
    x.onerror = () => {
      if (dead) return;
      if (n % 3 < 2) return setTimeout(again, 1000);
      $('#side').innerHTML = `<p class="err" role="alert">${L('Ảnh chưa tải được. Những gì bạn đã làm vẫn được lưu. Kiểm tra mạng rồi thử lại.', 'The image did not load. Your work so far is saved. Check your connection and try again.')}</p><div class="row"><button class="go" id="im">${L('Tải lại ảnh', 'Load the image again')}</button>${navigator.onLine ? `<button id="skip" class="quiet">${L('Bỏ qua ảnh này', 'Skip this image')}</button>` : ''}</div>`;
      $('#im').onclick = () => { $('#side').innerHTML = `<p class="mut">${L('Đang tải ảnh…', 'Loading the images…')}</p>`; net(); };
      if ($('#skip')) $('#skip').onclick = () => { if (confirm(L('Bỏ qua ảnh này? Chỉ nên làm vậy khi đã thử tải lại mà không được.', 'Skip this image? Only do this if loading it again does not help.'))) { W.problem = 'load'; send({ steps: [], image_failed: true }); } };
    };
    x.addEventListener('again', again);
  });
}

function done(canUndo) {
  show(`<div class="narrow"><h1>${L('Xong rồi, cảm ơn bạn!', 'Finished, thank you!')}</h1><p>${window.OFFLINE ? sendText() : L('Tất cả câu trả lời đã được lưu. Bạn có thể đóng trang này.', 'All your answers are saved. You can close this page.')}</p><p class="row">${window.OFFLINE ? saveBtn().replace('<button', '<button class="go"') : ''}${canUndo ? `<button id="prev">↶ ${L('Sửa ảnh cuối', 'Change the last image')}</button>` : ''}<button id="b">${L('Về danh sách', 'Back to my tasks')}</button></p><p class="mut sm">${esc(st.credit)}</p></div>`);
  bindSave(); $('#b').onclick = back; if ($('#prev')) $('#prev').onclick = undo;
}
function fail(e, again) {
  if (e.status === 401) return boot();
  show(`<div class="narrow"><h1>${L('Chưa tiếp tục được', 'Cannot continue')}</h1><p>${esc(say(e))}</p><button class="go" id="g">${L('Thử lại', 'Try again')}</button> <button id="b">${L('Về danh sách', 'Back to my tasks')}</button></div>`);
  $('#g').onclick = again; $('#b').onclick = back;
}
addEventListener('hashchange', () => { if (location.hash.includes('code=')) boot(); });
boot();
})();
