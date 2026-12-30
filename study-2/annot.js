/* The participant page. People can switch between English and Vietnamese on every page, also inside a question; technical terms are English in both.
   The language used for every image is stored with the answer. */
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
  other_scale: ['File này dùng thang độ chắc chắn cũ nên không mở tiếp được.', 'This file uses the old scale of confidence and cannot be continued.'],
  less_in_file: ['Trình duyệt này đang có nhiều câu trả lời hơn trong file, nên giữ nguyên.', 'This browser already has more answers than the file, so nothing was changed.'],
  nothing_to_undo: ['Không quay lại được ảnh trước.', 'The previous image cannot be opened again.'],
  storage_blocked: ['Trình duyệt không cho lưu dữ liệu. Hãy tắt chế độ ẩn danh hoặc dùng trình duyệt khác.', 'This browser does not allow saving. Please leave private mode or use another browser.']
};
const say = e => T[e.message] ? L(...T[e.message]) : L('Có lỗi: ', 'Something went wrong: ') + e.message;
const saveBtn = () => window.OFFLINE ? `<button id="file">${L('Tải câu trả lời (CSV)', 'Download my answers (CSV)')}</button>` : '';
const bindSave = () => { const b = $('#file'); if (b) b.onclick = () => { try {
  const name = window.OFFLINE.download(); let p = $('#saved'); if (!p) { p = document.createElement('p'); p.id = 'saved'; p.className = 'ok sm'; p.role = 'status'; b.parentElement.after(p); }
  p.textContent = L(`✓ Đã tải ${name}. File nằm trong thư mục tải về (Downloads).`, `✓ ${name} was downloaded. It is in your Downloads folder.`); const n = $('#newer'); if (n) n.remove();
} catch (e) { alert(say(e)); } }; };
/* the button in the question window: the finished images so far, as a file that can be sent at once */
function saveNow(n, N) {
  $$('.toast').forEach(x => x.remove());
  const d = document.createElement('div'), to = window.STUDY.intro.return_to; d.className = 'toast'; d.role = 'status';
  try {
    if (!n) d.textContent = L('Chưa có ảnh nào làm xong để lưu vào file.', 'No finished image to put in a file yet.');
    else { const f = window.OFFLINE.download(); d.textContent = L(`✓ Đã lưu ${n} / ${N} ảnh vào file ${f} (thư mục Downloads). Bạn có thể gửi file này ngay${to ? ` cho ${to}` : ''}, rồi làm tiếp và gửi file mới sau.`, `✓ ${n} of ${N} images are saved in ${f} (Downloads folder). You can send this file now${to ? ` to ${to}` : ''}, go on, and send a newer file later.`); }
  } catch (e) { d.textContent = say(e); }
  document.body.append(d); setTimeout(() => d.remove(), 9000);
}
const day = d => new Date(d + 'T12:00').toLocaleDateString(lang === 'en' ? 'en-GB' : 'vi-VN', { day: 'numeric', month: 'long', year: 'numeric' });

async function boot() {
  const c = (location.hash.match(/code=([\w-]+)/) || [])[1];           // personal link; the part after # is never sent to a server log
  if (c) { history.replaceState(null, '', location.pathname); try { await api('POST', '/api/login', { code: c }); } catch (e) { return login(say(e)); } }
  try { me = await api('GET', '/api/me'); } catch (e) { return e.status === 401 ? login() : login(say(e)); }
  const want = +(location.hash.match(/s=(\d+)/) || [])[1];
  if (want && me.studies.some(s => s.id === want)) { history.replaceState(null, '', location.pathname); return open(want); }
  home();
}

/* the switch EN | VI. Until somebody has chosen, the language of the study counts */
const setLang = g => { lang = document.documentElement.lang = g; };
setLang(store.get('dc-lang') || (window.STUDY ? window.STUDY.intro.lang : lang));
const langBtn = () => `<span class="langs" role="group" aria-label="Language / Ngôn ngữ">${[['en', 'English'], ['vi', 'Tiếng Việt']].map(([g, x]) => `<button class="sm" data-lang="${g}" lang="${g}" title="${x}" aria-label="${x}" aria-pressed="${lang === g}">${g.toUpperCase()}</button>`).join('')}</span>`;
const langRow = () => `<div class="langrow">${langBtn()}</div>`;
function bindLang(again) { $$('[data-lang]').forEach(b => b.onclick = () => { if (lang === b.dataset.lang) return; store.set('dc-lang', b.dataset.lang); setLang(b.dataset.lang); again(); const x = $(`[data-lang="${lang}"]`); if (x) x.focus({ preventScroll: true }); }); }
const words = () => st.words[lang];                         // the texts of the study in the language of the moment

function login(err = '') {
  const demo = window.STUDY && window.STUDY.demo;
  show(`<div class="narrow"><div class="row between" style="margin:6vh 0 22px"><div><h1 style="margin:0">QuEST</h1><span class="mut">${L('Trả lời câu hỏi về ảnh y khoa', 'Questions about medical images')}</span></div>${langBtn()}</div>
   ${demo ? `<div class="note">${L('Đây là bản demo. Không có gì được gửi đi: câu trả lời chỉ nằm trong trình duyệt của bạn.', 'This is a demo. Nothing is sent: your answers stay in your browser.')}</div>` : `<p>${L('Nhập mã cá nhân mà nhóm nghiên cứu đã gửi cho bạn.', 'Enter the personal code that the study team sent you.')}</p>`}
   <form id="f"><label class="f">${L('Mã của bạn', 'Your code')}<input type="text" id="code" autocomplete="off" autocapitalize="characters" spellcheck="false" placeholder="S01-XXXXXXXX" value="${esc(demo || '')}" required></label>
   <p class="err" role="alert" style="min-height:24px;margin:8px 0">${esc(err)}</p><button class="go">${demo ? L('Thử ngay', 'Try it') : L('Vào', 'Continue')}</button></form>${demo ? `<p style="margin-top:28px"><a href="admin.html">${L('Xem trang của nhóm nghiên cứu (dữ liệu mô phỏng)', 'See the study team’s page (simulated data)')}</a></p>` : ''}</div>`);
  $('#code').focus(); bindLang(() => { const c = $('#code').value; login(); $('#code').value = c; });
  $('#f').onsubmit = async e => { e.preventDefault(); try { await api('POST', '/api/login', { code: $('#code').value }); boot(); } catch (x) { $('.err').textContent = say(x); } };
}

function home() {
  const c = me.studies.map(s => `<div class="card"><div class="row between"><div><h2 style="margin:0">${esc(s.name)}</h2><span class="mut sm">${s.finished ? L('Đã xong', 'Finished') : s.status !== 'open' && s.status !== 'draft' ? L('Đang tạm dừng', 'Paused') : s.total ? L(`Đã làm ${s.done} / ${s.total} ảnh`, `${s.done} of ${s.total} images done`) : L('Chưa bắt đầu', 'Not started') + (s.images ? ` · ${L(`${s.images} ảnh, khoảng ${s.minutes} phút`, `${s.images} images, about ${s.minutes} minutes`)}` : '')}${s.due && !s.finished ? ` · ${L('hạn', 'please finish by')} ${day(s.due)}` : ''}</span></div>
    ${s.finished || (s.status !== 'open' && s.status !== 'draft') ? '' : `<button class="go" data-s="${s.id}">${s.done ? L('Làm tiếp', 'Continue') : L('Bắt đầu', 'Start')}</button>`}</div>${s.total && !s.finished ? `<div class="bar" style="margin-top:12px"><i style="width:${100 * s.done / s.total}%"></i></div>` : ''}</div>`).join('');
  const fin = window.OFFLINE && me.studies.some(s => s.finished);
  show(`<div class="narrow"><div class="row between"><div><h1>${L('Việc của bạn', 'Your tasks')}</h1><p class="mut">${esc(me.name || me.code)}</p></div><span class="row">${langBtn()}<button id="out" class="sm">${L('Thoát', 'Log out')}</button></span></div>
   ${c || `<p>${L('Bạn chưa được giao việc nào. Nhóm nghiên cứu sẽ báo khi có.', 'You have no tasks yet. The study team will let you know.')}</p>`}
   ${window.OFFLINE && me.studies.some(s => s.done) ? `<div class="note ${fin ? '' : 'warn'}"><p>${fin ? sendText() : L('Câu trả lời đang được lưu trong trình duyệt này. Hãy làm tiếp trên cùng máy và cùng trình duyệt; có thể tải file CSV và gửi cho nhóm nghiên cứu bất cứ lúc nào, kể cả khi chưa làm xong.', 'Your answers are kept in this browser. Please continue on the same computer and browser, and you can download the CSV file and send it to the study team at any time, also before you finish.')}</p>${newer()}<p class="row" style="margin:0">${saveBtn()}${window.STUDY.demo ? ` <button id="reset">${L('Làm lại từ đầu', 'Start over')}</button>` : ''}</p></div>` : ''}
   ${window.OFFLINE && !window.STUDY.demo ? `<p class="sm"><button id="load" class="quiet sm">${L('Đã làm ở máy khác? Mở file CSV để làm tiếp', 'Worked on another computer? Open your CSV file to go on')}</button></p><p class="err" id="le" role="alert"></p>` : ''}</div>`);
  if ($('#load')) $('#load').onclick = () => { const i = document.createElement('input'); i.type = 'file'; i.accept = '.csv,text/csv'; i.onchange = async () => { try { await window.OFFLINE.open(i.files[0]); boot(); } catch (e) { $('#le').textContent = say(e.status === undefined ? new ApiError('not_an_answer_file', 400) : e); } }; i.click(); };
  bindLang(home); bindSave();
  if ($('#reset')) $('#reset').onclick = () => { window.OFFLINE.reset(); boot(); };
  $$('[data-s]').forEach(b => b.onclick = () => open(+b.dataset.s));
  $('#out').onclick = async () => { await api('POST', '/api/me/logout'); boot(); };
}
const newer = () => { const n = window.OFFLINE.unsaved(); return n ? `<p class="sm" id="newer">${L(`${n} ảnh chưa có trong file CSV nào bạn đã tải.`, `${n} images are not in any CSV file you downloaded yet.`)}</p>` : ''; };
const sendText = () => window.STUDY.demo ? L('Bản demo: file kết quả chỉ để bạn xem.', 'Demo: the file is only for you to look at.')
  : L('Bước cuối: tải câu trả lời (file CSV) và gửi cho nhóm nghiên cứu', 'Last step: download your answers (a CSV file) and send the file to the study team') + ((window.STUDY.intro.return_to) ? `: <b>${esc(window.STUDY.intro.return_to)}</b>` : '.');

async function open(id) {
  try { st = await api('GET', `/api/me/studies/${id}`); } catch (e) { return fail(e, () => open(id)); }
  if (!store.get('dc-lang')) setLang(st.lang);
  if (st.started) return next();
  consent();
}
function consent() {
  const list = words().info.split('\n').filter(x => x.trim());
  show(`<div class="narrow">${langRow()}<h1>${esc(st.name)}</h1><p>${esc(list[0])}</p><ul>${list.slice(1).map(x => `<li>${esc(x)}</li>`).join('')}</ul>
   <p class="mut">${st.kind === 'entry' ? L(`Trước hết là phần hướng dẫn, sau đó là entry test gồm ${st.images} ảnh.`, `First the instructions, then the entry test with ${st.images} images.`) : L(`Trước hết là phần hướng dẫn, sau đó tối đa ${st.images} ảnh.`, `First the instructions, then up to ${st.images} images.`)} ${L(`Khoảng ${st.minutes} phút, có thể tạm dừng bất cứ lúc nào.`, `About ${st.minutes} minutes; you can pause at any time.`)}${st.due ? ` ${L('Hạn', 'Please finish by')}: ${day(st.due)}.` : ''}</p>
   <p class="mut phone">${L('Ảnh xem trên máy tính sẽ rõ hơn điện thoại.', 'The images are easier to judge on a computer than on a phone.')}</p>
   <label class="c"><input type="checkbox" id="ok"><span>${L('Tôi đã đọc thông tin về nghiên cứu và đồng ý tham gia.', 'I have read the study information and I agree to take part.')}</span></label>
   <p style="margin-top:18px"><button class="go" id="g" disabled>${L('Tiếp tục', 'Continue')}</button> <button id="b">${L('Quay lại', 'Back')}</button></p></div>`);
  $('#ok').onchange = e => { $('#g').disabled = !e.target.checked; };
  $('#g').onclick = () => { st.read = lang; learn(+store.get(PAGE()) || 0); }; $('#b').onclick = back; bindLang(consent);          // another language is another text: agree to that one
}
const back = () => boot();

/* what the dataset knows about the person, as a plain label below the images; nothing known: no label */
const SITE = { 'head, neck or face': 'đầu, cổ hoặc mặt', trunk: 'thân mình', hand: 'bàn tay', foot: 'bàn chân', 'upper extremity': 'chi trên', 'lower extremity': 'chi dưới', genital: 'vùng sinh dục' };
const card = info => {
  const x = info ? [[L('Tuổi', 'Age'), info.age], [L('Giới tính', 'Sex'), info.sex && L({ male: 'nam', female: 'nữ' }[info.sex] || info.sex, info.sex)], [L('Vị trí trên cơ thể', 'Body site'), info.site && L(SITE[info.site] || info.site, info.site)]].filter(([, v]) => v !== undefined && v !== '') : [];
  return x.length ? `<div class="label"><b>${L('Thông tin', 'Information')}</b>${x.map(([k, v]) => `<div>${k}: ${esc(v)}</div>`).join('')}</div>` : '';
};
const shots = pub => st.views.map(v => ({ src: imgURL(pub, v.key, 'l'), cap: v[lang] }));
/* The instructions: the images, the questions, one page per type, then a check that everything was read. Only that last page opens the test.
   This is a document, not a test: nothing is asked and nothing is scored. `again` = opened from the last page, to read it once more. */
const TYPE0 = 2;                                                           // the first page about a type
const title = i => i === 0 ? L('Các ảnh', 'The images') : i === 1 ? L('Các câu hỏi', 'The questions') : words().text[st.order[i - TYPE0]][0];
function aboutPage() {
  return `${words().about.map(x => `<p>${esc(x)}</p>`).join('')}<p>${L(`Mỗi ảnh thuộc một trong ${st.order.length} loại:`, `Every case is one of these ${st.order.length} types:`)}</p><ul>${st.order.map(k => `<li>${esc(words().text[k][0])}</li>`).join('')}</ul><p>${L('Mỗi loại có một trang mô tả ở phần sau.', 'Each type has its own page further on.')}</p>`;
}
function questionPage() {
  const H = { exclude: L(`Chọn 1 đến ${st.exclude_max} loại mà bạn chắc chắn không phải.`, `Choose 1 to ${st.exclude_max} types that you are sure it is not.`), top2: L('Chọn đúng hai loại.', 'Choose exactly two types.'), name: L('Chọn một loại.', 'Choose one type.') }, F = st.forms;
  const mix = st.chain && st.single ? L('Có ảnh được hỏi cả ba câu theo thứ tự này; có ảnh chỉ được hỏi một câu.', 'Some images ask all three, in this order. Other images ask only one of them.') : st.chain ? L('Mỗi ảnh được hỏi cả ba câu theo thứ tự này.', 'Every image asks all three, in this order.') : F.length > 1 ? L('Mỗi ảnh chỉ được hỏi một trong các câu này.', 'Every image asks one of them.') : '';
  return `<ul class="asks">${F.map(f => `<li><b>${Q(f)}</b><br>${H[f]}</li>`).join('')}</ul>${mix ? `<p>${mix}</p>` : ''}
   ${st.chain ? `<p>${L('Khi hỏi cả ba câu: loại đã bị loại trừ thì không chọn được ở câu sau, và tên phải là một trong hai loại bạn vừa chọn.', 'When all three are asked, a type that you ruled out cannot be chosen afterwards, and the last answer must be one of the two types you chose just before.')}</p>` : ''}
   ${st.confidence ? `<p>${L('Với mỗi câu trả lời, bạn cho biết mình chắc đến mức nào là câu đó đúng:', 'For every answer you say how sure you are that it is right:')}</p><ul class="levels">${SURE(st.conf_levels).map(([x, why], i) => `<li><b>${i + 1}. ${x}</b>${why ? `: ${why}` : ''}</li>`).join('')}</ul>` : ''}
   ${st.want_test && F.includes('name') ? `<p>${L('Sau khi chọn tên, ở mục “Yêu cầu thêm xét nghiệm”, bạn cho biết có cần thêm xét nghiệm (ví dụ blood testing) để xác nhận tên đó không. Nếu có, bạn chọn trong danh sách hoặc tự điền tên xét nghiệm. Sẽ không có xét nghiệm nào được làm.', 'After naming the type, under “Request additional test”, you say whether you would need another test (for example blood testing) to confirm it. If yes, you choose the test from a list or write your own. No test will be done.')}</p>` : ''}
   <p>${L('Vị trí các loại trên màn hình được xáo trộn lại sau mỗi ảnh, nên hãy đọc tên trước khi bấm.', 'The types change places on the screen after every image, so read the name before you press.')}</p>
   <p>${L('Mỗi câu hỏi là một trang riêng; tiêu đề cho biết bạn đang ở ảnh nào, câu nào. Bạn quay lại sửa câu trước được cho đến khi bấm “Ảnh tiếp theo”.', 'Each question has its own page; the title says which image and which question you are at. You can go back to an earlier question until you press “Next image”.')}</p>
   <p>${L('Bạn sẽ không được báo đúng hay sai. Thời gian trả lời được ghi lại, nhưng không có giới hạn. Muốn nghỉ, hãy bấm “Tạm dừng”: đồng hồ sẽ dừng.', 'You will not be told whether an answer is right. Answer times are recorded, but there is no time limit. To take a break, press “Pause”: the clock stops.')}</p>`;
}
const PAGE = () => `dc-page-${me.code}-${st.id}`;           // the page of the instructions, if the tab is closed half-way
function learn(i, again) {
  const N = TYPE0 + st.order.length, k = st.order[i - TYPE0], X = k ? st.examples.filter(x => x.label === k) : [];
  if (!again) store.set(PAGE(), String(Math.min(i, N)));
  if (i >= N) return ready();
  show(`<div class="learn"><div class="top"><span class="mut sm">${L('Hướng dẫn', 'Instructions')} ${i + 1} / ${N}</span><div class="bar"><i style="width:${100 * (i + 1) / N}%"></i></div>${langBtn()}</div>
   <h1>${esc(title(i))}</h1>${i === 0 ? aboutPage() : i === 1 ? questionPage() : `${X.length ? `<p class="mut sm" style="margin-bottom:6px">${L('Một ca ví dụ (bấm vào ảnh để phóng to)', 'An example (click a photo to enlarge it)')}</p>` : ''}<div class="thumbs">${X.map(x => st.views.map((v, j) => `<button data-ex="${x.pub}" data-j="${j}" aria-label="${L('Phóng to', 'Enlarge')}: ${esc(v[lang])}"><img src="${imgURL(x.pub, v.key, 'm')}" alt=""></button>`).join('')).join('')}</div><div class="about"><div><h2>${L('Mô tả', 'Description')}</h2><p>${esc(words().text[k][1])}</p></div>${X.length === 1 ? card(X[0].info) : ''}</div>`}
   <div class="row"><button class="go" id="g">${again ? L('Xong', 'Done') : L('Tiếp', 'Next')}</button>${i && !again ? `<button id="b">${L('Quay lại', 'Back')}</button>` : ''}</div></div>`);
  $$('[data-ex]').forEach(b => b.onclick = () => { const x = X.find(e => e.pub === b.dataset.ex); viewer(shots(x.pub), +b.dataset.j); });
  bindLang(() => learn(i, again));
  if ($('#b')) $('#b').onclick = () => learn(i - 1);
  $('#g').onclick = () => again ? ready() : learn(i + 1);
}
function ready(ticked) {
  const N = TYPE0 + st.order.length, test = st.kind === 'entry';
  show(`<div class="narrow" id="ready">${langRow()}<h1>${L('Bạn đã đọc hết hướng dẫn chưa?', 'Have you read all the instructions?')}</h1><p>${L('Bấm vào một trang để đọc lại. Khi đã bắt đầu thì không xem lại được các trang này.', 'Open a page to read it again. Once you start, you cannot come back to these pages.')}</p>
   <div class="opts">${Array.from({ length: N }, (_, i) => `<button data-p="${i}"><span class="ok">✓</span><span>${esc(title(i))}</span></button>`).join('')}</div>
   <label class="c"><input type="checkbox" id="read" ${ticked === true ? 'checked' : ''}><span>${L('Tôi đã đọc và hiểu toàn bộ hướng dẫn.', 'I have read and understood all the instructions.')}</span></label>
   <p style="margin-top:18px"><button class="go" id="g" ${ticked === true ? '' : 'disabled'}>${test ? L('Bắt đầu entry test', 'Start the entry test') : L('Bắt đầu', 'Start')}</button></p></div>`);
  $$('[data-p]').forEach(b => b.onclick = () => learn(+b.dataset.p, true));
  bindLang(() => ready($('#read').checked));
  $('#read').onchange = e => { $('#g').disabled = !e.target.checked; };
  $('#g').onclick = async () => { $('#g').disabled = true; try { await api('POST', `/api/me/studies/${st.id}/start`, { agree: true, lang: st.read || lang }); st.started = true; next(); } catch (e) { fail(e, ready); } };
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
  const forms = t.form === 'chain' ? ['exclude', 'top2', 'name'] : [t.form], K = t.order || st.order, KEY = keep(t), N = forms.length, touch = matchMedia('(hover: none)').matches;
  let was = null; try { was = JSON.parse(store.get(KEY) || 'null'); } catch (e) { /* unreadable: start the image again */ }
  if (was && was.v !== 3) was = null;                                    // begun on an older version of the page
  /* W: everything about this image. It is written to the browser after every click, so a closed tab, a crash or a pause loses nothing.
     a: one entry per question. ms: time while the image was on screen, added up over pauses and coming back; pend: time since the last click, not given to a question yet */
  const p = t.prior || {}, W = { v: 3, step: 0, a: forms.map((_, j) => ({ picks: [], conf: null, ms: (p.ms || [])[j] || 0, first: (p.first || [])[j] ?? null })), want: null, tests: [], other: '', tms: p.tms || 0, pend: 0, last: 0, at: 'p0', hid: p.hid || 0, redo: p.redo || 0, br: p.br || 0, paused: p.paused || 0, zoom: !!p.zoom, problem: '', note: '', langs: [], ...(was || {}) };
  if (was) W.br++;
  let on = null, h0 = null, loaded = false, locked = false, sent = false, dead = false;                 // on: the clock runs since
  const tick = () => { if (on !== null) { const x = performance.now(); W.pend += x - on; on = x; } };
  const keepW = () => { if (loaded && !locked && !sent) { tick(); store.set(KEY, JSON.stringify(W)); } };
  show(`<div class="top"><h1 id="where"><span></span> <b></b></h1><div class="bar"><i style="width:${100 * (t.pos - 1) / t.total}%"></i></div>${langBtn()}${window.OFFLINE ? '<button id="save" class="sm"></button>' : ''}<button id="rest" class="sm"></button></div>
   <div class="task"><div class="left"><div class="pics">${st.views.map((v, j) => `<figure><button data-z="${j}"><img src="${imgURL(t.pub, v.key, 'm')}" alt=""></button><figcaption></figcaption></figure>`).join('')}</div><div id="info"></div><p class="flag"><button id="bad" class="quiet sm" hidden></button></p></div><div id="side"></div></div>`);
  if (t.preload) st.views.forEach(v => { new Image().src = imgURL(t.preload, v.key, 'm'); });
  /* the words around the question; the question itself is in draw(). Switching the language touches words only: choices, clock and images stay */
  const loading = () => { $('#side').innerHTML = `<p class="mut">${L('Đang tải ảnh…', 'Loading the images…')}</p>`; }; let side = loading;             // until the images are there
  const label = () => {
    if (!W.langs.includes(lang)) W.langs.push(lang);
    $('#where span').textContent = `${L('Ảnh', 'Image')} ${t.pos} / ${t.total}`; $('#rest').textContent = `❚❚ ${L('Tạm dừng', 'Pause')}`; $('#info').innerHTML = card(t.info); if ($('#save')) $('#save').textContent = `⤓ ${L('Lưu file CSV', 'Save CSV')}`;
    st.views.forEach((v, j) => { const b = $(`[data-z="${j}"]`); b.setAttribute('aria-label', L('Phóng to', 'Enlarge')); $('img', b).alt = v[lang]; b.nextElementSibling.innerHTML = `${esc(v[lang])} · <span>${touch ? L('chạm để phóng to', 'tap to enlarge') : L('bấm để phóng to', 'click to enlarge')}</span>`; });
    $$('[data-lang]').forEach(b => b.setAttribute('aria-pressed', b.dataset.lang === lang));
  };
  bindLang(() => { label(); if (loaded) { keepW(); if (!locked) draw(); } else side(); });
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
  $$('[data-z]').forEach(b => b.onclick = () => { W.zoom = true; viewer(shots(t.pub), +b.dataset.z); });
  const prevImage = () => { if (!locked && confirm(L('Mở lại ảnh trước để trả lời lại? Câu trả lời cũ vẫn được ghi lại.', 'Open the previous image and answer it again? The earlier answer stays on record.'))) undo(); };

  /* pause: the images are covered and the clock stands still; the image goes on exactly where it was */
  if ($('#save')) $('#save').onclick = () => { if (!locked) { keepW(); saveNow(t.pos - 1, t.total); } };
  $('#rest').onclick = () => {
    if (locked) return;
    keepW(); on = null; const p0 = performance.now(), d = document.createElement('dialog'); d.className = 'pause'; d.id = 'paused';
    d.innerHTML = `<div class="narrow"><h1>${L('Đang tạm dừng', 'Paused')}</h1><p>${window.OFFLINE ? L('Mọi thứ bạn đã làm được lưu trong trình duyệt này. Bạn có thể đóng trang và quay lại sau bằng cùng đường link, trên cùng máy và cùng trình duyệt.', 'Everything you did is saved in this browser. You can close the page and come back later with the same link, on the same computer and browser.') : L('Mọi thứ bạn đã làm được lưu. Bạn có thể đóng trang và quay lại sau.', 'Everything you did is saved. You can close the page and come back later.')}</p><p class="mut">${L(`Bạn đang ở ảnh ${t.pos} / ${t.total}. Đồng hồ đang dừng.`, `You are at image ${t.pos} of ${t.total}. The clock is stopped.`)}</p>${window.OFFLINE ? newer() : ''}<p class="row"><button class="go" id="res">${L('Làm tiếp', 'Continue')}</button>${saveBtn()}<button id="lv">${L('Về danh sách', 'Back to my tasks')}</button></p></div>`;
    document.body.append(d); bindSave();
    d.addEventListener('close', () => { d.remove(); if (dead) return; W.paused += performance.now() - p0; W.br++; if (loaded) { if (document.hidden) h0 = performance.now(); else { h0 = null; on = performance.now(); } } keepW(); });
    $('#res', d).onclick = () => d.close(); $('#lv', d).onclick = back;
    d.showModal(); $('#res', d).focus();
  };

  /* One window per question: its choices, how sure and, for the name, the request for another test. W.step is the question on screen.
     The title says which image and which question. People can go back to an earlier question of the same image until “Next image”.
     Time: the time before a click belongs to the question that the click answers. */
  const done1 = j => { const a = W.a[j], n = a.picks.length; return (forms[j] === 'name' ? n === 1 : forms[j] === 'top2' ? n === 2 : n >= 1) && (!st.confidence || a.conf !== null); };
  const full = j => { const n = W.a[j].picks.length; return forms[j] === 'name' ? n === 1 : forms[j] === 'top2' ? n === 2 : n >= 1; };
  const open1 = j => j === 0 || (done1(j - 1) && open1(j - 1));
  const can = (j, k) => forms.slice(0, j).every((f, i) => f === 'exclude' ? !W.a[i].picks.includes(k) : f === 'top2' ? W.a[i].picks.includes(k) : true);
  const asksTest = st.want_test && forms.includes('name'), named = () => W.tests.length > 0 || !!W.other.trim();
  const tested = () => !asksTest || W.want === false || (W.want === true && named());
  const here1 = () => done1(W.step) && (forms[W.step] !== 'name' || tested());                       // this window is complete
  const all = () => forms.every((_, j) => done1(j)) && tested();
  const spend = where => { tick(); if (where === 't') W.tms += W.pend; else W.a[where].ms += W.pend; W.pend = 0; W.last = where; };
  let LV = [];                                                         // the levels, in the language of the moment
  const kbd = (here, i) => !touch && i < 9 ? `<kbd aria-hidden="true" class="${here ? '' : 'off'}">${i + 1}</kbd>` : '';              // the box keeps its place, so nothing moves under the pointer
  const sureQ = f => ({ exclude: L('Bạn chắc đến mức nào là không phải các loại này?', 'How sure are you that it is none of these?'), top2: L('Bạn chắc đến mức nào là một trong hai loại này?', 'How sure are you that it is one of these two?'), name: L('Bạn chắc đến mức nào về tên này?', 'How sure are you that it is this type?') }[f]);
  /* where the number keys go in this window: p0 = choices of the first question, c0 = its confidence, w = another test yes or no, t = which test, e = everything is done */
  const stops = () => [`p${W.step}`, ...(st.confidence ? [`c${W.step}`] : []), ...(asksTest && forms[W.step] === 'name' ? ['w', ...(W.want ? ['t'] : [])] : []), 'e'];
  /* what is still missing in this window, next to the button that waits for it */
  const missing = () => {
    const f = forms[W.step], a = W.a[W.step], n = a.picks.length;
    if (!full(W.step)) return f === 'exclude' ? L(`Chọn 1 đến ${st.exclude_max} loại.`, `Choose 1 to ${st.exclude_max} types.`) : f === 'top2' ? n ? L('Chọn thêm một loại nữa.', 'Choose one more type.') : L('Chọn hai loại.', 'Choose two types.') : L('Chọn một loại.', 'Choose one type.');
    if (!done1(W.step)) return L('Cho biết bạn chắc đến mức nào.', 'Say how sure you are.');
    if (f === 'name' && !tested()) return W.want === null ? L('Có cần thêm xét nghiệm không?', 'Is another test needed?') : L('Chọn hoặc ghi tên xét nghiệm.', 'Choose or write the test.');
    return '';
  };
  const go1 = d => { const x = stops(); W.at = x[Math.max(0, Math.min(x.length - 1, x.indexOf(W.at) + d))]; };
  const turn = d => { spend(W.last); W.step += d; W.last = W.step; W.at = `p${W.step}`; keepW(); draw(); scrollTo(0, 0); };
  const onward = () => { if (locked || !loaded || !here1()) return; if (W.step < N - 1) turn(1); else submit(); };

  function draw() {
    if (dead) return;
    LV = SURE(st.conf_levels);
    if (locked) { $$('#side .ask').forEach(x => { x.inert = true; }); $('#er') && ($('#er').textContent = ''); if (!$('#end')) $('#side').innerHTML = '<div id="end"></div>'; $('#end').innerHTML = `<p class="mut" role="status">${L('Đang lưu…', 'Saving…')}</p>`; return; }          // the question stays where it is
    $('#where b').textContent = `· ${L('Câu', 'Question')} ${W.step + 1} / ${N}`; $('.top .bar i').style.width = `${100 * (t.pos - 1 + W.step / N) / t.total}%`;
    const was = document.activeElement && document.activeElement.dataset && document.activeElement.dataset.id;
    // another test is about the name only, so it is asked inside that question
    const ready1 = forms.every((_, j) => done1(j));
    const test = !asksTest ? '' : `<div class="sub ${ready1 ? '' : 'shut'}" id="test"><div class="yn"><h2>${L('Yêu cầu thêm xét nghiệm (nếu cần)', 'Request additional test (if needed)')}</h2>
       <div class="opts two">${[[false, L('Không', 'No')], [true, L('Có', 'Yes')]].map(([v, x], i) => `<button data-id="w${i}" data-w="${+v}" class="${W.want === v ? 'on' : ''}" aria-pressed="${W.want === v}" ${ready1 ? '' : 'disabled'}>${kbd(W.at === 'w', i)}<span>${x}</span></button>`).join('')}</div></div>
       ${W.want ? `<p class="sureq">${L('Xét nghiệm nào? Chọn một hoặc nhiều mục, hoặc tự điền.', 'Which test? Choose one or more, or write your own.')}</p><div class="opts tests">${st.tests.map((x, i) => `<button data-id="t${i}" data-t="${x}" class="${W.tests.includes(x) ? 'on' : ''}" aria-pressed="${W.tests.includes(x)}">${kbd(W.at === 't', i)}<span>${esc(words().tests[x])}</span></button>`).join('')}</div>
       <label class="f sm">${L('Xét nghiệm khác (tự điền)', 'Other test (write it here)')}<input type="text" id="other" data-id="other" maxlength="200" autocomplete="off" placeholder="${L('ví dụ: blood testing', 'e.g. blood testing')}" value="${esc(W.other)}"></label>` : ''}</div>`;
    const part = (f, j) => {
      const a = W.a[j], ok = open1(j), here = W.at === `p${j}`, sure = W.at === `c${j}`, lock = ok && full(j);
      return `<section class="ask f-${f} ${ok ? '' : 'shut'} ${done1(j) && ok && (f !== 'name' || tested()) ? 'ok1' : ''}" data-j="${j}"><h2>${Q(f)}${f === 'exclude' ? ` <span class="mut">${L(`(1 đến ${st.exclude_max} loại)`, `(1 to ${st.exclude_max})`)}</span>` : ''}</h2>
       <div class="opts two">${K.map((k, i) => `<button data-id="${j}-${k}" data-k="${k}" class="${a.picks.includes(k) ? f === 'exclude' ? 'x' : 'on' : ''}" aria-pressed="${a.picks.includes(k)}" ${ok && can(j, k) ? '' : 'disabled'}>${kbd(here, i)}<span>${esc(words().text[k][0])}</span></button>`).join('')}</div>
       ${st.confidence ? `<p class="sureq ${lock ? '' : 'mut'}">${sureQ(f)}</p><div class="scale n${LV.length}" role="group" aria-label="${sureQ(f)}">${LV.map(([x, why], i) => `<button data-id="${j}c${i}" data-c="${i + 1}" title="${esc(why || '')}" class="${a.conf === i + 1 ? 'on' : ''}" aria-pressed="${a.conf === i + 1}" ${lock ? '' : 'disabled'}><b class="${sure && !touch ? 'num' : ''}">${i + 1}</b><span>${x.replace(' sure', '')}</span></button>`).join('')}</div><p class="why">${a.conf && LV[a.conf - 1][1] || ''}</p>` : ''}${f === 'name' ? test : ''}</section>`;
    };
    $('#side').innerHTML = `${part(forms[W.step], W.step)}<div id="end"><div class="nav">${W.step ? `<button id="backq">← ${L('Câu trước', 'Previous question')}</button>` : t.can_undo ? `<button id="prev">← ${L('Ảnh trước', 'Previous image')}</button>` : ''}<button class="go" id="go" ${here1() ? '' : 'disabled'}>${W.step < N - 1 ? L('Câu tiếp theo', 'Next question') : t.pos === t.total ? L('Hoàn thành', 'Finish') : L('Ảnh tiếp theo', 'Next image')}</button></div><p class="need" id="need">${missing()}</p></div><p class="err" role="alert" id="er"></p>${touch ? '' : `<p class="keys mut">${L('Phím: số để chọn · Enter: tiếp · Backspace: về mục trước', 'Keys: number to choose · Enter: next · Backspace: one part back')}</p>`}`;
    $$('.ask[data-j]').forEach(x => { const j = +x.dataset.j; $$('[data-k]', x).forEach(b => b.onclick = () => press(j, b.dataset.k)); $$('[data-c]', x).forEach(b => b.onclick = () => { spend(j); W.a[j].conf = +b.dataset.c; W.at = `c${j}`; go1(1); keepW(); draw(); }); });
    $$('[data-w]').forEach(b => b.onclick = () => { spend('t'); W.want = b.dataset.w === '1'; if (!W.want) { W.tests = []; W.other = ''; } W.at = 'w'; go1(1); keepW(); draw(); if (W.want) $('#end').scrollIntoView({ block: 'nearest' }); });
    $$('[data-t]').forEach(b => b.onclick = () => {
      const k = b.dataset.t, had = W.tests.includes(k); spend('t');                                      // "I do not know which" stands alone
      W.tests = had ? W.tests.filter(x => x !== k) : k === 'unsure' ? [k] : [...W.tests.filter(x => x !== 'unsure'), k]; W.at = 't'; keepW(); draw();
    });
    if ($('#other')) $('#other').oninput = e => { spend('t'); W.other = e.target.value; keepW(); $('#go').disabled = !here1(); $('#need').textContent = missing(); };
    $('#go').onclick = onward; if ($('#backq')) $('#backq').onclick = () => turn(-1); if ($('#prev')) $('#prev').onclick = prevImage;
    const bad = $('#bad'); bad.hidden = false; bad.onclick = () => { if (!locked) report(); }; bad.textContent = `⚑ ${W.problem ? L('Đã báo ảnh có vấn đề (sửa)', 'Problem reported (change)') : L('Ảnh có vấn đề?', 'Problem with this image?')}`;
    const same = was && $$('[data-id]').find(x => x.dataset.id === was); if (same && !same.disabled) same.focus({ preventScroll: true });
  }
  function press(j, k) {
    if (locked || !loaded || !open1(j) || !can(j, k)) return;
    const a = W.a[j], q = forms[j], i = a.picks.indexOf(k), max = { name: 1, top2: 2, exclude: st.exclude_max }[q];
    spend(j); if (a.first === null) a.first = Math.round(a.ms);
    if (i >= 0) a.picks.splice(i, 1);
    else if (a.picks.length < max) a.picks.push(k);
    else if (q === 'name') a.picks = [k];
    else { $('#er').textContent = L(`Tối đa ${max} loại. Bấm lại một loại để bỏ chọn.`, `At most ${max}. Click one again to remove it.`); keepW(); return; }
    a.conf = null;                                                          // how sure belongs to the answer as it is now
    let gone = false;
    for (let n = j + 1; n < N; n++) { const b = W.a[n], left = b.picks.filter(x => can(n, x)); if (left.length < b.picks.length) { b.picks = left; b.conf = null; gone = true; } }
    if (forms.includes('name') && !W.a[forms.indexOf('name')].picks.length) { W.want = null; W.tests = []; W.other = ''; }
    W.at = `p${j}`; if (q !== 'exclude' && full(j)) go1(1);
    keepW(); draw();
    if (gone) $('#er').textContent = L('Câu trả lời ở câu sau không còn khớp nên cần chọn lại.', 'Your answer to a later question no longer fits and has to be chosen again.');
  }
  function submit() {
    if (locked || !loaded || !all()) return;
    spend(W.last);
    send({ steps: forms.map((f, j) => ({ form: f, picks: [...W.a[j].picks], conf: W.a[j].conf, want_test: f === 'name' && W.want === true, tests: f === 'name' && W.want ? [...W.tests] : [], test_note: f === 'name' && W.want ? W.other.trim() : '', test_ms: f === 'name' ? Math.round(W.tms) : 0, ms: Math.round(W.a[j].ms), ms_first: W.a[j].first })) });
  }
  function send(part) {
    const last = JSON.stringify(W);                                     // if the answer cannot be stored, the image is still there afterwards
    locked = true; on = null; draw();
    const body = { hidden_ms: Math.round(W.hid), restarts: W.redo, breaks: W.br, paused_ms: Math.round(W.paused), zoomed: W.zoom, problem: W.problem, problem_note: W.note, order: K, lang: [...W.langs].sort().join('+'), ...part };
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
  document.onkeydown = e => {                                                   // a number goes to the part that shows numbers
    if (e.repeat || e.ctrlKey || e.metaKey || e.altKey || !loaded || $('dialog[open]')) return;
    const text = e.target.matches('input'), hit = b => { if (b && !b.disabled) { e.preventDefault(); b.click(); } };
    if (text && e.key !== 'Enter') return;                                  // typing the name of a test
    if (locked) return e.key === 'Enter' ? hit($('#ag')) : undefined;
    const [w, j] = W.at, box = w === 'p' || w === 'c' ? $(`.ask[data-j="${j}"]`) : $('#test');
    if (+e.key >= 1 && box) hit($$({ p: '[data-k]', c: '[data-c]', w: '[data-w]', t: '[data-t]' }[w], box)[+e.key - 1]);
    else if (e.key === 'Backspace') { e.preventDefault(); if (w === 'p' && W.step) turn(-1); else { go1(-1); draw(); } }
    else if (e.key === 'Enter' && (text || !e.target.closest('button'))) { e.preventDefault(); if (here1()) onward(); else if (w === 'p' && full(+j)) { go1(1); draw(); } }
  };
  label(); side();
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
      side = () => {
      $('#side').innerHTML = `<p class="err" role="alert">${L('Ảnh chưa tải được. Những gì bạn đã làm vẫn được lưu. Kiểm tra mạng rồi thử lại.', 'The image did not load. Your work so far is saved. Check your connection and try again.')}</p><div class="row"><button class="go" id="im">${L('Tải lại ảnh', 'Load the image again')}</button>${navigator.onLine ? `<button id="skip" class="quiet">${L('Bỏ qua ảnh này', 'Skip this image')}</button>` : ''}</div>`;
      $('#im').onclick = () => { side = loading; side(); net(); };
      if ($('#skip')) $('#skip').onclick = () => { if (confirm(L('Bỏ qua ảnh này? Chỉ nên làm vậy khi đã thử tải lại mà không được.', 'Skip this image? Only do this if loading it again does not help.'))) { W.problem = 'load'; send({ steps: [], image_failed: true }); } };
      }; side();
    };
    x.addEventListener('again', again);
  });
}

/* the end of a trial run: the answers are stored at once and the admin can look at them */
async function trialDone(canUndo) {
  const draw = (x, b = '') => { show(`<div class="narrow">${langRow()}<h1>${L('Xong lượt chạy thử', 'Finished: trial run')}</h1>${x()}<p class="row">${b && b()}${canUndo ? `<button id="prev">↶ ${L('Sửa ảnh cuối', 'Change the last image')}</button>` : ''}</p></div>`); bindLang(() => draw(x, b)); bindSave(); if ($('#prev')) $('#prev').onclick = undo; };
  draw(() => `<p class="mut">${L('Đang lưu câu trả lời vào app…', 'Storing the answers in the app…')}</p>`);
  try { const to = await window.TRIAL(); draw(() => `<p>${L('Câu trả lời đã được lưu vào app, không cần tải CSV. Annotator thật sẽ thấy ở đây hai bước: tải file CSV và gửi cho bạn.', 'The answers are stored in the app; no CSV file is needed. Real annotators see two steps here: download the CSV file and send it to you.')}</p>`, () => `<a class="btn go" id="see" href="${to}">${L('Xem confusion matrix của lượt này', 'See the confusion matrix of this run')} →</a>${saveBtn()}`); }
  catch (e) { draw(() => `<p>${L('Chưa lưu được vào app. Hãy tải file CSV rồi bấm “Import file kết quả” trong app.', 'The answers could not be stored in the app. Download the CSV file and use “Import answer files” in the app.')}</p>`, saveBtn); }
}
function done(canUndo) {
  if (window.TRIAL) return trialDone(canUndo);
  const to = (window.OFFLINE && window.STUDY.intro.return_to) || '';
  show(`<div class="narrow">${langRow()}<h1>${L('Xong rồi, cảm ơn bạn!', 'Finished, thank you!')}</h1>${window.OFFLINE ? window.STUDY.demo ? `<p>${sendText()}</p><p class="row">${saveBtn()}</p>` : `<p>${L('Còn hai bước để chúng tôi nhận được câu trả lời của bạn:', 'Two steps are left before we have your answers:')}</p>
   <ol class="howto"><li><p>${L('Tải file câu trả lời.', 'Download the file with your answers.')}</p><p class="row">${saveBtn().replace('<button', '<button class="go"')}</p></li><li><p>${L('Gửi file đó cho nhóm nghiên cứu', 'Send that file to the study team')}${to ? `: <b>${esc(to)}</b>` : L(', theo cách bạn đã nhận đường link này.', ', the same way you received this link.')}</p>${/^[^@\s]+@[^@\s]+$/.test(to) ? `<p><a class="btn" href="mailto:${encodeURIComponent(to)}?subject=${encodeURIComponent(`${st.name} – ${me.code}`)}&body=${encodeURIComponent(L('Tôi gửi kèm file câu trả lời (CSV).', 'My answers (CSV file) are attached.'))}">${L('Soạn e-mail (nhớ đính kèm file)', 'Write the e-mail (remember to attach the file)')}</a></p>` : ''}</li></ol>` : `<p>${L('Tất cả câu trả lời đã được lưu. Bạn có thể đóng trang này.', 'All your answers are saved. You can close this page.')}</p>`}<p class="row">${canUndo ? `<button id="prev">↶ ${L('Sửa ảnh cuối', 'Change the last image')}</button>` : ''}<button id="b">${L('Về danh sách', 'Back to my tasks')}</button></p><p class="mut sm">${esc(st.credit)}</p></div>`);
  bindLang(() => done(canUndo)); bindSave(); $('#b').onclick = back; if ($('#prev')) $('#prev').onclick = undo;
}
function fail(e, again) {
  if (e.status === 401) return boot();
  show(`<div class="narrow">${langRow()}<h1>${L('Chưa tiếp tục được', 'Cannot continue')}</h1><p>${esc(say(e))}</p><button class="go" id="g">${L('Thử lại', 'Try again')}</button> <button id="b">${L('Về danh sách', 'Back to my tasks')}</button></div>`);
  bindLang(() => fail(e, again)); $('#g').onclick = again; $('#b').onclick = back;
}
addEventListener('hashchange', () => { if (location.hash.includes('code=')) boot(); });
boot();
})();
