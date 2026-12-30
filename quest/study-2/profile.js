/* The profile form, used on both pages. Fields follow the occupation. Same names as app/profile.py; the English value is what is stored. */
'use strict';
const PROFILE = (() => {
  const same = (...v) => v.map(x => [x, x, x]);
  const O = {
    occupation: [['student', 'Sinh viên y', 'Medical student'], ['resident', 'Bác sĩ nội trú', 'Resident'], ['doctor', 'Bác sĩ', 'Doctor'], ['other', 'Nghề khác', 'Other']],
    study_year: [...[1, 2, 3, 4, 5, 6].map(i => [String(i), `Năm ${i}`, `Year ${i}`]), ['7+', 'Năm 7 trở lên', 'Year 7 or later']],
    residency_year: [...[1, 2, 3, 4].map(i => [String(i), `Năm ${i}`, `Year ${i}`]), ['5+', 'Năm 5 trở lên', 'Year 5 or later']],
    specialty: [['dermatology', 'Da liễu', 'Dermatology'], ['pathology', 'Giải phẫu bệnh', 'Pathology'], ['radiology', 'Chẩn đoán hình ảnh', 'Radiology'], ['oncology', 'Ung bướu', 'Oncology'], ['general practice', 'Đa khoa / y học gia đình', 'General practice / family medicine'], ['internal medicine', 'Nội khoa', 'Internal medicine'], ['surgery', 'Ngoại khoa', 'Surgery'], ['paediatrics', 'Nhi khoa', 'Paediatrics'], ['obstetrics and gynaecology', 'Sản phụ khoa', 'Obstetrics and gynaecology'], ['ophthalmology', 'Nhãn khoa', 'Ophthalmology'], ['emergency medicine', 'Cấp cứu', 'Emergency medicine'], ['other', 'Chuyên ngành khác', 'Other specialty']],
    years: [['less than 1', 'Dưới 1 năm', 'Less than 1'], ['1 to 2', '1 đến 2 năm', '1 to 2'], ['3 to 5', '3 đến 5 năm', '3 to 5'], ['6 to 10', '6 đến 10 năm', '6 to 10'], ['more than 10', 'Trên 10 năm', 'More than 10']],
  };
  const NAME = {
    full_name: ['Họ và tên', 'Full name'], email: ['Email (không bắt buộc)', 'E-mail (optional)'], institution: ['Trường / bệnh viện (không bắt buộc)', 'School / hospital (optional)'], occupation: ['Nghề nghiệp', 'Occupation'],
    study_year: ['Năm học', 'Year of study'], specialty: ['Chuyên ngành', 'Specialty'], specialty_other: ['Ghi rõ chuyên ngành', 'Which specialty'], residency_year: ['Năm nội trú', 'Year of residency'], years: ['Số năm hành nghề', 'Years in practice'], job: ['Ghi rõ nghề', 'Which occupation']
  };
  const ASK = { student: ['study_year'], resident: ['specialty', 'residency_year'], doctor: ['specialty', 'years'], other: ['job'] };
  const GROUP = { student: 'S', resident: 'J', doctor: 'E' };
  const DETAIL = ['study_year', 'specialty', 'specialty_other', 'residency_year', 'years', 'job'];
  const text = (k, v) => { const o = (O[k] || []).find(x => x[0] === v); return o ? L(o[1], o[2]) : v || ''; };
  const field = (k, v, req) => {
    const t = `${L(...NAME[k])}${req ? ' *' : ''}`, r = req ? 'data-req required' : '';
    return `<label class="f" data-field="${k}">${esc(t)}${O[k] ? `<select name="${k}" ${r}><option value="">${L('Chọn', 'Choose')}</option>${O[k].map(o => `<option value="${esc(o[0])}" ${o[0] === v ? 'selected' : ''}>${esc(L(o[1], o[2]))}</option>`).join('')}</select>`
      : `<input type="${k === 'email' ? 'email' : 'text'}" name="${k}" value="${esc(v || '')}" maxlength="120" autocomplete="${{ full_name: 'name', email: 'email', institution: 'organization' }[k] || 'off'}" ${r}>`}</label>`;
  };
  return {
    GROUP, NAME, ASK, OPTIONS: O, text,
    form: (p = {}, bulk) => `<div class="grid2">${[...(bulk ? [] : ['full_name']), 'occupation', ...DETAIL].map(k => field(k, p[k], true)).join('')}${['institution', ...(bulk ? [] : ['email'])].map(k => field(k, p[k], false)).join('')}</div>`,
    wire(f, changed) {                                      // show only what the chosen occupation needs; hidden fields are neither required nor sent
      const set = () => {
        const o = f.elements.occupation.value, on = new Set(ASK[o] || []);
        if (on.has('specialty') && f.elements.specialty.value === 'other') on.add('specialty_other');
        DETAIL.forEach(k => { const w = $(`[data-field=${k}]`, f), i = f.elements[k]; w.hidden = !on.has(k); i.disabled = !on.has(k); });
      };
      f.elements.occupation.addEventListener('change', () => { set(); if (changed) changed(f.elements.occupation.value); });
      f.elements.specialty.addEventListener('change', set); set();
    },
    read: f => Object.fromEntries(Object.keys(NAME).filter(k => f.elements[k] && !f.elements[k].disabled).map(k => [k, f.elements[k].value.trim()])),
    job: b => !b || !b.occupation ? '' : [b.occupation === 'other' ? b.job : text('occupation', b.occupation), b.study_year && text('study_year', b.study_year).toLowerCase(), b.specialty && (b.specialty === 'other' ? b.specialty_other : text('specialty', b.specialty)), b.residency_year && text('residency_year', b.residency_year).toLowerCase(), b.years && text('years', b.years).toLowerCase() + (lang === 'en' ? ' years' : '')].filter(Boolean).join(', ')
  };
})();
