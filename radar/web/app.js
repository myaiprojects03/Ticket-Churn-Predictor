(() => {
  'use strict';

  // ---------------------------------------------------------------- helpers
  const $ = (sel) => document.querySelector(sel);
  const money = (n) => '$' + Math.round(Number(n) || 0).toLocaleString('en-US');
  const num1 = (n) => (Number(n) || 0).toFixed(1);
  const TIERS = ['Critical', 'Watch', 'Healthy'];
  const CAT = (c) => String(c || '').replace(/_/g, ' ');

  // Builds elements with textContent only, so ticket text can never inject markup.
  function h(tag, props, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === 'class') el.className = v;
      else if (k === 'text') el.textContent = v;
      else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? '' : v);
    }
    for (const kid of kids.flat()) {
      if (kid === null || kid === undefined || kid === false) continue;
      el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }
  const setWidth = (el, pct) => { el.style.width = Math.max(0, Math.min(100, pct)) + '%'; };
  const dateFmt = (iso) => {
    const d = new Date(iso);
    return isNaN(d) ? '' : d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });
  };
  const dateTimeFmt = (iso) => {
    const d = new Date(iso);
    return isNaN(d) ? '' : d.toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
  };

  async function api(path, opts) {
    const res = await fetch(path, opts);
    let body = null;
    try { body = await res.json(); } catch (_) { /* not JSON */ }
    if (!res.ok) throw new Error((body && body.error) || `Request failed (${res.status})`);
    return body;
  }

  // ------------------------------------------------------------------ state
  const state = {
    summary: null,
    view: null,
    tiers: new Set(),
    cluster: '',
    mrrMin: 0,
    q: '',
    sort: { key: 'default', dir: 'desc' },
    token: 0,
  };

  // ------------------------------------------------------------------ toast
  let toastTimer;
  function toast(msg) {
    const t = $('#toast');
    t.textContent = msg;
    t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.hidden = true; }, 3200);
  }

  // ------------------------------------------------------------------ modal
  let modalReturn = null;
  function openModal(nodes) {
    modalReturn = document.activeElement;
    const card = $('#modal-card');
    card.replaceChildren(...nodes);
    $('#modal').hidden = false;
    const focusable = card.querySelector('button');
    if (focusable) focusable.focus();
  }
  function closeModal() {
    $('#modal').hidden = true;
    if (modalReturn && modalReturn.focus) modalReturn.focus();
  }

  // ----------------------------------------------------------------- upload
  function pickFile() { $('#file').click(); }

  async function upload(file) {
    const ext = file.name.toLowerCase().split('.').pop();
    if (!['csv', 'xlsx'].includes(ext)) {
      openModal([h('h3', { id: 'modal-title', text: 'Unsupported file' }),
      h('p', { text: 'Please choose the weekly export from Freshdesk as a CSV or XLSX file.' }),
      h('div', { class: 'modal-actions' }, h('button', { class: 'btn btn-solid', onclick: closeModal, text: 'OK' }))]);
      return;
    }
    openModal([h('h3', { id: 'modal-title', text: 'Analysing ' + file.name }),
    h('div', { class: 'spinner', role: 'progressbar', 'aria-label': 'Analysing' }),
    h('p', {
      text: 'Cleaning the data, masking personal details, scoring accounts and grouping repeated problems. ' +
        'The first run on a computer can take a minute while the language model loads. Nothing leaves this computer.'
    })]);
    try {
      const buf = await file.arrayBuffer();
      const r = await api('/api/upload', { method: 'POST', headers: { 'X-Filename': encodeURIComponent(file.name), 'Content-Type': 'application/octet-stream' }, body: buf });
      const masked = Object.entries(r.masked || {}).map(([k, v]) => `${v} ${k}`).join(', ') || 'none found';
      const facts = h('dl', { class: 'facts' },
        h('dt', { text: 'Rows read' }), h('dd', { text: r.rows_read }),
        h('dt', { text: 'Rows loaded' }), h('dd', { text: r.rows_loaded }),
        h('dt', { text: 'Rows skipped' }), h('dd', { text: r.rows_rejected }),
        h('dt', { text: 'New / updated tickets' }), h('dd', { text: `${r.tickets_new ?? 0} / ${r.tickets_updated ?? 0}` }),
        h('dt', { text: 'Personal data masked' }), h('dd', { text: masked }),
        h('dt', { text: 'Accounts scored' }), h('dd', { text: r.accounts }));
      const extra = [];
      if (r.rejects && r.rejects.length) {
        extra.push(h('p', { text: 'Some rows were skipped (row number and reason):' }),
          h('ul', {}, r.rejects.slice(0, 8).map((x) => h('li', { text: `Row ${x.row}: ${x.reason}` }))));
      }
      (r.warnings || []).forEach((w) => extra.push(h('p', { text: w })));
      openModal([h('h3', { id: 'modal-title', text: 'Analysis complete' }), facts, ...extra,
      h('div', { class: 'modal-actions' }, h('button', { class: 'btn btn-solid', text: 'View results', onclick: async () => { closeModal(); await boot(); } }))]);
    } catch (err) {
      openModal([h('h3', { id: 'modal-title', text: 'The file could not be analysed' }),
      h('div', { class: 'err', text: err.message }),
      h('div', { class: 'modal-actions' },
        h('button', { class: 'btn btn-quiet', onclick: closeModal, text: 'Close' }),
        h('button', { class: 'btn btn-solid', text: 'Choose another file', onclick: () => { closeModal(); pickFile(); } }))]);
    }
  }

  // ------------------------------------------------------------------ empty
  function renderEmpty() {
    $('#runinfo').replaceChildren();
    $('#btn-export').setAttribute('aria-disabled', 'true');
    $('#app').replaceChildren(
      h('div', { class: 'empty' },
        h('img', { src: '/static/logo.svg', alt: '', width: 56, height: 56 }),
        h('h1', { text: 'No analysis yet' }),
        h('p', { text: 'Upload this week\u2019s Freshdesk export to see which accounts may churn and which problems are repeating.' }),
        h('ol', {}, h('li', { text: 'Export the tickets from Freshdesk as CSV or XLSX.' }),
          h('li', { text: 'Choose the file below. Personal data is masked on this computer before anything is scored.' }),
          h('li', { text: 'Review the results here, then download the weekly action pack.' })),
        h('button', { class: 'btn btn-solid', text: 'Upload weekly export', onclick: pickFile })),
      h('div', { class: 'privacy', text: 'Everything runs on this computer. No ticket text is sent to any outside service.' }));
  }

  // -------------------------------------------------------------- app shell
  function renderShell() {
    const s = state.summary;
    $('#btn-export').removeAttribute('aria-disabled');
    const run = s.run;
    $('#runinfo').replaceChildren(
      h('div', {}, 'Tickets from ', h('strong', { text: dateFmt(run.window_start) }), ' to ', h('strong', { text: dateFmt(run.window_end) })),
      h('div', { text: 'Analysed ' + dateTimeFmt(run.created_at) + (run.source_file ? ' \u00b7 ' + run.source_file : '') }));

    const t = s.tiers;
    const attention = t.Critical.mrr + t.Watch.mrr;
    const kpi = (tier, cls, label, sub) => h('button', {
      class: 'kpi ' + cls, type: 'button', 'data-tier': tier, 'aria-pressed': 'false',
      title: 'Show only ' + tier + ' accounts', onclick: () => toggleTier(tier)
    },
      h('div', { class: 'kpi-label', text: label }), h('div', { class: 'kpi-value', text: t[tier].accounts }),
      h('div', { class: 'kpi-sub', text: sub }));
    const kpis = h('section', { class: 'kpis', 'aria-label': 'Summary' },
      kpi('Critical', 'crit', 'Critical', money(t.Critical.mrr) + ' MRR'),
      kpi('Watch', 'watch', 'Watch', money(t.Watch.mrr) + ' MRR'),
      kpi('Healthy', 'ok', 'Healthy', money(t.Healthy.mrr) + ' MRR'),
      h('div', { class: 'kpi info', style: null },
        h('div', { class: 'kpi-label', text: 'MRR needing attention' }),
        h('div', { class: 'kpi-value', text: money(attention) }),
        h('div', { class: 'kpi-sub', text: `${s.totals.spikes} ticket spike${s.totals.spikes === 1 ? '' : 's'} \u00b7 ${s.totals.clusters} repeated problem${s.totals.clusters === 1 ? '' : 's'}` })));

    const chip = (tier) => h('button', {
      class: 'chip c-' + tier.toLowerCase(), type: 'button', 'aria-pressed': 'false', 'data-chip': tier,
      onclick: () => toggleTier(tier), text: tier
    });
    const clusterSel = h('select', { class: 'select', id: 'f-cluster', 'aria-label': 'Cluster theme', onchange: (e) => { state.cluster = e.target.value; refresh(); } },
      h('option', { value: '', text: 'All themes' }),
      s.cluster_options.map((c) => h('option', { value: c.cluster_id, text: `${c.cluster_id} \u00b7 ${c.label}` })));
    const out = h('output', { id: 'f-mrr-out', text: 'Any MRR' });
    const maxMrr = Math.max(100, Math.ceil(s.totals.mrr_max / 100) * 100);
    const slider = h('input', {
      type: 'range', id: 'f-mrr', min: 0, max: maxMrr, step: 100, value: 0, 'aria-label': 'Minimum MRR',
      oninput: (e) => { state.mrrMin = Number(e.target.value); out.textContent = state.mrrMin ? '\u2265 ' + money(state.mrrMin) : 'Any MRR'; debounced(); }
    });
    const search = h('input', {
      class: 'input', id: 'f-q', type: 'search', placeholder: 'Account name', 'aria-label': 'Search accounts',
      oninput: (e) => { state.q = e.target.value; debounced(); }
    });
    const filters = h('section', { class: 'filters', 'aria-label': 'Filters' },
      h('div', { class: 'field' }, h('span', { class: 'flabel', text: 'Risk tier' }), h('div', { class: 'chips' }, TIERS.map(chip))),
      h('div', { class: 'field' }, h('label', { for: 'f-cluster', text: 'Cluster theme' }), clusterSel),
      h('div', { class: 'field' }, h('label', { for: 'f-mrr', text: 'MRR impact' }), h('div', { class: 'range' }, slider, out)),
      h('div', { class: 'field' }, h('label', { for: 'f-q', text: 'Search' }), search),
      h('div', { class: 'spacer' }),
      h('button', { class: 'linkbtn', type: 'button', text: 'Reset filters', onclick: resetFilters }));

    const notes = (run.notes || []).map((n) => h('div', { class: 'note', role: 'note' }, h('div', {}, h('b', { text: 'Note: ' }), n)));
    const accountsCard = h('section', { class: 'card', 'aria-labelledby': 'acc-title' },
      h('div', { class: 'card-head' }, h('h2', { id: 'acc-title', text: 'Accounts by churn risk' }), h('span', { class: 'count', id: 'acc-count' })),
      h('div', { class: 'tablewrap', id: 'acc-table' }));
    const clustersCard = h('section', { class: 'card', 'aria-labelledby': 'cl-title' },
      h('div', { class: 'card-head' }, h('h2', { id: 'cl-title', text: 'Repeated bugs and feature gaps' }), h('span', { class: 'count', id: 'cl-count' })),
      h('div', { id: 'cl-list' }));

    $('#app').replaceChildren(...notes, kpis, filters, h('div', { class: 'grid' }, accountsCard, clustersCard),
      h('div', { class: 'privacy', text: 'Scores are an early-warning signal for the CS team to review, not a prediction of who will cancel. Everything runs locally.' }));
  }

  // ---------------------------------------------------------------- filters
  let timer;
  function debounced() { clearTimeout(timer); timer = setTimeout(refresh, 220); }
  function toggleTier(tier) {
    state.tiers.has(tier) ? state.tiers.delete(tier) : state.tiers.add(tier);
    refresh();
  }
  function resetFilters() {
    state.tiers.clear(); state.cluster = ''; state.mrrMin = 0; state.q = '';
    $('#f-cluster').value = ''; $('#f-mrr').value = 0; $('#f-mrr-out').textContent = 'Any MRR'; $('#f-q').value = '';
    refresh();
  }
  function syncControls() {
    document.querySelectorAll('[data-chip]').forEach((el) => el.setAttribute('aria-pressed', String(state.tiers.has(el.dataset.chip))));
    document.querySelectorAll('.kpi[data-tier]').forEach((el) => {
      const on = state.tiers.has(el.dataset.tier);
      el.setAttribute('aria-pressed', String(on));
      el.classList.toggle('active', on);
    });
    const sel = $('#f-cluster');
    if (sel && sel.value !== state.cluster) sel.value = state.cluster;
  }

  async function refresh() {
    const token = ++state.token;
    const p = new URLSearchParams();
    if (state.tiers.size) p.set('tier', [...state.tiers].join(','));
    if (state.cluster) p.set('cluster', state.cluster);
    if (state.mrrMin) p.set('mrr_min', state.mrrMin);
    if (state.q.trim()) p.set('q', state.q.trim());
    syncControls();
    try {
      const v = await api('/api/view?' + p.toString());
      if (token !== state.token) return;   // a newer request superseded this one
      state.view = v;
      renderTable();
      renderClusters();
    } catch (err) {
      $('#acc-table').replaceChildren(h('div', { class: 'empty-rows', text: err.message }));
    }
  }

  // ------------------------------------------------------------ accounts table
  const COLS = [
    { key: 'account_name', label: 'Account' },
    { key: 'tier', label: 'Risk tier' },
    { key: 'score', label: 'Score', num: true },
    { key: 'mrr', label: 'MRR', num: true },
    { key: 'tickets_14d', label: 'Tickets (14d)', num: true },
    { key: 'velocity_ratio', label: 'Velocity', num: true },
    { key: 'score_change', label: 'vs last run', num: true },
  ];
  function sortedAccounts() {
    const rows = [...state.view.accounts];
    const { key, dir } = state.sort;
    if (key === 'default') return rows;
    const m = dir === 'asc' ? 1 : -1;
    const tierRank = { Critical: 0, Watch: 1, Healthy: 2 };
    rows.sort((a, b) => {
      let x = a[key], y = b[key];
      if (key === 'tier') { x = tierRank[x]; y = tierRank[y]; }
      if (x === null || x === undefined) return 1;
      if (y === null || y === undefined) return -1;
      if (typeof x === 'string') return m * x.localeCompare(y);
      return m * (x - y);
    });
    return rows;
  }
  function setSort(key) {
    const s = state.sort;
    if (s.key === key) s.dir = s.dir === 'asc' ? 'desc' : 'asc';
    else { s.key = key; s.dir = key === 'account_name' || key === 'tier' ? 'asc' : 'desc'; }
    renderTable();
  }
  function changeCell(a) {
    if (a.score_change === null || a.score_change === undefined) return h('span', { class: 'delta flat', text: '\u2014' });
    const d = Number(a.score_change);
    if (Math.abs(d) < 0.05) return h('span', { class: 'delta flat', text: 'no change' });
    return h('span', {
      class: 'delta ' + (d > 0 ? 'up' : 'down'), title: d > 0 ? 'Risk rose since the last run' : 'Risk fell since the last run',
      text: (d > 0 ? '\u25B2 +' : '\u25BC ') + num1(d)
    });
  }
  function renderTable() {
    const v = state.view;
    $('#acc-count').textContent = `Showing ${v.shown} of ${v.total}`;
    const holder = $('#acc-table');
    if (!v.accounts.length) {
      holder.replaceChildren(h('div', { class: 'empty-rows' }, 'No accounts match these filters. ',
        h('button', { class: 'linkbtn', type: 'button', text: 'Reset filters', onclick: resetFilters })));
      return;
    }
    const head = h('tr', {}, COLS.map((c) => {
      const active = state.sort.key === c.key;
      return h('th', { class: c.num ? 'num' : '', scope: 'col', 'aria-sort': active ? (state.sort.dir === 'asc' ? 'ascending' : 'descending') : 'none' },
        h('button', { type: 'button', onclick: () => setSort(c.key) }, c.label,
          h('span', { class: 'arrow', 'aria-hidden': 'true', text: active ? (state.sort.dir === 'asc' ? '\u25B2' : '\u25BC') : '' })));
    }));
    const body = sortedAccounts().map((a) => {
      const open = () => openAccount(a.account_name);
      const tier = a.tier.toLowerCase();
      const bar = h('i', { class: tier });
      setWidth(bar, a.score);
      return h('tr', {
        tabindex: 0, role: 'button', 'aria-label': `${a.account_name}, ${a.tier}, score ${num1(a.score)}. Open details`,
        onclick: open, onkeydown: (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); } }
      },
        h('td', {}, h('div', { class: 'acct-name' }, a.account_name,
          a.spike ? h('span', { class: 'tag-spike', title: 'Ticket volume spike', text: a.override_applied ? 'SPIKE \u00b7 OVERRIDE' : 'SPIKE' }) : null),
          h('div', { class: 'acct-reason', text: a.reason })),
        h('td', {}, h('span', { class: 'pill ' + tier, text: a.tier })),
        h('td', { class: 'num' }, h('div', { class: 'score' }, h('b', { text: num1(a.score) }), h('div', { class: 'bar' }, bar))),
        h('td', { class: 'num mono', text: money(a.mrr) }),
        h('td', { class: 'num mono', text: a.tickets_14d }),
        h('td', { class: 'num mono', text: num1(a.velocity_ratio) + '\u00d7' }),
        h('td', { class: 'num' }, changeCell(a)));
    });
    holder.replaceChildren(h('table', {}, h('thead', {}, head), h('tbody', {}, body)));
  }

  // ----------------------------------------------------------------- clusters
  function renderClusters() {
    const list = $('#cl-list');
    const cl = state.view.clusters;
    $('#cl-count').textContent = cl.length ? `${cl.length} group${cl.length === 1 ? '' : 's'}` : '';
    if (!cl.length) { list.replaceChildren(h('div', { class: 'empty-rows', text: 'No repeated problems among the accounts shown.' })); return; }
    const maxMrr = Math.max(...cl.map((c) => c.mrr_at_risk), 1);
    list.replaceChildren(...cl.map((c) => {
      const bar = h('i'); setWidth(bar, (c.mrr_at_risk / maxMrr) * 100);
      const on = state.cluster === c.cluster_id;
      return h('button', {
        class: 'cluster' + (on ? ' active' : ''), type: 'button', 'aria-pressed': String(on),
        title: on ? 'Click to clear this filter' : 'Click to show only the accounts affected',
        onclick: () => { state.cluster = on ? '' : c.cluster_id; refresh(); }
      },
        h('div', { class: 'cluster-top' }, h('span', { class: 'cluster-id', text: c.cluster_id }), h('span', { class: 'cluster-label', text: c.label })),
        h('div', { class: 'cluster-cat', text: CAT(c.category) }),
        h('div', { class: 'cluster-stats' },
          h('span', {}, h('b', { text: c.tickets }), ' tickets'),
          h('span', {}, h('b', { text: c.accounts_affected }), ' accounts'),
          h('span', {}, h('b', { text: money(c.mrr_at_risk) }), ' MRR at risk')),
        h('div', { class: 'bar', 'aria-hidden': 'true' }, bar),
        h('p', { class: 'cluster-quote', text: '\u201c' + c.sample_quote + '\u201d' }));
    }));
  }

  // ------------------------------------------------------------------- drawer
  let drawerReturn = null;
  function closeDrawer() {
    $('#drawer').classList.remove('open');
    $('#drawer').setAttribute('aria-hidden', 'true');
    $('#scrim').hidden = true;
    if (drawerReturn && drawerReturn.focus) drawerReturn.focus();
  }
  async function openAccount(name) {
    drawerReturn = document.activeElement;
    const drawer = $('#drawer');
    drawer.replaceChildren(h('div', { class: 'drawer-body' }, 'Loading\u2026'));
    drawer.classList.add('open'); drawer.setAttribute('aria-hidden', 'false'); $('#scrim').hidden = false;
    try {
      const d = await api('/api/accounts/' + encodeURIComponent(name));
      renderDrawer(d);
    } catch (err) {
      drawer.replaceChildren(h('div', { class: 'drawer-head' }, h('h2', { text: name }), h('button', { class: 'drawer-close', 'aria-label': 'Close', onclick: closeDrawer, text: '\u2715' })),
        h('div', { class: 'drawer-body' }, h('div', { class: 'err', text: err.message })));
    }
  }
  function renderDrawer(d) {
    const a = d.account, w = d.settings.weights || { severity: 0.45, velocity: 0.35, mrr: 0.2 };
    const tiers = d.settings.tiers || { critical_min: 75, watch_min: 45 };
    const tier = a.tier.toLowerCase();
    const parts = [
      { cls: 'seg-sev', name: 'Ticket severity', pts: a.severity_points, max: w.severity * 100, note: 'How serious the tickets are, and escalation phrases' },
      { cls: 'seg-vel', name: 'Ticket volume spike', pts: a.velocity_points, max: w.velocity * 100, note: `${num1(a.velocity_ratio)}\u00d7 the normal volume` },
      { cls: 'seg-mrr', name: 'Account MRR', pts: a.mrr_points, max: w.mrr * 100, note: money(a.mrr) + ' per month' },
    ];
    const tick = (at, label) => { const t = h('span', { class: 'tick' }, h('em', { text: label })); t.style.left = at + '%'; return t; };
    const stack = h('div', { class: 'stackwrap' },
      h('div', { class: 'stack', role: 'img', 'aria-label': 'Score breakdown' }, parts.map((p) => { const i = h('i', { class: p.cls }); setWidth(i, p.pts); return i; })),
      tick(tiers.watch_min, 'Watch ' + tiers.watch_min), tick(tiers.critical_min, 'Critical ' + tiers.critical_min));
    const legend = h('div', { class: 'legend' }, parts.map((p) => h('div', { class: 'legend-row' },
      h('span', { class: 'dot ' + p.cls }),
      h('div', {}, h('div', { text: p.name }), h('div', { class: 'sub', text: p.note })),
      h('b', { class: 'mono', text: `${num1(p.pts)} / ${Math.round(p.max)}` }))));
    const callouts = [];
    if (a.override_applied) {
      callouts.push(h('div', { class: 'callout crit' }, h('b', { text: 'Raised to Critical by the ticket-spike override. ' }),
        `The weighted score alone was ${num1(a.raw_score)}. A volume spike of ${num1(a.velocity_ratio)}\u00d7 the baseline (with ${a.tickets_14d} tickets in ${d.settings.window_days || 14} days) puts an account in Critical even when every ticket is polite.`));
    } else if (a.spike) {
      callouts.push(h('div', { class: 'callout crit' }, h('b', { text: 'Ticket-volume spike detected. ' }), 'This account is also Critical on its weighted score.'));
    }
    if (a.previous_score !== null && a.previous_score !== undefined) {
      callouts.push(h('div', { class: 'callout' }, `Last run: ${a.previous_tier}, ${num1(a.previous_score)}. `, changeCell(a)));
    }
    const mix = h('div', { class: 'mix' }, Object.entries(d.category_mix).sort((x, y) => y[1] - x[1]).map(([k, v]) => h('span', { text: `${CAT(k)} \u00b7 ${v}` })));
    const shown = d.tickets.slice(0, 40);
    const tickets = shown.map((t) => h('article', { class: 'ticket' },
      h('div', { class: 'ticket-top' },
        h('span', { class: 'st ' + String(t.status).toLowerCase(), text: t.status }),
        h('span', { text: t.ticket_id }), h('span', { text: t.created_at }),
        h('span', { class: 'cat', text: CAT(t.category) }),
        t.cluster_id ? h('span', { text: t.cluster_id }) : null),
      h('div', { class: 'ticket-subject', text: t.subject }),
      h('div', { class: 'ticket-body', text: t.body }),
      t.escalation_phrases ? h('div', { class: 'ticket-top' }, h('span', { class: 'esc', text: 'Escalation: ' + t.escalation_phrases })) : null));
    $('#drawer').replaceChildren(
      h('div', { class: 'drawer-head' },
        h('div', {}, h('h2', { id: 'drawer-title', text: a.account_name }), h('span', { class: 'pill ' + tier, text: a.tier })),
        h('div', { class: 'bigscore' }, h('b', { text: num1(a.score) }), h('span', { text: 'risk score / 100' })),
        h('button', { class: 'drawer-close', 'aria-label': 'Close details', onclick: closeDrawer, text: '\u2715' })),
      h('div', { class: 'drawer-body' },
        h('div', { class: 'section-title', text: 'Why this score' }),
        h('div', { class: 'callout', text: a.reason }),
        ...callouts.map((c) => h('div', { style: null }, c)),
        h('div', { class: 'section-title', text: 'Score breakdown' }), stack, legend,
        h('p', { class: 'acct-reason', text: `Critical at ${tiers.critical_min}+, Watch at ${tiers.watch_min}\u2013${tiers.critical_min - 1}, Healthy below ${tiers.watch_min}. Closed and Resolved tickets count half as much as Open and Pending in the severity part, except feature requests, which always count in full.` }),
        h('div', { class: 'section-title', text: `Ticket types (${d.tickets.length} tickets in the window)` }), mix,
        h('div', { class: 'section-title', text: d.tickets.length > shown.length ? `Most recent ${shown.length} tickets` : 'Tickets' }),
        ...tickets,
        h('p', { class: 'acct-reason', text: 'Ticket text is shown with emails, phone numbers and card numbers masked.' })));
    $('#drawer .drawer-close').focus();
  }

  // --------------------------------------------------------------------- boot
  async function boot() {
    try {
      state.summary = await api('/api/summary');
    } catch (err) {
      $('#app').replaceChildren(h('div', { class: 'empty' }, h('h1', { text: 'Could not load the dashboard' }), h('p', { text: err.message })));
      return;
    }
    if (state.summary.empty) { renderEmpty(); return; }
    state.tiers.clear(); state.cluster = ''; state.mrrMin = 0; state.q = ''; state.sort = { key: 'default', dir: 'desc' };
    renderShell();
    await refresh();
  }

  $('#btn-upload').addEventListener('click', pickFile);
  $('#file').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) upload(f); });
  $('#scrim').addEventListener('click', closeDrawer);
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    if (!$('#modal').hidden) { if ($('#modal-card .spinner')) return; closeModal(); }
    else if ($('#drawer').classList.contains('open')) closeDrawer();
  });
  $('#btn-export').addEventListener('click', (e) => { if (e.currentTarget.getAttribute('aria-disabled') === 'true') e.preventDefault(); });
  boot();
})();
