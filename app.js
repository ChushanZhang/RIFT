'use strict';

const demos = {
  basket: { name: 'Basket stacking', index: '01', speed: '1.5' },
  tube: { name: 'Test-tube mixing', index: '02', speed: '2' },
  sorting: { name: 'Object sorting', index: '03', speed: '2' },
};
const video = document.querySelector('#demo-video');
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
if (reducedMotion.matches) { video.removeAttribute('autoplay'); video.pause(); }
document.querySelectorAll('[data-demo]').forEach(button => {
  button.addEventListener('click', () => {
    const key = button.dataset.demo;
    const demo = demos[key];
    document.querySelectorAll('[data-demo]').forEach(item => {
      const active = item === button;
      item.classList.toggle('selected', active);
      item.setAttribute('aria-pressed', String(active));
    });
    video.pause();
    video.poster = `assets/${key}-poster.jpg`;
    video.src = `assets/${key}.mp4`;
    video.setAttribute('aria-label', `RIFT ${demo.name.toLowerCase()}, shown at ${demo.speed} times speed`);
    video.load();
    video.play().catch(() => {});
    document.querySelector('#demo-index').textContent = `${demo.index} / 03`;
    document.querySelector('#demo-caption').textContent = `Autonomous real-world execution. ${demo.name} is shown at ${demo.speed}× speed.`;
  });
});

// ---- Results: one renderer for all five benchmark tabs ----
// RIFT and every baseline except LingBot-VA share the Wan2.2-5B Fast-WAM backbone. "Rollout" means
// iterative future (video) generation at deployment, as in the paper's Rollout column.
const methodInfo = {
  'Fast-WAM': { rollout: false, fastwam: true },
  'Fast-WAM (Uncond)': { rollout: false, fastwam: true },
  PFD: { rollout: false, fastwam: true },
  'Fast-WAM-Joint': { rollout: true, fastwam: true },
  'Fast-WAM-IDM': { rollout: true, fastwam: true },
  'LingBot-VA': { rollout: true, fastwam: false },
  RIFT: { rollout: false, fastwam: true },
};
const familyName = { fastwam: 'Fast-WAM backbone', other: 'Other architecture' };

// Rows, cells, headers and protocols are the page's published values. Everything else on the
// chart, in the headline and in the notes is computed from those cell strings at render time.
const benchmarks = {
  libero: {
    title: 'Success vs. action-chunk latency', subtitle: 'One NVIDIA A800 · up and to the left is better',
    highlight: { cell: 0, unit: '%' },
    detail: b => {
      const rift = rowOf(b, 'RIFT');
      const base = rowOf(b, 'Fast-WAM');
      return [
        `RIFT at ${rift.cells[1]} ms per action chunk`,
        `{${exactDiff(parseCell(rift.cells[0]).text, parseCell(base.cells[0]).text)} pp} success, {${exactDiff(rift.cells[1], base.cells[1])} ms} vs. Fast-WAM`,
        `${span(speedups(b, 1).map(s => s.ratio))}× faster than rollout-based methods`,
      ];
    },
    headers: ['Method', 'Success (%)', 'Latency (ms)', 'Future attention', 'Video rollout'],
    rows: [
      { name: 'Fast-WAM', score: 235.7, cells: ['96.8 ± 0.27', '235.7', 'No', 'No'] },
      { name: 'PFD', score: 257.0, cells: ['97.3 ± 0.12', '257.0', 'No', 'No'] },
      { name: 'Fast-WAM-Joint', score: 780.2, cells: ['98.4 ± 0.26', '780.2', 'Yes', 'Yes'] },
      { name: 'Fast-WAM-IDM', score: 1081.2, cells: ['98.6 ± 0.34', '1081.2', 'Yes', 'Yes'] },
      { name: 'LingBot-VA', score: 2270.3, cells: ['98.5 ± 0.08', '2270.3', 'Yes', 'Yes'] },
      { name: 'RIFT', score: 247.9, cells: ['98.8 ± 0.17', '247.9', 'Yes', 'No'] },
    ],
    protocol: 'Success is mean ± standard deviation across three runs of 2,000 trials each (40 tasks, 50 episodes per task per run). Latency uses each method’s original denoising configuration on one A800. RIFT includes cache prefill and action denoising; optional diagnostic readouts are excluded. Fast-WAM, PFD, and LingBot-VA use released checkpoints; Joint and IDM are matched reproductions. LingBot-VA also uses embodied pretraining. Source: paper Table 1; decimal latency values from the accompanying manuscript.',
    note: b => {
      const ups = speedups(b, 1);
      const say = s => `{${s.row.name} ${s.formula} = ${s.ratio}×}`;
      const family = ups.filter(s => methodInfo[s.row.name].fastwam).map(say);
      const other = ups.filter(s => !methodInfo[s.row.name].fastwam).map(say);
      // The paper's Rel. latency column: every method's latency over Fast-WAM's, in table order.
      const base = rowOf(b, 'Fast-WAM');
      const relative = b.rows.filter(row => row !== base).map(row => `{${row.name} ${ratio(row.cells[1], base.cells[1])}×}`);
      return `Latency uses a log axis, so equal gaps are equal ratios; whiskers are ± one standard deviation over three runs. RIFT’s speed-up over the rollout-based methods is ${family.join(' and ')} within the Fast-WAM family, and ${other.join(', ')} for the other architecture: the {${span(ups.map(s => s.ratio))}×} quoted at the top of the page. The paper’s Rel. latency column divides by Fast-WAM’s {${base.cells[1]} ms} instead: ${relative.slice(0, -1).join(', ')} and ${relative[relative.length - 1]}.`;
    },
    chart: {
      type: 'scatter', label: 'success rate plotted against latency per action chunk',
      x: { cell: 1, title: 'Latency per action chunk (ms, log scale)', domain: [200, 2600], ticks: [250, 500, 1000, 2000] },
      y: { cell: 0, title: 'Success (%)', domain: [96.5, 99], ticks: [96.5, 97, 97.5, 98, 98.5, 99], unit: '%' },
    },
  },
  plus: {
    title: 'Out-of-distribution success by perturbation', subtitle: '10,030 variants · higher is better',
    highlight: { cell: 0, unit: '%' },
    detail: b => {
      const lead = leadOver(b, 0);
      return [
        'RIFT overall success',
        `{${lead.text} pp} vs. ${lead.name}, the strongest baseline`,
        `{${exactDiff(rowOf(b, 'RIFT').cells[0], rowOf(b, 'Fast-WAM').cells[0])} pp} vs. Fast-WAM`,
      ];
    },
    headers: ['Method', 'Overall (%)', 'Camera (%)', 'Robot (%)', 'Noise (%)', 'Layout (%)'],
    rows: [
      { name: 'Fast-WAM', score: 49.73, cells: ['49.73', '16.51', '43.42', '37.85', '61.18'] },
      { name: 'Fast-WAM-Joint', score: 68.06, cells: ['68.06', '38.71', '63.87', '57.71', '77.51'] },
      { name: 'Fast-WAM-IDM', score: 71.36, cells: ['71.36', '46.22', '69.10', '61.77', '81.51'] },
      { name: 'RIFT', score: 81.07, cells: ['81.07', '59.97', '77.48', '81.64', '82.56'] },
    ],
    protocol: 'One rollout per variant, initial-state index 0, benchmark-provided instructions, and no further training. Overall is the task-weighted success rate over all 10,030 variants, not an unweighted average of categories. Bars are point estimates. Selected perturbation categories are shown; see paper Table 6 for the full breakdown.',
    note: b => {
      const leads = b.chart.columns.map(column => leadOver(b, column.cell));
      const names = [...new Set(leads.map(lead => lead.name))];
      const who = names.length === 1 ? `${names[0]} (“${leads[0].short}”) in every panel` : `${names.join(' or ')}, depending on the panel`;
      return `Bars start at zero. Each panel header gives RIFT’s lead over the strongest baseline in that panel, in percentage points; that baseline is ${who}.`;
    },
    chart: {
      type: 'matrix', kind: 'bar', label: 'success rate overall and in four perturbation categories', lead: true,
      columns: [
        { cell: 0, title: 'Overall', note: 'task-weighted', domain: [0, 100], ticks: [0, 50, 100], unit: '%' },
        { cell: 1, title: 'Camera', domain: [0, 100], ticks: [0, 50, 100], unit: '%', divider: true },
        { cell: 2, title: 'Robot', domain: [0, 100], ticks: [0, 50, 100], unit: '%' },
        { cell: 3, title: 'Noise', domain: [0, 100], ticks: [0, 50, 100], unit: '%' },
        { cell: 4, title: 'Layout', domain: [0, 100], ticks: [0, 50, 100], unit: '%' },
      ],
    },
  },
  robotwin: {
    title: 'Success in clean and randomized scenes', subtitle: '50 bimanual tasks · higher is better',
    highlight: { cell: 1, unit: '%' },
    detail: b => {
      const rift = rowOf(b, 'RIFT');
      const base = rowOf(b, 'Fast-WAM');
      const clean = exactDiff(rift.cells[0], base.cells[0]);
      const randomized = exactDiff(rift.cells[1], base.cells[1]);
      // The gap to the strongest baseline in each setting, so the Fast-WAM gap is not the only one quoted.
      const [leadClean, leadRandom] = [leadOver(b, 0), leadOver(b, 1)];
      return [
        'RIFT · randomized scenes',
        `${rift.cells[0]}% on clean scenes`,
        clean === randomized ? `{${randomized} pp} vs. Fast-WAM in both settings` : `{${clean} pp} clean, {${randomized} pp} randomized vs. Fast-WAM`,
        leadClean.name === leadRandom.name
          ? `{${leadClean.text} pp} clean, {${leadRandom.text} pp} randomized vs. ${leadClean.name}, the strongest baseline`
          : `{${leadClean.text} pp} vs. ${leadClean.name} clean, {${leadRandom.text} pp} vs. ${leadRandom.name} randomized`,
      ];
    },
    headers: ['Method', 'Clean (%)', 'Randomized (%)', 'Future attention', 'Video rollout'],
    rows: [
      { name: 'Fast-WAM', score: 91.6, cells: ['91.9', '91.6', 'No', 'No'] },
      { name: 'Fast-WAM-Joint', score: 91.1, cells: ['91.0', '91.1', 'Yes', 'Yes'] },
      { name: 'PFD', score: 92.1, cells: ['92.5', '92.1', 'No', 'No'] },
      { name: 'LingBot-VA', score: 91.4, cells: ['92.4', '91.4', 'Yes', 'Yes'] },
      { name: 'RIFT', score: 92.6, cells: ['92.9', '92.6', 'Yes', 'No'] },
    ],
    protocol: '100 evaluation trials per task in each setting, with one checkpoint per method. The matched Fast-WAM / Joint / PFD / RIFT family uses 2,500 clean-scene and 25,000 randomized demonstrations; LingBot-VA additionally uses external embodied pretraining. Dots are point estimates. Source: paper Table 2.',
    order: ['Fast-WAM', 'PFD', 'Fast-WAM-Joint', 'RIFT', 'LingBot-VA'],
    note: b => {
      const rift = rowOf(b, 'RIFT');
      const leads = b.chart.columns.map(column => ({ column, lead: leadOver(b, column.cell) }));
      const names = [...new Set(leads.map(({ lead }) => lead.name))];
      const gaps = leads.map(({ column, lead }) => `{${rift.cells[column.cell]} − ${lead.row.cells[column.cell]} = ${lead.text} pp} on ${column.title.toLowerCase()}`);
      return `Both panels share one axis, ${axisRange(b.chart.columns[0])}, not from zero, so gaps look larger than on a 0–100% scale. Each method is one checkpoint, so there are no error bars. Each panel header gives RIFT’s lead over the strongest baseline in that panel, ${names.join(' or ')}: ${gaps.join(' and ')}.`;
    },
    chart: {
      type: 'matrix', kind: 'dot', label: 'success rate in clean and randomized scenes', lead: true,
      columns: [
        { cell: 0, title: 'Clean scenes', domain: [90.5, 93.5], ticks: [91, 92, 93], unit: '%', zoom: true },
        { cell: 1, title: 'Randomized scenes', domain: [90.5, 93.5], ticks: [91, 92, 93], unit: '%', zoom: true },
      ],
    },
  },
  c2r: {
    title: 'Clean-to-random transfer', subtitle: 'Train on clean scenes · test on randomized scenes',
    highlight: { cell: 0, unit: '%' },
    detail: b => {
      const rift = rowOf(b, 'RIFT');
      const lead = leadOver(b, 0);
      return [
        `RIFT · {${rift.cells[1]}} episodes`,
        `{${lead.text} pp} vs. ${lead.name}, the strongest baseline`,
        `{${exactDiff(rift.cells[0], rowOf(b, 'Fast-WAM (Uncond)').cells[0])} pp} vs. Fast-WAM (Uncond)`,
      ];
    },
    headers: ['Method', 'Success (%)', 'Successes / trials', 'Future attention', 'Video rollout'],
    rows: [
      { name: 'Fast-WAM (Uncond)', score: 1.82, cells: ['1.82', '91 / 5,000', 'No', 'No'] },
      { name: 'Fast-WAM-Joint', score: 4.78, cells: ['4.78', '239 / 5,000', 'Yes', 'Yes'] },
      { name: 'RIFT', score: 5.62, cells: ['5.62', '281 / 5,000', 'Yes', 'No'] },
    ],
    protocol: '50 tasks. Each model trains only on 50 clean demonstrations per task (2,500 total), then evaluates directly on 100 randomized episodes per task (5,000 total), without further training. Overall success averages the 50 equally weighted tasks. This is a separate clean-to-random protocol from the RoboTwin 2.0 tab, which includes randomized training demonstrations. All three methods have low absolute success under this shift. Bars show point estimates. Source: latest manuscript appendix, 28 October 2026.',
    note: b => {
      const top = b.chart.columns[0].domain[1];
      return `All three methods stay below ${top}%, so the axis starts at zero and ends at ${top}%; on a 0–100% axis every bar would be a sliver.`;
    },
    chart: {
      type: 'matrix', kind: 'bar', label: 'success rate on randomized scenes after training on clean scenes',
      columns: [
        { cell: 0, title: 'Success on randomized scenes', note: 'axis 0–6%, fitted to the data', domain: [0, 6], ticks: [0, 2, 4, 6], unit: '%', fit: true },
      ],
    },
  },
  real: {
    title: 'Real-world success by task, with latency', subtitle: 'Galaxea R1 Lite · 50 trials per task',
    highlight: { cell: 3, unit: '%' },
    detail: b => {
      const rift = rowOf(b, 'RIFT');
      const total = pooled(rift, REAL_TASKS);
      const versus = name => {
        const row = rowOf(b, name);
        return `{${countGain(rift, row, REAL_TASKS).text} pp} vs. ${name}, at {${rift.cells[4]} vs. ${row.cells[4]} ms}`;
      };
      return [`RIFT overall · {${total.successes} / ${total.trials}} trials`, versus('Fast-WAM'), versus('Fast-WAM-Joint')];
    },
    headers: ['Method', 'Baskets', 'Sorting', 'Tube mixing', 'Overall (%)', 'Latency (ms)'],
    rows: [
      { name: 'Fast-WAM', score: 26.7, cells: ['30 / 50', '10 / 50', '0 / 50', '26.7', '404'] },
      { name: 'Fast-WAM-Joint', score: 39.3, cells: ['32 / 50', '19 / 50', '8 / 50', '39.3', '1069'] },
      { name: 'RIFT', score: 45.3, cells: ['36 / 50', '22 / 50', '10 / 50', '45.3', '420'] },
    ],
    protocol: '50 trials per task, 150 total per method. Per-task cells report successes / trials. All three methods train for 10 epochs on the same task-specific RoboCOIN demonstrations with three RGB camera views. Real-world latency is measured on an NVIDIA RTX 4090, separately from the A800 simulation benchmark. “Sorting” corresponds to Object Classification in paper Table 3. Videos above are selected demonstrations, not an aggregate success estimate.',
    note: b => {
      const rift = rowOf(b, 'RIFT');
      const base = rowOf(b, 'Fast-WAM');
      const gains = ['Fast-WAM', 'Fast-WAM-Joint'].map(name => {
        const gain = countGain(rift, rowOf(b, name), REAL_TASKS);
        return `{(${gain.k1} − ${gain.k0}) / ${gain.n} = ${gain.text} pp} vs. ${name}`;
      });
      const relative = ['Fast-WAM-Joint', 'RIFT'].map(name => {
        const latency = rowOf(b, name).cells[4];
        return `{${latency} / ${base.cells[4]} = ${ratio(latency, base.cells[4])}×} for ${name}`;
      });
      return `Task bars count successes out of 50 and start at zero. Overall pools all ${pooled(rift, REAL_TASKS).trials} trials, so RIFT’s gains come from counts: ${gains.join(' and ')}. Latency is a separate measure on an RTX 4090 (lower is better). Relative to Fast-WAM’s {${base.cells[4]} ms}, latency is ${relative.join(' and ')}.`;
    },
    chart: {
      type: 'matrix', kind: 'bar', label: 'successes per task, overall success, and latency per action chunk',
      columns: [
        { cell: 0, title: 'Baskets', note: 'successes of 50', domain: [0, 50], ticks: [0, 25, 50], fraction: true },
        { cell: 1, title: 'Sorting', note: 'successes of 50', domain: [0, 50], ticks: [0, 25, 50], fraction: true },
        { cell: 2, title: 'Tube mixing', note: 'successes of 50', domain: [0, 50], ticks: [0, 25, 50], fraction: true },
        { cell: 3, title: 'Overall', note: '% of 150 trials', domain: [0, 100], ticks: [0, 50, 100], unit: '%' },
        { cell: 4, title: 'Latency', note: ['ms per chunk', 'lower is better'], domain: [0, 1200], ticks: [0, 600, 1200], unit: ' ms', divider: true },
      ],
    },
  },
};
const REAL_TASKS = [0, 1, 2];

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// ---- Derived quantities. Inputs are the exact cell strings above; nothing is re-typed. ----
function rowOf(b, name) { return b.rows.find(row => row.name === name); }
// Chart rows only: a tab's "order" groups the Fast-WAM family ahead of other architectures.
// The table keeps the published row order.
function orderedRows(b) { return b.order ? b.order.map(name => rowOf(b, name)) : b.rows; }
function ratio(a, b) { return (parseFloat(a.replace(/,/g, '')) / parseFloat(b.replace(/,/g, ''))).toFixed(1); }
function span(values) {
  const sorted = [...values].sort((p, q) => parseFloat(p) - parseFloat(q));
  return sorted.length > 1 ? `${sorted[0]}–${sorted[sorted.length - 1]}` : sorted[0];
}
// Latency of each rollout-based method divided by RIFT's (the "×" speed-up the page quotes).
function speedups(b, cell) {
  const rift = rowOf(b, 'RIFT');
  return b.rows.filter(row => methodInfo[row.name].rollout)
    .map(row => ({ row, ratio: ratio(row.cells[cell], rift.cells[cell]), formula: `${row.cells[cell]} / ${rift.cells[cell]}` }));
}
function decimalsOf(text) { const dot = text.indexOf('.'); return dot < 0 ? 0 : text.length - dot - 1; }
function toUnits(text, places) {
  const [whole, frac = ''] = text.replace(/,/g, '').split('.');
  return Number(whole + (frac + '0'.repeat(places)).slice(0, places));
}
// Exact a − b on decimal strings (integer arithmetic, no rounding), signed.
function exactDiff(a, b) {
  const places = Math.max(decimalsOf(a), decimalsOf(b));
  const units = toUnits(a, places) - toUnits(b, places);
  const size = 10 ** places;
  const abs = Math.abs(units);
  const body = places ? `${Math.floor(abs / size)}.${String(abs % size).padStart(places, '0')}` : String(abs);
  return `${units < 0 ? '−' : '+'}${body}`;
}
function leadOver(b, cell) {
  const rift = rowOf(b, 'RIFT');
  const best = b.rows.filter(row => row.name !== 'RIFT')
    .reduce((top, row) => (parseFloat(row.cells[cell]) > parseFloat(top.cells[cell]) ? row : top));
  return { row: best, name: best.name, short: best.name.replace('Fast-WAM-', ''), text: exactDiff(rift.cells[cell], best.cells[cell]) };
}
// Successes and trials summed over "a / b" cells.
function pooled(row, cells) {
  return cells.reduce((sum, cell) => {
    const parsed = parseCell(row.cells[cell]);
    return { successes: sum.successes + parsed.value, trials: sum.trials + Number(parsed.of.replace(/,/g, '')) };
  }, { successes: 0, trials: 0 });
}
// Percentage-point gap from pooled counts, rounded half-up once to 0.1 (integer arithmetic).
function countGain(row, other, cells) {
  const a = pooled(row, cells);
  const c = pooled(other, cells);
  if (a.trials !== c.trials) throw new Error('countGain needs equal trial counts');
  const diff = a.successes - c.successes;
  const tenths = Math.floor((2000 * Math.abs(diff) + a.trials) / (2 * a.trials));
  return { k1: a.successes, k0: c.successes, n: a.trials, text: `${diff < 0 ? '−' : '+'}${Math.floor(tenths / 10)}.${tenths % 10}` };
}
function fmtTick(value) { return value.toLocaleString('en-US', { maximumFractionDigits: 1, minimumFractionDigits: Number.isInteger(value) ? 0 : 1 }); }
function axisRange(axis) {
  const places = axis.domain.some(value => !Number.isInteger(value)) ? 1 : 0;
  const format = value => value.toLocaleString('en-US', { minimumFractionDigits: places, maximumFractionDigits: places });
  return `${format(axis.domain[0])}–${format(axis.domain[1])}${axis.unit === '%' ? '%' : ''}`;
}
function parseCell(text) {
  let match = text.match(/^([\d.,]+)\s*±\s*([\d.]+)$/);
  if (match) return { value: parseFloat(match[1]), sd: parseFloat(match[2]), text: match[1], sdText: match[2] };
  match = text.match(/^([\d,]+)\s*\/\s*([\d,]+)$/);
  if (match) return { value: parseFloat(match[1].replace(/,/g, '')), of: match[2], text, count: match[1] };
  return { value: parseFloat(text.replace(/,/g, '')), text };
}
function displayName(name) { return name === 'RIFT' ? 'RIFT (ours)' : name; }
function glyphType(name) {
  if (name === 'RIFT') return 'ours';
  const info = methodInfo[name];
  if (!info.fastwam) return 'other';
  return info.rollout ? 'rollout' : 'free';
}
function keyGlyph(type) { const key = element('span', `key key--${type}`); key.setAttribute('aria-hidden', 'true'); return key; }
function describeMethod(name) {
  if (name === 'RIFT') return 'Reads the future, no rollout · Fast-WAM backbone';
  const info = methodInfo[name];
  const base = info.rollout ? 'Rollout-based' : 'Rollout-free';
  return info.fastwam ? `${base} · Fast-WAM backbone` : `${base} · other architecture, embodied pretraining`;
}
// Keep hyphenated method names such as Fast-WAM-Joint on one line when text wraps.
const METHOD_NAME = /(Fast-WAM(?:-Joint|-IDM)?(?: \(Uncond\))?|LingBot-VA)/;
function withMethodNames(text) {
  return text.split(METHOD_NAME).filter(part => part !== '')
    .map(part => (METHOD_NAME.test(part) ? element('span', 'nowrap', part) : document.createTextNode(part)));
}
// "{…}" marks a chunk that must stay on one line (a formula, or a number with its unit).
function richText(text) {
  return text.split(/\{([^}]*)\}/).flatMap((part, index) => {
    if (part === '') return [];
    return index % 2 ? [element('span', 'nowrap', part)] : withMethodNames(part);
  });
}

// ---- Shared chart furniture ----
const SVG_NS = 'http://www.w3.org/2000/svg';
function svgNode(tag, attrs, text) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [name, value] of Object.entries(attrs || {})) node.setAttribute(name, String(value));
  if (text !== undefined) node.textContent = text;
  return node;
}
const measureContext = document.createElement('canvas').getContext('2d');
function textWidth(text, size, weight) {
  measureContext.font = `${weight || 500} ${size}px 'DM Sans', Arial, sans-serif`;
  return measureContext.measureText(text).width;
}
const legendText = {
  ours: 'RIFT (ours)',
  free: 'Rollout-free',
  rollout: 'Rollout-based',
  other: 'Other architecture, embodied pretraining',
};
function buildLegend(data) {
  const present = new Set(data.rows.map(row => glyphType(row.name)));
  const list = element('ul', 'viz-legend');
  list.setAttribute('aria-label', 'Legend');
  for (const type of ['ours', 'free', 'rollout', 'other']) {
    if (!present.has(type)) continue;
    const item = element('li');
    item.append(keyGlyph(type), document.createTextNode(legendText[type]));
    list.append(item);
  }
  list.append(element('li', 'viz-legend-note', present.has('other')
    ? 'All other methods share the Fast-WAM backbone'
    : 'All methods share the Fast-WAM backbone'));
  return list;
}
function makeHit(className, label, tip) {
  const hit = element('div', `viz-hit ${className}`);
  hit.setAttribute('role', 'img');
  hit.setAttribute('aria-label', label);
  hit.tabIndex = -1;
  hit.vizTip = tip;
  return hit;
}

// ---- LIBERO: success vs. latency scatter (one measure per axis, never a dual axis) ----
function renderScatter(stage, data, width) {
  const spec = data.chart;
  const narrow = width < 600;
  const fs = narrow ? 11 : 12;
  const margin = { top: 36, right: narrow ? 8 : 14, bottom: 46, left: narrow ? 46 : 54 };
  const height = narrow ? 340 : 380;
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;
  const [x0, x1] = spec.x.domain.map(Math.log10);
  const [y0, y1] = spec.y.domain;
  const X = v => margin.left + (Math.log10(v) - x0) / (x1 - x0) * plotW;
  const Y = v => margin.top + (1 - (v - y0) / (y1 - y0)) * plotH;
  const svg = svgNode('svg', { class: 'viz-svg', width, height, viewBox: `0 0 ${width} ${height}`, 'aria-hidden': 'true', focusable: 'false' });

  for (const tick of spec.y.ticks) {
    const y = Math.round(Y(tick)) + 0.5;
    svg.append(svgNode('line', { class: 'viz-grid', x1: margin.left, x2: margin.left + plotW, y1: y, y2: y }));
    svg.append(svgNode('text', { class: 'viz-tick', x: margin.left - 8, y, 'text-anchor': 'end', 'dominant-baseline': 'middle' }, `${tick.toFixed(1)}%`));
  }
  for (const tick of spec.x.ticks) {
    const x = Math.round(X(tick)) + 0.5;
    svg.append(svgNode('line', { class: 'viz-grid', x1: x, x2: x, y1: margin.top, y2: margin.top + plotH }));
    svg.append(svgNode('text', { class: 'viz-tick', x, y: margin.top + plotH + 17, 'text-anchor': 'middle' }, tick.toLocaleString('en-US')));
  }
  const base = Math.round(margin.top + plotH) + 0.5;
  svg.append(svgNode('line', { class: 'viz-axis', x1: margin.left, x2: margin.left + plotW, y1: base, y2: base }));
  const yTitle = `${spec.y.title} · axis ${axisRange(spec.y)}, not from zero`;
  svg.append(svgNode('text', { class: 'viz-axis-title', x: 0, y: 14 }, yTitle));
  svg.append(svgNode('text', { class: 'viz-axis-title', x: margin.left + plotW, y: height - 6, 'text-anchor': 'end' }, spec.x.title));

  const points = data.rows.map(row => {
    const success = parseCell(row.cells[spec.y.cell]);
    const latency = parseCell(row.cells[spec.x.cell]);
    const type = glyphType(row.name);
    const cx = X(latency.value);
    const cy = Y(success.value);
    const r = type === 'ours' ? 6 : 5;
    return { row, type, success, latency, cx, cy, r, top: Y(success.value + success.sd), bottom: Y(success.value - success.sd) };
  });
  const obstacles = [{ x0: 0, x1: textWidth(yTitle, 11) + 4, y0: 2, y1: 20 }];
  for (const p of points) {
    obstacles.push({ owner: p, x0: p.cx - p.r - 2, x1: p.cx + p.r + 2, y0: p.cy - p.r - 2, y1: p.cy + p.r + 2 });
    obstacles.push({ owner: p, x0: p.cx - 4, x1: p.cx + 4, y0: p.top - 1, y1: p.bottom + 1 });
  }
  // Whiskers first, markers on top, RIFT last.
  const order = [...points].sort((a, b) => (a.type === 'ours') - (b.type === 'ours'));
  for (const p of order) {
    const cls = `viz-whisker${p.type === 'ours' ? ' viz-whisker--ours' : ''}`;
    const cap = 3.5;
    svg.append(svgNode('path', { class: cls, d: `M${p.cx} ${p.top}V${p.bottom}M${p.cx - cap} ${p.top}H${p.cx + cap}M${p.cx - cap} ${p.bottom}H${p.cx + cap}` }));
  }
  for (const p of order) {
    if (p.type === 'other') {
      const d = 6.5;
      svg.append(svgNode('path', { class: 'viz-mark viz-mark--other', d: `M${p.cx} ${p.cy - d}L${p.cx + d} ${p.cy}L${p.cx} ${p.cy + d}L${p.cx - d} ${p.cy}Z` }));
    } else {
      svg.append(svgNode('circle', { class: `viz-mark viz-mark--${p.type}`, cx: p.cx, cy: p.cy, r: p.r }));
    }
  }

  // Direct name labels, placed greedily so they never collide; RIFT also carries its two values.
  const lineH = Math.round(fs * 1.35);
  const labelOrder = [...points].sort((a, b) => (b.type === 'ours') - (a.type === 'ours') || b.cx - a.cx);
  const placed = [];
  const bounds = { x0: margin.left + 2, x1: width - 2, y0: 20, y1: margin.top + plotH - 2 };
  const area = (a, b) => Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0)) * Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));
  for (const p of labelOrder) {
    const lines = p.type === 'ours'
      ? [{ text: 'RIFT (ours)', weight: 650, cls: 'viz-label viz-label--ours' }, { text: `${p.success.text}% · ${p.latency.text} ms`, weight: 500, cls: 'viz-label-sub', size: 11 }]
      : [{ text: p.row.name, weight: 500, cls: 'viz-label' }];
    const w = Math.max(...lines.map(line => textWidth(line.text, line.size || fs, line.weight)));
    const h = lines.length * lineH;
    const gap = 6;
    const above = Math.min(p.cy - p.r, p.top) - 3;
    const below = Math.max(p.cy + p.r, p.bottom) + 3;
    const boxes = {
      right: { x0: p.cx + p.r + gap, y0: p.cy - h / 2 },
      left: { x0: p.cx - p.r - gap - w, y0: p.cy - h / 2 },
      'below-right': { x0: p.cx + 3, y0: below },
      'above-right': { x0: p.cx + 3, y0: above - h },
      'below-left': { x0: p.cx - 3 - w, y0: below },
      'above-left': { x0: p.cx - 3 - w, y0: above - h },
      below: { x0: p.cx - w / 2, y0: below },
      above: { x0: p.cx - w / 2, y0: above - h },
    };
    let best = null;
    for (const [name, box] of Object.entries(boxes)) {
      const b = { x0: box.x0, y0: box.y0, x1: box.x0 + w, y1: box.y0 + h };
      let cost = (b.x0 < bounds.x0 || b.x1 > bounds.x1 || b.y0 < bounds.y0 || b.y1 > bounds.y1) ? 1e6 : 0;
      const padded = { x0: b.x0 - 2, x1: b.x1 + 2, y0: b.y0 - 1, y1: b.y1 + 1 };
      for (const o of obstacles) if (o.owner !== p) cost += area(padded, o);
      for (const q of placed) cost += 2 * area(padded, q);
      if (!best || cost < best.cost) best = { name, b, cost };
      if (cost === 0) break;
    }
    placed.push(best.b);
    lines.forEach((line, i) => {
      svg.append(svgNode('text', { class: line.cls, x: best.b.x0, y: best.b.y0 + lineH * (i + 0.5), 'dominant-baseline': 'middle', 'font-size': line.size || fs }, line.text));
    });
  }
  stage.append(svg);

  // Focusable hit targets (28px) over each marker; the table below carries the same values.
  const rift = rowOf(data, 'RIFT');
  const anchor = rowOf(data, 'Fast-WAM');
  for (const p of points) {
    const name = displayName(p.row.name);
    const rows = [
      { value: `${p.success.text}% ± ${p.success.sdText}`, label: 'success' },
      { value: `${p.latency.text} ms`, label: 'per action chunk' },
    ];
    let note = describeMethod(p.row.name);
    if (methodInfo[p.row.name].rollout) note += ` · ${ratio(p.row.cells[spec.x.cell], rift.cells[spec.x.cell])}× RIFT’s latency`;
    if (p.row === rift) note += ` · ${exactDiff(p.success.text, parseCell(anchor.cells[spec.y.cell]).text)} pp, ${exactDiff(p.latency.text, anchor.cells[spec.x.cell])} ms vs. Fast-WAM`;
    const hit = makeHit('viz-hit--dot', `${name}: ${rows[0].value} success, ${rows[1].value} per action chunk. ${note}.`, { name, rows, note });
    hit.style.left = `${p.cx - 14}px`;
    hit.style.top = `${p.cy - 14}px`;
    stage.append(hit);
  }
}

// ---- Other tabs: aligned small multiples (rows = methods, one panel per measure) ----
function renderMatrix(stage, data, width) {
  const spec = data.chart;
  const narrow = width < 600;
  const fs = narrow ? 11 : 12;
  const rows = orderedRows(data);
  const groups = rows.map(row => (methodInfo[row.name].fastwam ? familyName.fastwam : familyName.other));
  const grouped = new Set(groups).size > 1;
  const rowH = 28;
  const barH = 14;
  const captionH = 24;
  const tops = [];
  const captions = [];
  let y = 0;
  rows.forEach((row, i) => {
    if (grouped && groups[i] !== groups[i - 1]) { captions.push({ text: groups[i], top: y, first: i === 0 }); y += captionH; }
    tops.push(y);
    y += rowH;
  });
  const plotH = y;
  const labelW = Math.ceil(Math.max(...rows.map(row => textWidth(displayName(row.name), fs, row.name === 'RIFT' ? 650 : 500)), ...captions.map(c => textWidth(c.text, 11, 600)))) + 22;
  const gap = narrow ? 16 : 26;
  const minCol = spec.kind === 'dot' ? (narrow ? 200 : 260) : 104;
  // A single panel spans the chart like the multi-panel tabs do; multi-panel columns stay readable.
  const maxCol = spec.columns.length === 1 ? Infinity : 460;
  // Balanced wrapping: 5 panels become 3 + 2 (or 2 + 2 + 1), never 4 + 1.
  const fits = Math.max(1, Math.min(spec.columns.length, Math.floor((width - labelW) / (minCol + gap))));
  const perGroup = Math.ceil(spec.columns.length / Math.ceil(spec.columns.length / fits));
  const colW = Math.min(maxCol, Math.floor((width - labelW - gap * perGroup) / perGroup));
  const padL = spec.kind === 'dot' ? 8 : 0;
  const padR = spec.kind === 'dot' ? 10 : 36;
  const trackW = colW - padL - padR;
  const leads = spec.lead ? spec.columns.map(column => leadOver(data, column.cell)) : [];

  for (let start = 0; start < spec.columns.length; start += perGroup) {
    const columns = spec.columns.slice(start, start + perGroup);
    const group = element('div', 'mx-group');
    group.style.gridTemplateColumns = `${labelW}px repeat(${perGroup}, ${colW}px)`;
    group.style.columnGap = `${gap}px`;
    group.style.setProperty('--mx-gap', `${gap}px`);
    const corner = element('div', 'mx-corner');
    corner.style.gridArea = '1 / 1';
    const names = element('div', 'mx-names');
    names.style.gridArea = '2 / 1';
    names.style.height = `${plotH}px`;
    captions.forEach(c => {
      const caption = element('div', 'mx-caption', c.text);
      caption.style.top = `${c.top}px`;
      caption.style.height = `${captionH}px`;
      names.append(caption);
      if (!c.first) { const rule = element('span', 'mx-rule'); rule.style.top = `${c.top + 4}px`; names.append(rule); }
    });
    rows.forEach((row, i) => {
      const type = glyphType(row.name);
      const label = element('div', `mx-name${type === 'ours' ? ' mx-name--ours' : ''}`);
      label.style.top = `${tops[i]}px`;
      label.style.height = `${rowH}px`;
      label.append(keyGlyph(type), document.createTextNode(displayName(row.name)));
      names.append(label);
    });
    group.append(corner, names);

    columns.forEach((column, index) => {
      const gridColumn = index + 2;
      const X = v => padL + (v - column.domain[0]) / (column.domain[1] - column.domain[0]) * trackW;
      const divided = column.divider && index > 0;
      const head = element('div', `mx-head${divided ? ' mx-divided' : ''}`);
      head.style.gridArea = `1 / ${gridColumn}`;
      head.append(element('b', '', column.title));
      const notes = [];
      if (spec.lead) {
        const lead = leads[spec.columns.indexOf(column)];
        notes.push(`RIFT\u00a0${lead.text}\u00a0pp vs.\u00a0${lead.short}`);
      }
      if (column.note) notes.push(...[].concat(column.note));
      if (column.zoom) notes.push(`axis ${axisRange(column)}, not from zero`);
      notes.forEach(text => head.append(element('span', '', text)));

      const plot = element('div', `mx-plot${divided ? ' mx-divided' : ''}`);
      plot.style.gridArea = `2 / ${gridColumn}`;
      plot.style.height = `${plotH}px`;
      for (const tick of column.ticks) {
        const line = element('span', tick === 0 && spec.kind === 'bar' ? 'mx-base' : 'mx-grid');
        line.style.left = `${Math.round(X(tick))}px`;
        plot.append(line);
      }
      captions.filter(c => !c.first).forEach(c => { const rule = element('span', 'mx-rule'); rule.style.top = `${c.top + 4}px`; plot.append(rule); });
      if (spec.kind === 'dot') rows.forEach((row, i) => { const guide = element('span', 'mx-guide'); guide.style.top = `${tops[i] + rowH / 2}px`; plot.append(guide); });

      rows.forEach((row, i) => {
        const type = glyphType(row.name);
        const cell = parseCell(row.cells[column.cell]);
        const valueText = column.fraction ? cell.text : `${cell.text}${column.unit || ''}`;
        const center = tops[i] + rowH / 2;
        const end = X(cell.value);
        if (spec.kind === 'bar') {
          const bar = element('span', `mx-bar mx-bar--${type === 'ours' ? 'ours' : 'base'}`);
          bar.style.left = `${X(0)}px`;
          bar.style.top = `${center - barH / 2}px`;
          bar.style.width = `${Math.max(0, end - X(0))}px`;
          bar.style.height = `${barH}px`;
          bar.setAttribute('aria-hidden', 'true');
          plot.append(bar);
          if (cell.value === 0 && type !== 'ours') {
            // A zero draws no bar; print the zero so the row does not read as missing data.
            const zero = element('span', 'mx-zero', column.fraction ? cell.count : valueText);
            zero.setAttribute('aria-hidden', 'true');
            zero.style.left = `${X(0) + 5}px`;
            zero.style.top = `${center}px`;
            plot.append(zero);
          }
        } else {
          const dot = keyGlyph(type);
          dot.classList.add('mx-dot');
          dot.style.left = `${end}px`;
          dot.style.top = `${center}px`;
          plot.append(dot);
        }
        if (type === 'ours') {
          // One direct label per panel, RIFT's, with its unit; counts read against the "of 50" header.
          const text = column.fraction ? cell.count : valueText;
          const w = textWidth(text, 11, 600);
          const value = element('span', 'mx-val', text);
          value.setAttribute('aria-hidden', 'true');
          value.style.top = `${center}px`;
          const after = end + (spec.kind === 'dot' ? 9 : 5);
          if (after + w <= colW - 1) value.style.left = `${after}px`;
          else if (spec.kind === 'bar' && end - X(0) >= w + 10) { value.classList.add('mx-val--inside'); value.style.left = `${end - 5 - w}px`; }
          else if (spec.kind === 'dot') value.style.left = `${end - 9 - w}px`;
          else value.hidden = true;
          plot.append(value);
        }
        const name = displayName(row.name);
        const measure = column.fraction ? 'successes / trials' : (column.unit === ' ms' ? 'per action chunk' : 'success');
        const tip = { name: `${name} · ${column.title}`, rows: [{ value: valueText, label: measure }], note: describeMethod(row.name) };
        const hit = makeHit('viz-hit--row', `${name}, ${column.title}: ${valueText}`, tip);
        hit.vizAnchor = spec.kind === 'bar' ? Math.max(end, X(0)) : end; // tooltip sits over the data end
        hit.style.top = `${tops[i]}px`;
        hit.style.height = `${rowH}px`;
        plot.append(hit);
      });

      const axis = element('div', 'mx-axis');
      axis.style.gridArea = `3 / ${gridColumn}`;
      axis.setAttribute('aria-hidden', 'true');
      column.ticks.forEach((tick, t) => {
        const isLast = t === column.ticks.length - 1;
        const text = `${fmtTick(tick)}${column.unit === '%' && (column.zoom || column.fit || isLast) ? '%' : ''}`;
        const label = element('span', '', text);
        const x = X(tick);
        const w = textWidth(text, 11, 400);
        label.style.left = `${x + w / 2 > colW ? colW - w : Math.max(x - w / 2, x === 0 ? 0 : -gap / 2)}px`;
        axis.append(label);
      });
      group.append(head, plot, axis);
    });
    stage.append(group);
  }
}

// ---- Tooltip (enhancement only) and roving keyboard focus across marks ----
function showTip(chart, hit) {
  const tip = chart.querySelector('.viz-tip');
  const data = hit.vizTip;
  tip.replaceChildren(element('div', 'viz-tip-name', data.name));
  for (const row of data.rows) {
    const line = element('div', 'viz-tip-row');
    line.append(element('strong', '', row.value), element('span', '', row.label));
    tip.append(line);
  }
  if (data.note) tip.append(element('div', 'viz-tip-note', data.note));
  tip.hidden = false;
  chart.querySelectorAll('.viz-hit.is-active').forEach(node => node.classList.remove('is-active'));
  hit.classList.add('is-active');
  const box = chart.getBoundingClientRect();
  const mark = hit.getBoundingClientRect();
  // Row marks span a whole panel, so centre their tooltip on the bar end or dot, not on the row.
  const anchorX = hit.vizAnchor === undefined ? mark.left + mark.width / 2 : hit.parentElement.getBoundingClientRect().left + hit.vizAnchor;
  const left = Math.min(Math.max(anchorX - box.left - tip.offsetWidth / 2, 0), box.width - tip.offsetWidth);
  // Above the mark by default, even past the top of the chart box. Flip below only when the viewport
  // has no room above (the sticky site header counts as no room) and more room below.
  const header = document.querySelector('.site-header');
  const safeTop = Math.max(0, header ? header.getBoundingClientRect().bottom + 4 : 0);
  const tipH = tip.offsetHeight;
  const roomAbove = mark.top - safeTop;
  const roomBelow = document.documentElement.clientHeight - mark.bottom;
  const below = roomAbove < tipH + 8 && (roomBelow >= tipH + 8 || roomBelow > roomAbove);
  const top = below ? mark.bottom - box.top + 8 : mark.top - box.top - tipH - 8;
  tip.style.left = `${left}px`;
  tip.style.top = `${top}px`;
}
function hideTip(chart) {
  const tip = chart.querySelector('.viz-tip');
  if (tip) tip.hidden = true;
  chart.querySelectorAll('.viz-hit.is-active').forEach(node => node.classList.remove('is-active'));
}
function wireMarks(chart) {
  const marks = [...chart.querySelectorAll('.viz-hit')];
  marks.forEach((mark, index) => {
    mark.tabIndex = index === 0 ? 0 : -1;
    mark.addEventListener('pointerenter', () => showTip(chart, mark));
    mark.addEventListener('pointerleave', event => { if (event.pointerType !== 'touch' && document.activeElement !== mark) hideTip(chart); });
    mark.addEventListener('focus', () => showTip(chart, mark));
    mark.addEventListener('blur', () => hideTip(chart));
    mark.addEventListener('keydown', event => {
      let next;
      if (event.key === 'ArrowRight' || event.key === 'ArrowDown') next = (index + 1) % marks.length;
      if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') next = (index - 1 + marks.length) % marks.length;
      if (event.key === 'Home') next = 0;
      if (event.key === 'End') next = marks.length - 1;
      if (event.key === 'Escape') { hideTip(chart); return; }
      if (next === undefined) return;
      event.preventDefault();
      mark.tabIndex = -1; marks[next].tabIndex = 0; marks[next].focus();
    });
  });
}
document.addEventListener('pointerdown', event => {
  const chart = document.querySelector('#result-chart');
  if (chart && !event.target.closest('.viz-hit')) hideTip(chart);
});

let currentBenchmark = 'libero';
let drawnWidth = 0;
function drawChart() {
  const data = benchmarks[currentBenchmark];
  const chart = document.querySelector('#result-chart');
  const width = chart.clientWidth;
  drawnWidth = width;
  const tab = document.querySelector(`[data-benchmark="${currentBenchmark}"]`);
  const outsider = data.rows.some(row => !methodInfo[row.name].fastwam) ? ' LingBot-VA is the only method not built on the Fast-WAM backbone.' : '';
  chart.setAttribute('aria-label', `${tab.textContent}: ${data.chart.label}, for ${data.rows.length} methods. ${data.subtitle}.${outsider} Exact values are in the table below.`);
  const stage = element('div', 'viz-stage');
  const tip = element('div', 'viz-tip');
  tip.hidden = true;
  tip.setAttribute('aria-hidden', 'true');
  chart.replaceChildren(buildLegend(data), stage, tip);
  if (data.chart.type === 'scatter') renderScatter(stage, data, width);
  else renderMatrix(stage, data, width);
  wireMarks(chart);
}
// The accessible twin of the chart: the published headers, rows and cells, in the published row
// order (paper Tables 1-3), with nothing added. Only the key glyph (aria-hidden) is new.
function renderTable(data, tabName) {
  const table = document.querySelector('#result-table');
  table.querySelector('caption').textContent = `${tabName} benchmark results`;
  const head = element('tr');
  data.headers.forEach(label => { const cell = element('th', '', label); cell.scope = 'col'; head.append(cell); });
  table.querySelector('thead').replaceChildren(head);
  const body = table.querySelector('tbody');
  body.replaceChildren();
  data.rows.forEach(row => {
    const tr = element('tr', row.name === 'RIFT' ? 'ours' : '');
    const label = element('th');
    label.scope = 'row';
    label.append(keyGlyph(glyphType(row.name)), document.createTextNode(displayName(row.name)));
    tr.append(label);
    row.cells.forEach(value => tr.append(element('td', '', value)));
    body.append(tr);
  });
}
function renderResults(key) {
  currentBenchmark = key;
  const data = benchmarks[key];
  const activeTab = document.querySelector(`[data-benchmark="${key}"]`);
  document.querySelectorAll('[data-benchmark]').forEach(button => {
    const active = button === activeTab;
    button.setAttribute('aria-selected', String(active));
    button.tabIndex = active ? 0 : -1;
  });
  document.querySelector('#result-panel').setAttribute('aria-labelledby', activeTab.id);
  document.querySelector('#chart-title').textContent = data.title;
  document.querySelector('#chart-subtitle').textContent = data.subtitle;
  const rift = rowOf(data, 'RIFT');
  document.querySelector('#result-big').replaceChildren(
    document.createTextNode(`${parseCell(rift.cells[data.highlight.cell]).text} `), element('span', '', data.highlight.unit));
  // One short line per comparison: no separators to dangle when the head narrows.
  document.querySelector('#result-detail').replaceChildren(...data.detail(data).map(text => {
    const line = element('span', 'result-line');
    line.append(...richText(text));
    return line;
  }));
  const note = document.querySelector('#result-note');
  note.replaceChildren(...(data.note ? richText(data.note(data)) : []));
  note.hidden = !data.note;
  document.querySelector('#result-protocol').textContent = data.protocol;
  document.querySelector('#c2r-details').hidden = key !== 'c2r';
  drawChart();
  renderTable(data, activeTab.textContent);
}
const resultTabs = [...document.querySelectorAll('[data-benchmark]')];
resultTabs.forEach((tab, index) => {
  tab.addEventListener('click', () => renderResults(tab.dataset.benchmark));
  tab.addEventListener('keydown', event => {
    let next;
    if (event.key === 'ArrowRight') next = (index + 1) % resultTabs.length;
    if (event.key === 'ArrowLeft') next = (index - 1 + resultTabs.length) % resultTabs.length;
    if (event.key === 'Home') next = 0;
    if (event.key === 'End') next = resultTabs.length - 1;
    if (next === undefined) return;
    event.preventDefault(); resultTabs[next].focus(); renderResults(resultTabs[next].dataset.benchmark);
  });
});
renderResults('libero');
if ('ResizeObserver' in window) {
  new ResizeObserver(() => {
    const width = document.querySelector('#result-chart').clientWidth;
    if (width !== drawnWidth) window.requestAnimationFrame(drawChart);
  }).observe(document.querySelector('#result-chart'));
}
if (document.fonts && document.fonts.ready) document.fonts.ready.then(drawChart);

const futureScenes = {
  libero: [
    { label: 'Spatial · Place the bowl', instruction: 'Pick up the black bowl between the plate and the ramekin and place it on the plate.' },
    { label: 'Object · Pick up the soup', instruction: 'Pick up the alphabet soup and place it in the basket.' },
    { label: 'Goal · Open the drawer', instruction: 'Open the middle drawer of the cabinet.' },
    { label: 'Long · Put away both objects', instruction: 'Put both the alphabet soup and the tomato sauce in the basket.' },
  ],
  robotwin: [
    { label: 'Open the microwave', instruction: 'Open the medium microwave by pulling its handle.' },
    { label: 'Place the shoe', instruction: 'Move the lace-up black and white shoe from the table to the mat in one fluid motion.' },
    { label: 'Stack the blocks', instruction: 'Reposition the red, green, and blue blocks to the middle; stack blue above green and green above red.' },
    { label: 'Put an object in the cabinet', instruction: 'Pull open the drawer of the light wood cabinet and place the rounded gray mouse inside.' },
  ],
};
let futureBenchmark = 'libero';
let futureTimer = null;
const sceneSelect = document.querySelector('#scene-select');
const frameSlider = document.querySelector('#frame-slider');
const futurePlay = document.querySelector('#future-play');
const frameIndices = [0, 2, 4, 6, 8];
function renderFuture() {
  const scene = Number(sceneSelect.value);
  const frame = frameIndices[Number(frameSlider.value)];
  const task = futureScenes[futureBenchmark][scene];
  const baseline = futureBenchmark === 'libero' ? 'joint' : 'fastwam';
  const directory = `assets/futures/${futureBenchmark}/s${scene}`;
  const joint = document.querySelector('#joint-frame');
  const rift = document.querySelector('#rift-frame');
  joint.src = `${directory}/${baseline}/frame_${frame}.png`;
  rift.src = `${directory}/rift/frame_${frame}.png`;
  joint.alt = `Fast-WAM-Joint: ${task.label}, ${frame === 0 ? 'current observation' : 'decoded future'} at frame ${frame}`;
  rift.alt = `RIFT: ${task.label}, ${frame === 0 ? 'current observation' : 'decoded future'} at frame ${frame}`;
  document.querySelector('#frame-output').textContent = `Frame ${frame}`;
  frameSlider.setAttribute('aria-valuetext', `Frame ${frame}${frame === 0 ? ', current observation' : ', decoded future'}`);
  document.querySelector('#task-instruction').textContent = `“${task.instruction}”`;
}
function stopFuture() {
  window.clearInterval(futureTimer); futureTimer = null;
  futurePlay.textContent = '▶'; futurePlay.setAttribute('aria-label', 'Play future frames'); futurePlay.setAttribute('aria-pressed', 'false');
}
function preloadScene() {
  const baseline = futureBenchmark === 'libero' ? 'joint' : 'fastwam';
  for (const method of [baseline, 'rift']) {
    for (const frame of frameIndices) {
      const image = new Image(); image.src = `assets/futures/${futureBenchmark}/s${sceneSelect.value}/${method}/frame_${frame}.png`;
    }
  }
}
document.querySelectorAll('[data-future-benchmark]').forEach(button => button.addEventListener('click', () => {
  stopFuture(); futureBenchmark = button.dataset.futureBenchmark;
  document.querySelectorAll('[data-future-benchmark]').forEach(item => item.setAttribute('aria-pressed', String(item === button)));
  sceneSelect.replaceChildren(...futureScenes[futureBenchmark].map((scene, index) => {
    const option = element('option', '', scene.label); option.value = String(index); return option;
  }));
  sceneSelect.value = '0'; frameSlider.value = '0'; renderFuture(); preloadScene();
}));
sceneSelect.addEventListener('change', () => { stopFuture(); frameSlider.value = '0'; renderFuture(); preloadScene(); });
frameSlider.addEventListener('input', () => { stopFuture(); renderFuture(); });
futurePlay.addEventListener('click', () => {
  if (futureTimer !== null) { stopFuture(); return; }
  preloadScene();
  futurePlay.textContent = 'Ⅱ'; futurePlay.setAttribute('aria-label', 'Pause future frames'); futurePlay.setAttribute('aria-pressed', 'true');
  futureTimer = window.setInterval(() => { frameSlider.value = String((Number(frameSlider.value) + 1) % frameIndices.length); renderFuture(); }, 900);
});
document.addEventListener('visibilitychange', () => { if (document.hidden) { stopFuture(); video.pause(); } });
window.addEventListener('pagehide', stopFuture);

document.querySelector('#copy-citation').addEventListener('click', async () => {
  const text = document.querySelector('#bibtex').textContent;
  const status = document.querySelector('#copy-status');
  try {
    await navigator.clipboard.writeText(text);
    status.textContent = 'BibTeX copied to clipboard.';
    document.querySelector('#copy-citation').textContent = 'Copied ✓';
    window.setTimeout(() => { document.querySelector('#copy-citation').textContent = 'Copy BibTeX'; }, 2500);
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(document.querySelector('#bibtex'));
    selection.removeAllRanges(); selection.addRange(range);
    status.textContent = 'Citation selected. Press Ctrl+C (or ⌘C) to copy.';
  }
});
