/** @typedef {import('./data.js').Kernel} Kernel */
/** @typedef {import('./data.js').Step} Step */
/** @typedef {import('./data.js').Timing} Timing */
/** @typedef {import('./data.js').Metric} Metric */
/** @typedef {import('./data.js').Comparison} Comparison */

/** @param {string} id */
function element(id) {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing element ${id}`);
  return node;
}

/** @param {string} text */
function escapeText(text) {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

/** @type {import('./data.js').Snapshot} */
const data = JSON.parse(element('snapshot').textContent ?? '{}');
const source = data.sources;
const main = element('content');
const narrow = window.matchMedia('(max-width: 760px)');
const digits = new Intl.NumberFormat('en-US', { maximumFractionDigits: 4 });
/** @param {number} x */
const amount = (x) => digits.format(x);
/** @param {number} x */
const percent = (x) => `${(x * 100).toFixed(1)}%`;
/** @param {number} x */
const stepNumber = (x) => String(x + 1).padStart(2, '0');
/** @param {number} x */
const timeMs = (x) => `${x >= 0.001 ? x.toFixed(3) : x.toPrecision(3)} ms`;
/** @type {Metric} */
const macTime = {
  name: 'Mac median time',
  group: 'Measured',
  device: 'mac',
  read: (v) => v.mac?.ms,
  format: timeMs,
  note: 'Only the first and last versions have Metal ports. A shorter time means a faster run.',
};
/** @type {Metric} */
const t4Time = {
  name: 'T4 median time',
  group: 'Measured',
  device: 't4',
  read: (v) => v.t4?.ms,
  format: timeMs,
  note: 'Elapsed time from CUDA events on a T4.',
};
/** @type {Metric[]} */
const metrics = [
  {
    name: 'Cycles',
    group: 'Simulated',
    read: (v) => v.sim.cycles,
    format: amount,
    note: 'Lower means fewer cycles in the simulator. Each kernel launch adds 5,000 cycles.',
  },
  {
    name: 'Cycles × busy SMs',
    group: 'Simulated',
    read: (v) => v.sim.sm_cycles,
    format: amount,
    note: 'Cycles weighted by the number of streaming multiprocessors with work.',
  },
  {
    name: 'Instructions per cycle',
    group: 'Simulated',
    read: (v) => v.sim.ipc,
    format: amount,
    note: 'Instructions completed across the simulated GPU per clock cycle.',
  },
  {
    name: 'Achieved occupancy',
    group: 'Simulated',
    read: (v) => v.sim.occupancy,
    format: percent,
    comparison: 'percentage-points',
    note: 'Share of warp slots in use on active streaming multiprocessors.',
  },
  {
    name: 'Requests past L1',
    group: 'Simulated',
    read: (v) => v.sim.traffic,
    format: amount,
    note: 'Reads and writes sent beyond the first-level cache.',
  },
  {
    name: 'L1 hit rate',
    group: 'Simulated',
    read: (v) => v.sim.l1,
    format: percent,
    comparison: 'percentage-points',
    note: 'Share of accesses that hit the first-level cache.',
  },
  {
    name: 'L2 hit rate',
    group: 'Simulated',
    read: (v) => v.sim.l2,
    format: percent,
    comparison: 'percentage-points',
    note: 'Share of accesses that hit the second-level cache.',
  },
  {
    name: 'Bank-conflict cycles',
    group: 'Simulated',
    read: (v) => v.sim.conflicts,
    format: amount,
    note: 'Extra cycles for shared-memory accesses, including wide operations.',
  },
  {
    name: 'Global requests',
    group: 'Modeled',
    read: (v) => v.lens.requests,
    format: amount,
    note: '32-byte global-memory requests issued before caching.',
  },
  {
    name: 'Bank-conflict passes',
    group: 'Modeled',
    read: (v) => v.lens.conflicts,
    format: amount,
    note: 'Shared-memory passes above the minimum for the access width.',
  },
  {
    name: 'SIMD efficiency',
    group: 'Modeled',
    read: (v) => v.lens.simd,
    format: percent,
    comparison: 'percentage-points',
    note: 'Fraction of active lanes, weighting each source line equally.',
  },
  {
    name: 'Theoretical occupancy',
    group: 'Modeled',
    read: (v) => v.lens.occupancy,
    format: percent,
    comparison: 'percentage-points',
    note: 'Minimum predicted occupancy across launches, given the kernel resources.',
  },
  macTime,
];
if (source.t4) metrics.push(t4Time);

let metricIndex = 0;
let stepIndex = 0;
let referenceIndex = -1;
let kernel = data.kernels[0];

/** @param {string} group */
function tag(group) {
  return `<span class="tag ${group.toLowerCase()}">${group}</span>`;
}

function setupSources() {
  const modal = element('source-dialog');
  if (!(modal instanceof HTMLDialogElement)) return;
  element('sources').onclick = () => modal.showModal();
  element('provenance').innerHTML = `
  <h3>${tag('Measured')}</h3><p>Median GPU time and range on ${escapeText(source.metal)}.
  ${source.t4 ? `CUDA event times on ${escapeText(source.t4)}.` : 'No T4 hardware measurements have been recorded.'}</p>
  <h3>${tag('Simulated')}</h3><p>${escapeText(source.sim)}. The RTX 2060 simulation includes 5,000 cycles per launch. Its cycles cannot be converted to T4 times.</p>
  <h3>${tag('Modeled')}</h3><p>${escapeText(source.lens)}. Python ports trace memory accesses on the CPU. The model predicts request counts, conflicts and occupancy.</p>
  <p><a href="../docs/RESULTS.md">Results and assumptions ↗</a></p>`;
}

/** @param {Kernel} current */
function kernelNav(current) {
  return `<nav class="ladders" aria-label="Select kernel"><div class="wrap">
  ${data.kernels.map((item, i) => `<a href="#${item.name}" ${current === item ? 'aria-current="page"' : ''}><span>${stepNumber(i)}</span> ${escapeText(item.title)}</a>`).join('')}
  </div></nav>`;
}

/** @param {Kernel} current */
function kernelIntro(current) {
  return `<div class="intro">
    <div class="wrap banner">
      <div>
        <div class="eyebrow">Kernel ${stepNumber(data.kernels.indexOf(current))} / ${data.kernels.length} &nbsp; · &nbsp; ${current.versions.length} versions</div>
        <h1>${escapeText(current.title)}</h1>
        <p>${illustrations[current.name].intro}</p>
      </div>
      ${window.illustration(current.name)}
    </div>
    ${kernelNav(current)}
  </div>`;
}

function metricMenu() {
  const options = ['Simulated', 'Modeled', 'Measured']
    .map(
      (group) =>
        `<optgroup label="${group}">${metrics
          .map((metric, i) =>
            metric.group !== group
              ? ''
              : `<option value="${i}" ${i === metricIndex ? 'selected' : ''}>${metric.name}</option>`,
          )
          .join('')}</optgroup>`,
    )
    .join('');
  return `<label class="picker"><span class="sr">Comparison metric</span><select id="metric">${options}</select></label>`;
}

function referenceMenu() {
  const options = kernel.versions
    .map(
      (step, i) =>
        `<option value="${i}" ${i === referenceIndex ? 'selected' : ''}>${stepNumber(i)} · ${escapeText(step.title)}</option>`,
    )
    .join('');
  return `<div class="reference-row">
    <label for="reference">Compare with</label>
    <span class="picker"><select id="reference"><option value="-1">No reference</option>${options}</select></span>
  </div>`;
}

// Ratios here always compare the same counter, input and backend.
// Fractions use percentage points. A zero reference has no relative change.
/** @param {Metric} metric @param {number} i */
function changeLabel(metric, i) {
  if (referenceIndex < 0) return '';
  const before = metric.read(kernel.versions[referenceIndex]);
  const after = metric.read(kernel.versions[i]);
  if (before == null || after == null) return '';
  if (i === referenceIndex) return 'Reference';
  const delta = after - before;
  if (!delta) return 'Unchanged';
  const sign = delta > 0 ? '+' : '−';
  if (metric.comparison === 'percentage-points') {
    const points = Math.abs(delta) * 100;
    return sign + (points < 0.01 ? '<0.01' : amount(+points.toFixed(2))) + ' pp';
  }
  if (before === 0) return sign + metric.format(Math.abs(delta)) + ' from 0';
  const ratio = Math.abs(delta / before);
  return sign + (ratio < 0.001 ? '<0.1%' : percent(ratio));
}

/** @param {Metric} metric @param {number} i */
function difference(metric, i) {
  const label = changeLabel(metric, i);
  return label ? `<span class="delta">${escapeText(label)}</span>` : '';
}

/** Keep links useful when the self-contained file is reopened. */
function rememberStep() {
  const params = new URLSearchParams();
  if (stepIndex) params.set('step', String(stepIndex + 1));
  if (referenceIndex >= 0) params.set('from', String(referenceIndex + 1));
  // A bare kernel link carries over the current metric. A history entry must
  // instead describe the original selection, including the default Cycles.
  params.set('metric', String(metricIndex + 1));
  const href = '#' + kernel.name + '?' + params.toString();
  element('kernels-link').setAttribute('href', href);
  try {
    history.replaceState(null, '', href);
  } catch {
    // Some local document viewers restrict history. Reading still works there.
  }
}

/** @param {string | null} value @param {number} length @param {number} fallback */
function choice(value, length, fallback) {
  if (value == null || !/^[1-9]\d*$/.test(value)) return fallback;
  return Number(value) <= length ? Number(value) - 1 : fallback;
}

function comparison() {
  const metric = metrics[metricIndex];
  const size = metric.device === 't4' ? kernel.t4Size : metric.device === 'mac' ? kernel.macSize : kernel.simSize;
  const values = kernel.versions.map(metric.read);
  const max = Math.max(...values.map((x) => x ?? 0));
  let guide = '';
  if (referenceIndex >= 0) {
    const start = values[referenceIndex];
    if (start == null)
      guide = `Step ${stepNumber(referenceIndex)} has no result for this metric. Choose a recorded reference to see changes.`;
    else if (metric.comparison === 'percentage-points') guide = 'Changes are in percentage points (pp).';
    else if (start === 0) guide = 'The reference is zero. Changes use the original units.';
    else guide = `Changes are relative to step ${stepNumber(referenceIndex)}.`;
  }
  return `<div class="meta">${tag(metric.group)} <span>${escapeText(size ?? '')}</span></div>
    ${guide ? `<p class="change-guide" role="status">${escapeText(guide)}</p>` : ''}
    <div class="steps">${kernel.versions
      .map((step, i) => {
        const v = values[i];
        const fraction = v == null || max === 0 ? 0 : v / max;
        const label = v == null ? (metric.group === 'Measured' ? 'No port' : 'Unavailable') : metric.format(v);
        return `<button class="step" data-step="${i}" aria-pressed="${stepIndex === i}" aria-controls="detail">
      <span class="index">${stepNumber(i)}</span>
      <span class="name">${escapeText(step.title)}</span>
      <span class="track" aria-hidden="true"><span style="--fraction:${fraction}"></span></span>
      <span class="measure">${label}${difference(metric, i)}</span></button>`;
      })
      .join('')}</div>
    <p class="note">${metric.note}</p>`;
}

/** @param {Kernel} item @param {'mac'|'t4'} key */
function hardware(item, key) {
  const start = item.versions[0][key],
    end = item.versions[item.versions.length - 1][key];
  if (!start || !end) return '';
  const ratio = (end.ms - start.ms) / start.ms;
  const summary = ratio === 0 ? 'Same median' : `${percent(Math.abs(ratio))} ${ratio < 0 ? 'less' : 'more'} time`;
  return `<section class="endpoints">
    <div class="meta">${tag('Measured')} <span>${escapeText((key === 'mac' ? item.macSize : item.t4Size) ?? '')}</span></div>
    <h3>${key === 'mac' ? 'Mac' : 'T4'} median time</h3>
    <div class="result"><span>${timeMs(start.ms)} <span aria-hidden="true">→</span><span class="sr"> to </span> ${timeMs(end.ms)}</span>
    <strong class="${ratio > 0 ? 'increase' : ''}">${summary}</strong></div>
    <p class="note">First and last versions on ${escapeText((key === 'mac' ? source.metal : source.t4) ?? '')}.</p>
  </section>`;
}

/** @param {string} name @param {string} value */
function pair(name, value) {
  return `<div><dt>${name}</dt><dd>${value}</dd></div>`;
}

/** @param {string} name @param {Timing|undefined} sample @param {string} fallback */
function timing(name, sample, fallback, change = '') {
  if (!sample) return pair(name, fallback);
  return (
    pair(name, timeMs(sample.ms) + change) +
    pair(`Range · ${sample.reps} runs`, `${timeMs(sample.min)} – ${timeMs(sample.max)}`)
  );
}

function showStep() {
  const step = kernel.versions[stepIndex],
    sim = step.sim;
  const extra = metrics.slice(0, 12).map((m) => {
    const value = m.read(step);
    return pair(m.name, value == null ? 'Unavailable' : m.format(value) + difference(m, stepIndex));
  });
  const panel = element('detail');
  const reference = kernel.versions[referenceIndex];
  const summary = !reference
    ? ''
    : reference === step
      ? 'This step is the reference. Select another step to see changes.'
      : `Changes from ${stepNumber(referenceIndex)} · ${escapeText(reference.title)}. Rates use percentage points (pp). Only recorded pairs are compared.`;
  panel.innerHTML = `<div class="detail-title">
    <div class="eyebrow">Step ${stepNumber(stepIndex)} / ${kernel.versions.length}</div>
    <h3 id="step-name">${escapeText(step.title)}</h3>
    <div class="lesson-actions"><button class="lesson" id="study" aria-haspopup="dialog">Read the lesson →</button>
    <a href="${escapeText(step.doc)}">Markdown ↗</a></div>
    ${summary ? `<p class="change-guide">${summary}</p>` : ''}
    </div>
    <h4>${tag('Measured')}</h4>
    <dl>${timing('Mac median', step.mac, 'No Metal port', difference(macTime, stepIndex))}${timing('T4 median', step.t4, 'Not run', source.t4 ? difference(t4Time, stepIndex) : '')}</dl>
    <h4>${tag('Simulated')}</h4>
    <dl>${extra.slice(0, 2).join('')}${pair('Busy SMs', amount(sim.busy_sms))}${extra.slice(2, 8).join('')}</dl>
    <h4>${tag('Modeled')}</h4>
    <dl>${extra.slice(8).join('')}</dl>
    <button class="back" id="back">↑ Back to steps</button>`;
  element('study').onclick = openLesson;
  element('back').onclick = () => {
    const selected = main.querySelector(`button[data-step="${stepIndex}"]`);
    if (selected instanceof HTMLButtonElement) {
      selected.focus({ preventScroll: true });
      selected.scrollIntoView({ block: 'center' });
    }
  };
  element('step-update').textContent = `Step ${stepIndex + 1}. ${step.title}.`;
}

function showChart() {
  const chart = element('chart');
  chart.innerHTML = comparison();
  chart.querySelectorAll('button').forEach((button, i) => {
    button.onclick = () => {
      stepIndex = i;
      rememberStep();
      chart.querySelectorAll('button').forEach((b, j) => b.setAttribute('aria-pressed', String(stepIndex === j)));
      showStep();
      if (narrow.matches) {
        element('detail').focus({ preventScroll: true });
        element('detail').scrollIntoView({ block: 'start' });
      }
    };
  });
}

function showKernel() {
  const index = data.kernels.indexOf(kernel);
  const next = data.kernels[(index + 1) % data.kernels.length];
  main.innerHTML =
    kernelIntro(kernel) +
    `<div class="wrap workspace">
    <section aria-labelledby="compare">
      <div class="title-row"><h2 id="compare">Compare steps</h2>${metricMenu()}</div>
      ${referenceMenu()}
      <div id="chart"></div>
      ${hardware(kernel, 'mac')}${hardware(kernel, 't4')}
    </section>
    <div id="step-update" class="sr" role="status"></div>
    <section id="detail" tabindex="-1" aria-labelledby="step-name"></section>
    <a class="next" href="#${next.name}">Next kernel <strong>${escapeText(next.title)} →</strong></a>
  </div>`;
  const reference = element('reference');
  if (reference instanceof HTMLSelectElement)
    reference.onchange = () => {
      referenceIndex = Number(reference.value);
      rememberStep();
      showChart();
      showStep();
    };
  const picker = element('metric');
  if (picker instanceof HTMLSelectElement)
    picker.onchange = () => {
      metricIndex = Number(picker.value);
      rememberStep();
      showChart();
    };
  showChart();
  showStep();
}

function renderPage() {
  const [hash, query] = location.hash.slice(1).split('?');
  const view = hash === 'agreement' || hash === 'roof' ? hash : 'kernels';
  const requested = data.kernels.find((k) => k.name === hash);
  if (view === 'kernels') {
    kernel = requested ?? data.kernels[0];
    const params = new URLSearchParams(requested ? query : '');
    stepIndex = choice(params.get('step'), kernel.versions.length, 0);
    referenceIndex = choice(params.get('from'), kernel.versions.length, -1);
    metricIndex = choice(
      params.get('metric'),
      metrics.length,
      query === undefined && requested ? metricIndex : 0,
    );
    rememberStep();
    showKernel();
  } else if (view === 'agreement') {
    window.showAnalysis();
  } else {
    window.showRoofline();
  }
  document.querySelectorAll('header nav a').forEach((link) => {
    const current = view === 'kernels' ? link.id === 'kernels-link' : link.getAttribute('href') === '#' + view;
    if (current) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  document.title = `${main.querySelector('h1')?.textContent} · Kernel Coach`;
}

document.querySelector('.skip')?.addEventListener('click', (event) => {
  event.preventDefault();
  main.focus();
  main.scrollIntoView();
});
setupSources();
renderPage();
window.addEventListener('hashchange', () => {
  renderPage();
  main.focus({ preventScroll: true });
  window.scrollTo({ top: 0, behavior: 'instant' });
});

// Lessons contain paragraphs, inline code, emphasis and a few local Markdown references.
// Escape first. Only markup written here reaches the DOM.
/** @param {string} text */
function prose(text) {
  return text
    .split(/\n\s*\n/)
    .map((paragraph) => {
      const plain = escapeText(paragraph).replace(/\[([^\]]+)\]\(\.\.\/[A-Z]+\.md\)/g, '$1');
      const rich = plain.replace(/`([^`\n]+)`|\*\*([^*\n]+)\*\*|\*([^*\n]+)\*/g, (_, code, strong, em) =>
        code ? `<code>${code}</code>` : strong ? `<strong>${strong}</strong>` : `<em>${em}</em>`,
      );
      return `<p>${rich}</p>`;
    })
    .join('');
}

function openLesson() {
  const reader = element('reader');
  if (!(reader instanceof HTMLDialogElement)) return;
  const step = kernel.versions[stepIndex],
    lesson = step.lesson;
  element('reader-position').textContent =
    `${kernel.title} · Step ${stepNumber(stepIndex)} / ${kernel.versions.length}`;
  element('reader-body').innerHTML = `<h2 id="reader-title">${escapeText(step.title)}</h2>
    ${prose(lesson.start)}
    <h3>The idea</h3>${prose(lesson.idea)}
    <div class="exercise">
      <h3>Predict before you run</h3>${prose(lesson.question)}
      <details><summary>Answer</summary>${prose(lesson.answer)}</details>
    </div>
    <details class="code-block"><summary>${stepIndex ? 'Compare the code' : 'CUDA source'}</summary>
      <pre><code>${escapeText(lesson.code)}</code></pre>
    </details>
    <h3>What to expect</h3>${prose(lesson.prediction)}
    <h3>What happened</h3>${prose(lesson.outcome)}
    <a href="${escapeText(step.doc)}">Full lesson with result tables ↗</a>`;
  reader.showModal();
  reader.scrollTop = 0;
}

window.addEventListener('hashchange', () => {
  document.querySelectorAll('dialog[open]').forEach((dialog) => {
    if (dialog instanceof HTMLDialogElement) dialog.close();
  });
});
