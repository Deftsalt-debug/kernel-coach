/** @param {number} x */
const signed = (x) => `${x > 0 ? '+' : x < 0 ? '−' : ''}${percent(Math.abs(x))}`;

/** @type {Array<[string, (name:string)=>boolean]>} */
const groups = [
  ['Accesses', (name) => name.endsWith('warp instructions')],
  ['Per access', (name) => name.endsWith('per instruction')],
  ['Conflicts', (name) => name.startsWith('bank')],
  ['Past L1', (name) => name.startsWith('global requests')],
  ['SIMD', (name) => name === 'SIMD efficiency'],
  ['Occupancy', (name) => name === 'occupancy'],
];

/** @param {Comparison[]} rows */
function checkSummary(rows) {
  return groups
    .map(([title, match]) => {
      const tests = rows.filter((r) => match(r.metric));
      const worst = tests.toSorted((a, b) => Math.abs(b.difference) - Math.abs(a.difference))[0];
      if (!worst) return `<span>${title} · n/a</span>`;
      const result = worst.agrees
        ? '<span class="pass"><span aria-hidden="true">✓</span><span class="sr">Within tolerance</span></span>'
        : `<span class="off">${signed(worst.difference)}</span>`;
      return `<span class="datum"><span class="datum-key">${title}</span>${result}</span>`;
    })
    .join('');
}

/** @param {Comparison} row */
function checkRow(row) {
  const fmt = row.unit === 'fraction' ? percent : amount;
  const explanation = row.cause ? `<p>${escapeText(data.agreement.causes[row.cause])}</p>` : '';
  return `<li>
    <div class="check-line">
      <strong>${escapeText(row.metric)}</strong>
      <span><span class="sr">Modeled </span>${fmt(row.lens)}</span>
      <span><span class="sr">Simulated </span>${fmt(row.sim)}</span>
      <span class="${row.agrees ? 'pass' : 'off'}">${signed(row.difference)}</span>
    </div>${explanation}
  </li>`;
}

/** @param {string} filter @param {boolean} differences */
function checkResults(filter, differences) {
  let count = 0;
  const sections = data.kernels
    .filter((k) => !filter || k.name === filter)
    .map((k) => {
      const records = data.agreement.kernels[k.name];
      const steps = k.versions
        .map((v, index) => {
          const rows = records[v.name];
          const visible = differences ? rows.filter((r) => !r.agrees) : rows;
          if (!visible.length) return '';
          count += visible.length;
          return `<details>
        <summary><span class="version"><span>${stepNumber(index)}</span>${escapeText(v.title)}</span>${checkSummary(rows)}</summary>
        <div class="checks-body"><div class="check-line check-legend"><span>Metric</span><span>Modeled</span><span>Simulated</span><span>Gap</span></div>
        <ul>${visible.map(checkRow).join('')}</ul></div>
      </details>`;
        })
        .join('');
      return steps
        ? `<section class="family"><div class="matrix-head"><h2><a href="#${k.name}">${escapeText(k.title)} ↗</a></h2>${groups.map(([label]) => `<span>${label}</span>`).join('')}</div>${steps}</section>`
        : '';
    })
    .join('');
  element('checks').innerHTML = sections || '<p>Every check is within the chosen tolerance.</p>';
  element('match-count').textContent = `${count} ${differences ? 'outside tolerance' : 'comparisons'}`;
}

window.showAnalysis = function () {
  const rows = Object.values(data.agreement.kernels).flatMap((k) => Object.values(k).flat());
  const tally = rows.filter((r) => r.agrees).length;
  main.innerHTML = `<div class="intro"><div class="wrap banner">
    <div><div class="eyebrow">Warp Lens × GPGPU-Sim</div><h1>Model checks</h1>
    <p>How closely do the Python traces match the simulated GPU? Each pair uses the same input size.</p></div>
    <div class="score"><span>${tally} / ${rows.length}</span>within ${percent(data.agreement.threshold)}</div>
    </div></div>
    <div class="wrap analysis">
      <div class="filters">
        <label class="picker"><span class="sr">Filter by kernel</span><select id="filter">
        <option value="">All kernels</option>${data.kernels.map((k) => `<option value="${k.name}">${escapeText(k.title)}</option>`).join('')}</select></label>
        <label class="toggle"><input id="mismatch" type="checkbox">Only differences outside tolerance</label>
        <span id="match-count" role="status"></span>
      </div>
      <p class="note">Each check mark means agreement within ${percent(data.agreement.threshold)}. Gaps show the largest difference in each group, as a share of the larger value. A plus sign means Warp Lens predicted more. Open a step for the values and causes.</p>
      <div id="checks"></div>
      <a href="../docs/VALIDATION.md">Read the validation method ↗</a>
    </div>`;
  const select = element('filter'),
    input = element('mismatch');
  if (select instanceof HTMLSelectElement && input instanceof HTMLInputElement) {
    const update = () => checkResults(select.value, input.checked);
    input.onchange = select.onchange = update;
    update();
  }
};

/** @param {number} v */
function axisLabel(v) {
  return v >= 1000 ? `${v / 1000}k` : String(Number(v.toPrecision(3)));
}

/** @param {number} x @param {number} y @param {number} i */
function dot(x, y, i) {
  const p = data.roofline.points[i];
  const shape =
    p.machine === 'Mac'
      ? `<circle cx="${x}" cy="${y}" r="5"/>`
      : `<rect x="${x - 5}" y="${y - 5}" width="10" height="10"/>`;
  return `<g data-point="${i}" class="${p.machine.toLowerCase()}"><title>${escapeText(p.machine)} · ${escapeText(p.kernel)} · ${escapeText(p.version)} · ${amount(p.gflops)} GFLOP/s</title>${shape}</g>`;
}

function drawGraph() {
  const chart = element('graph');
  const { roofs, points } = data.roofline;
  const width = Math.max(256, chart.clientWidth),
    height = width < 460 ? 278 : 368;
  const left = 46,
    top = 21,
    right = width - 24,
    bottom = height - 41;
  const xLow = Math.min(-1, ...points.map((p) => Math.floor(Math.log10(p.intensity))));
  const xHigh = Math.max(3, ...points.map((p) => Math.ceil(Math.log10(p.intensity))));
  const yLow = Math.min(1, ...points.map((p) => Math.floor(Math.log10(p.gflops))));
  const yHigh = Math.max(4, ...[...roofs, ...points].map((p) => Math.ceil(Math.log10(p.gflops)))) + 0.15;
  /** @param {number} value */
  const x = (value) => left + ((right - left) * (Math.log10(value) - xLow)) / (xHigh - xLow);
  /** @param {number} value */
  const y = (value) => bottom - ((bottom - top) * (Math.log10(value) - yLow)) / (yHigh - yLow);
  let grid = '';
  for (let power = yLow; power <= yHigh; power++) {
    const at = y(10 ** power);
    grid += `<path d="M${left} ${at}H${right}"/><text x="${left - 10}" y="${at + 4}" text-anchor="end">${axisLabel(10 ** power)}</text>`;
  }
  for (let power = xLow; power <= xHigh; power++) {
    const at = x(10 ** power);
    grid += `<path d="M${at} ${top}V${bottom}"/><text x="${at}" y="${bottom + 21}" text-anchor="middle">${axisLabel(10 ** power)}</text>`;
  }
  const lines = roofs
    .map((r) => {
      const knee = Math.min(10 ** xHigh, Math.max(10 ** xLow, r.gflops / r.gbytes_per_s));
      /** @param {number} at */
      const roof = (at) => y(Math.min(r.gflops, at * r.gbytes_per_s));
      return `<path class="roof ${r.name.toLowerCase()} ${r.tag.toLowerCase()}" d="M${left} ${roof(10 ** xLow)}L${x(knee)} ${roof(knee)}L${right} ${roof(10 ** xHigh)}"/>`;
    })
    .join('');
  const dots = points.map((p, i) => dot(x(p.intensity), y(p.gflops), i)).join('');
  chart.innerHTML = `<svg width="100%" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="Logarithmic roofline plot of throughput versus arithmetic intensity. Exact values follow.">
    <defs><clipPath id="bounds"><rect x="${left - 1}" y="${top - 1}" width="${right - left + 2}" height="${bottom - top + 2}"/></clipPath></defs>
    <g class="grid">${grid}</g><g clip-path="url(#bounds)">${lines}</g>${dots}
  </svg>`;
  const selected = main.querySelector('.point[aria-pressed=true]');
  if (selected instanceof HTMLElement) markPoint(Number(selected.dataset.index));
}

/** @param {number} index */
function markPoint(index) {
  main
    .querySelectorAll('button.point')
    .forEach((button, i) => button.setAttribute('aria-pressed', String(index === i)));
  element('graph')
    .querySelectorAll('[data-point]')
    .forEach((dot, i) => {
      dot.classList.toggle('muted', index !== i && index >= 0);
      if (i === index) dot.classList.add('chosen');
      else dot.classList.remove('chosen');
    });
  const point = data.roofline.points[index];
  element('point-message').textContent = point
    ? `${point.machine} · ${point.kernel} · ${point.version} — ${amount(point.gflops)} GFLOP/s at ${amount(point.intensity)} FLOP/byte`
    : 'Select a measurement below to locate it on the chart.';
}

window.showRoofline = function () {
  const { roofs, points } = data.roofline;
  main.innerHTML = `<div class="intro"><div class="wrap banner"><div>
    <div class="eyebrow">Compute and memory</div><h1>Roofline</h1>
    <p>The sloped line is the memory limit. The flat line is the compute limit. Each point is a measured implementation.</p></div>
    <svg class="drawing" aria-hidden="true" viewBox="0 0 360 176"><path d="M28 142 120 50h212M28 157 120 65h212" class="wire"/>
    <path d="M28 120 120 28h212"/>${cell(113, 21, 14, true)}${cell(113, 58, 14, true)}</svg>
    </div></div><div class="wrap analysis">
    <div class="ceilings">${roofs
      .map(
        (r) => `<section class="${r.name.toLowerCase()}">
      <h2><span class="key ${r.tag.toLowerCase()}"></span> ${r.name} ${tag(r.tag === 'MODELED' ? 'Modeled' : 'Measured')}</h2>
      <p>${amount(r.gflops)} GFLOP/s · ${amount(r.gbytes_per_s)} GB/s</p>
      <p class="note">${escapeText(r.source)}</p></section>`,
      )
      .join('')}</div>
    <div class="plot">
      <div class="axis">GFLOP/s</div><div id="graph"></div><div class="axis horizontal">FLOP per byte</div>
      <p id="point-message" role="status"></p>
    </div>
    <h2>Measured points</h2>
    <p class="note">Both axes use a logarithmic scale. Intensity counts one read per input and one write per output. Transpose and histogram have no floating-point work in this model.</p>
    <div class="point-list">
       <div class="point-heading" aria-hidden="true"><span>Device / kernel / step</span><span>FLOP/byte</span><span>GFLOP/s</span></div>
       ${points
         .map(
           (p, i) => `<button data-index="${i}" class="point ${p.machine.toLowerCase()}" aria-pressed="false">
        <span>${p.machine} · ${escapeText(p.kernel)} <b>${escapeText(p.version)}</b></span>
        <span>${amount(p.intensity)}<span class="unit"> FLOP/byte</span></span>
        <span>${amount(p.gflops)}<span class="unit"> GFLOP/s</span></span>
       </button>`,
         )
         .join('')}
    </div>
    <a href="../docs/RESULTS.md">Read the assumptions ↗</a>
    </div>`;
  main.querySelectorAll('button.point').forEach((button, i) =>
    button.addEventListener('click', () => {
      markPoint(button.getAttribute('aria-pressed') === 'true' ? -1 : i);
      if (element('graph').getBoundingClientRect().bottom < 0)
        element('graph').scrollIntoView({ block: 'center' });
    }),
  );
  drawGraph();
};

window.addEventListener('resize', () => {
  if (document.getElementById('graph')) drawGraph();
});
