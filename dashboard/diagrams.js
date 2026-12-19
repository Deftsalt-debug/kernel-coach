// Each miniature illustrates an algorithm, independent of the benchmark sizes.
/** @param {number} count @param {(index: number) => string} item */
function repeat(count, item) {
  return Array.from({ length: count }, (_, index) => item(index)).join('');
}

/** @param {number} x @param {number} y @param {number} [size] @param {boolean} [lit] */
function cell(x, y, size = 14, lit = false) {
  return `<rect class="${lit ? 'lit' : 'cell'}" x="${x}" y="${y}" width="${size}" height="${size}" rx="2"/>`;
}

/** @param {number} x @param {number} y @param {number} [length] */
function arrow(x, y, length = 48) {
  return `<path d="M${x} ${y}h${length}l-6 -6m6 6 -6 6"/>`;
}

function reductionTree() {
  let drawing = '';
  for (let level = 0; level <= 3; level++) {
    const x = 36 + level * 96;
    const gap = 21 * 2 ** level;
    const count = 8 / 2 ** level;
    for (let index = 0; index < count; index++) {
      const y = 88 + (index - (count - 1) / 2) * gap;
      if (level < 3) {
        const dy = ((index % 2 ? -1 : 1) * gap) / 2;
        drawing += `<path class="wire" d="M${x + 7} ${y}h19c26 0 20 ${dy} 50 ${dy}h13"/>`;
      }
      drawing += cell(x - 7, y - 7, 14, level > 0);
    }
  }
  return drawing;
}

/** @param {number} x @param {number} y @param {number} n @param {(column:number,row:number)=>boolean} lit */
function matrix(x, y, n, lit) {
  return repeat(n * n, (i) => {
    const col = i % n,
      row = Math.floor(i / n);
    return cell(x + col * 18, y + row * 18, 15, lit(col, row));
  });
}

function transposeGrid() {
  return matrix(27, 35, 6, (_, y) => y === 1) + arrow(153, 88, 54) + matrix(228, 35, 6, (x) => x === 1);
}

function productGrid() {
  return (
    matrix(5, 53, 4, (_, y) => y === 2) +
    matrix(145, 53, 4, (x) => x === 1) +
    matrix(285, 53, 4, (x, y) => x === 1 && y === 2) +
    '<path d="m102 80 16 16m0 -16 -16 16m138 -11h20m-20 7h20"/>'
  );
}

function softmaxBars() {
  const weights = [1, 3, 2, 4, 3, 2, 1];
  const raw = weights.map(Math.exp);
  const total = raw.reduce((a, b) => a + b);
  return (
    repeat(7, (i) => {
      const height = weights[i] * 26,
        normalized = (raw[i] / total) * 235;
      return `<rect class="cell" x="${12 + 18 * i}" width="14" y="${150 - height}" height="${height}" rx="2"/>
    <rect class="lit" x="${226 + 18 * i}" width="14" y="${150 - normalized}" height="${normalized}" rx="2"/>`;
    }) + arrow(152, 88, 56)
  );
}

function binCounts() {
  const bins = [3, 6, 4, 2, 1];
  return (
    matrix(33, 53, 4, (x, y) => (x + 2 * y) % 5 === 1) +
    arrow(127, 88, 58) +
    bins.map((n, i) => repeat(n, (j) => cell(211 + 23 * i, 129 - 19 * j, 16, i === 1))).join('')
  );
}

/** @type {Record<string, {intro:string, draw:()=>string}>} */
const illustrations = {
  reduction: {
    intro:
      'Sum an array of floats. See how pairing values inside each block reduces contention for a single address.',
    draw: reductionTree,
  },
  transpose: {
    intro:
      'Turn rows into columns. A shared tile changes the order of memory accesses without changing the answer.',
    draw: transposeGrid,
  },
  sgemm: {
    intro:
      'Multiply two matrices of single-precision floats. Reuse a tile across threads, then keep more work in registers.',
    draw: productGrid,
  },
  softmax: {
    intro:
      'Convert each row of scores into probabilities. Compare three passes through memory with a single warp per row.',
    draw: softmaxBars,
  },
  histogram: {
    intro:
      'Count a stream of bytes in 256 bins. Compare a single set of counters with local copies for each block and warp.',
    draw: binCounts,
  },
};

/** @param {string} kernel */
window.illustration = function (kernel) {
  return `<svg class="drawing" aria-hidden="true" viewBox="0 0 360 176">${illustrations[kernel].draw()}</svg>`;
};
