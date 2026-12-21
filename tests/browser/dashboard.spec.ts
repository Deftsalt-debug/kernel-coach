import { expect, test as base, type Page } from '@playwright/test';
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import type { Snapshot } from '../../dashboard/data.js';

const pageURL = pathToFileURL(resolve('dashboard/index.html')).href;
const test = base.extend<{ report: Page }>({
  report: async ({ page }, use) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('request', (req) => {
      if (!req.url().startsWith('file:')) errors.push(req.url());
    });
    await page.goto(pageURL);
    await expect(page.getByRole('heading', { level: 1 })).toHaveText('Reduction');
    await use(page);
    expect(errors).toEqual([]);
  },
});

async function snapshot(page: Page): Promise<Snapshot> {
  return JSON.parse(await page.locator('#snapshot').innerText());
}

async function bounds(page: Page) {
  const issues = await page.evaluate(() => {
    const root = document.documentElement;
    const bad: string[] = [];
    if (root.scrollWidth > innerWidth) bad.push('document');
    for (const el of document.querySelectorAll<HTMLElement>(
      'main button, main a, main select, summary, dd, .measure, .datum, .check-line, .mast, .plot',
    )) {
      const box = el.getBoundingClientRect();
      if (!box.width) continue;
      if (
        box.left < -0.5 ||
        box.right > innerWidth + 0.5 ||
        (el.scrollWidth > el.clientWidth + 1 && el.clientWidth > 0)
      )
        bad.push(el.className || el.tagName);
    }
    return [...new Set(bad)];
  });
  expect(issues).toEqual([]);
}

test('every step links to a real lesson and displays its own counters', async ({ report: page, isMobile }) => {
  const data = await snapshot(page);
  const links = new Set<string>();
  for (const kernel of data.kernels) {
    await page.goto(pageURL + '#' + kernel.name);
    await expect(page.locator('h1')).toHaveText(kernel.title);
    await expect(page.locator('button.step')).toHaveCount(kernel.versions.length);
    for (const [i, v] of kernel.versions.entries()) {
      const choose = page.locator('button.step').nth(i);
      if (isMobile) await choose.tap();
      else await choose.click();
      await expect(choose).toHaveAttribute('aria-pressed', 'true');
      await expect(page.locator('#step-name')).toHaveText(v.title);
      const panel = page.locator('#detail');
      await expect(panel).toContainText(v.sim.cycles.toLocaleString('en-US'));
      await expect(panel).toContainText(v.lens.requests.toLocaleString('en-US'));
      if (v.mac) await expect(panel).toContainText(`${v.mac.reps} runs`);
      else await expect(panel).toContainText('No Metal port');
      const href = await panel.getByRole('link').getAttribute('href');
      expect(href).toBe(v.doc);
      const file = fileURLToPath(new URL(href!, pageURL));
      expect(existsSync(file)).toBe(true);
      expect(readFileSync(file, 'utf8')).toContain('<!-- results:begin -->');
      links.add(file);
      if (isMobile) {
        await expect(panel).toBeFocused();
        await panel.getByRole('button', { name: 'Back to steps' }).tap();
        await expect(choose).toBeFocused();
      }
    }
    await bounds(page);
  }
  expect(links.size).toBe(20);
});

test('switching metrics keeps the selected step and distinguishes missing hardware', async ({ report: page }) => {
  const select = page.getByRole('combobox', { name: 'Comparison metric' });
  const step = page.locator('.step').nth(1);
  await step.focus();
  await page.keyboard.press('Enter');
  const options = await select.locator('option').allTextContents();
  expect(options.length).toBeGreaterThanOrEqual(13);
  for (const label of options) {
    await select.selectOption({ label });
    await expect(step).toHaveAttribute('aria-pressed', 'true');
    await expect(page.locator('.track span')).toHaveCount(5);
    await bounds(page);
  }
  await select.selectOption({ label: 'Mac median time' });
  await expect(step).toContainText('No port');
  await expect(page.locator('#chart')).toContainText('Measured');
  await page.locator('.ladders a[href="#transpose"]').click();
  await expect(page.locator('h1')).toHaveText('Matrix transpose');
  await expect(page.locator('.step').first()).toHaveAttribute('aria-pressed', 'true');
  const { mac: first } = (await snapshot(page)).kernels[1].versions[0];
  await expect(page.locator('.measure').first()).toContainText(first!.ms.toFixed(3));
});

test('navigate with the keyboard, follow browser history and return from a source dialog', async ({
  report: page,
}) => {
  const sources = page.getByRole('button', { name: 'Data sources' });
  await sources.focus();
  await page.keyboard.press('Enter');
  await expect(page.getByRole('dialog')).toBeVisible();
  await expect(page.getByRole('dialog')).toContainText('GPGPU-Sim');
  await page.keyboard.press('Escape');
  await expect(sources).toBeFocused();
  await page.locator('.ladders a[href="#sgemm"]').click();
  await expect(page.locator('h1')).toHaveText('SGEMM');
  await page.getByRole('link', { name: 'Roofline' }).click();
  await expect(page.locator('h1')).toHaveText('Roofline');
  await page.goBack();
  await expect(page.locator('h1')).toHaveText('SGEMM');
  await page.goForward();
  await expect(page.locator('h1')).toHaveText('Roofline');
  await page.getByRole('link', { name: 'Kernels', exact: true }).click();
  await expect(page.locator('h1')).toHaveText('SGEMM');
  expect(await page.evaluate(() => document.getAnimations().length)).toBe(0);
});

test('model checks preserve every comparison and each explanation after filtering', async ({ report: page }) => {
  const { agreement } = await snapshot(page);
  const all = Object.values(agreement.kernels).flatMap((k) => Object.values(k).flat());
  await page.goto(pageURL + '#agreement');
  await expect(page.locator('details')).toHaveCount(20);
  await expect(page.locator('.checks-body li')).toHaveCount(all.length);
  await page.locator('#mismatch').check();
  const differences = all.filter((row) => !row.agrees);
  await expect(page.locator('.checks-body li')).toHaveCount(differences.length);
  expect(await page.locator('.checks-body li p').allTextContents()).toEqual(
    differences.map((row) => agreement.causes[row.cause!]),
  );
  await page.locator('#filter').selectOption('histogram');
  const expected = Object.values(agreement.kernels.histogram)
    .flat()
    .filter((row) => !row.agrees);
  await expect(page.locator('.checks-body li')).toHaveCount(expected.length);
  await page.locator('#checks summary').last().focus();
  await page.keyboard.press('Space');
  await expect(page.locator('details[open]')).toHaveCount(1);
  await bounds(page);
});

test('the chart and keyboard-selectable data agree and survive a resize', async ({ report: page }) => {
  const { roofline } = await snapshot(page);
  await page.goto(pageURL + '#roof');
  await expect(page.locator('svg [data-point]')).toHaveCount(roofline.points.length);
  await expect(page.locator('.roof.modeled')).toHaveCount(
    roofline.roofs.filter((r) => r.tag === 'MODELED').length,
  );
  for (const [index, item] of roofline.points.entries()) {
    const button = page.locator('button.point').nth(index);
    await button.focus();
    await page.keyboard.press('Space');
    await expect(page.locator('[data-point].chosen')).toHaveAttribute('data-point', String(index));
    await expect(page.locator('#point-message')).toContainText(item.version);
  }
  await page.setViewportSize({ width: 320, height: 690 });
  await expect(page.locator('[data-point].chosen')).toHaveCount(1);
  await bounds(page);
  await page.locator('button.point[aria-pressed=true]').click();
  await expect(page.locator('[data-point].chosen')).toHaveCount(0);
});

test('all seven views fit narrow, tablet and intermediate widths', async ({ report: page }) => {
  for (const width of [320, 570, 760, 761, 810, 920, 1101]) {
    await page.setViewportSize({ width, height: 812 });
    for (const id of ['reduction', 'transpose', 'sgemm', 'softmax', 'histogram', 'agreement', 'roof']) {
      await page.goto(pageURL + '#' + id);
      await expect(page.locator('h1')).toBeVisible();
      await page.evaluate(() =>
        document.querySelectorAll('details').forEach((node) => {
          node.open = true;
        }),
      );
      await bounds(page);
    }
  }
});

test('scan all views, the dialog and expanded explanations for accessibility issues', async ({
  report: page,
}) => {
  await page.addScriptTag({ path: resolve('node_modules/axe-core/axe.min.js') });
  async function inspect(name: string) {
    const issues = await page.evaluate(async () => {
      await document.fonts.ready;
      const { axe } = window as typeof window & { axe: typeof import('axe-core') };
      const result = await axe.run(document, {
        runOnly: {
          type: 'tag',
          values: ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice'],
        },
      });
      return result.violations.map((v) => ({ rule: v.id, targets: v.nodes.slice(0, 3).map((n) => n.target) }));
    });
    expect.soft(issues, name).toEqual([]);
  }
  await page.getByRole('button', { name: 'Data sources' }).click();
  await inspect('source dialog');
  await page.keyboard.press('Escape');
  await page.locator('#reference').selectOption('1');
  await inspect('reference comparison');
  await page.locator('#study').click();
  await page.locator('#reader .exercise summary').click();
  await inspect('lesson with answer');
  await page.keyboard.press('Escape');
  for (const id of ['reduction', 'transpose', 'sgemm', 'softmax', 'histogram', 'agreement', 'roof']) {
    await page.goto(pageURL + '#' + id);
    if (id === 'agreement') await page.locator('#checks summary').last().click();
    await inspect(id);
  }
});

test('reading the page never needs an external request, even with an unknown fragment', async ({
  report: page,
}) => {
  await page.goto(pageURL + '#%3Cscript%3E');
  await expect(page.locator('h1')).toHaveText('Reduction');
  await expect(page.locator('script[src],link[href],img[src^="http"],iframe')).toHaveCount(0);
  for (const href of await page.evaluate(() => Array.from(document.links, (a) => a.href))) {
    expect(href.startsWith('file:')).toBe(true);
    expect(existsSync(fileURLToPath(href))).toBe(true);
  }
});

test('read all twenty lessons offline and reveal answers without losing the selected step', async ({
  report: page,
}) => {
  const data = await snapshot(page);
  for (const k of data.kernels) {
    await page.goto(pageURL + '#' + k.name);
    for (const [i, item] of k.versions.entries()) {
      await page.locator('button.step').nth(i).click();
      const open = page.getByRole('button', { name: 'Read the lesson' });
      await open.click();
      const dialog = page.getByRole('dialog');
      await expect(dialog.getByRole('heading', { level: 2 })).toHaveText(item.title);
      await expect(dialog.locator('.exercise p').first()).toBeVisible();
      const answer = dialog.locator('.exercise details p').first();
      await expect(answer).toBeHidden();
      await dialog.getByText('Answer', { exact: true }).click();
      await expect(answer).toBeVisible();
      await dialog.locator('.code-block summary').click();
      await expect(dialog.locator('pre')).toHaveText(item.lesson.code);
      expect(await dialog.evaluate((d) => d.scrollWidth - d.clientWidth)).toBe(0);
      await page.keyboard.press('Escape');
      await expect(open).toBeFocused();
      await expect(page.locator('#step-name')).toHaveText(item.title);
    }
  }
});

test('a same-kernel reference round-trips offline and distinguishes rates, zero and missing values', async ({
  report: page,
}) => {
  const data = await snapshot(page);
  const reference = page.getByRole('combobox', { name: 'Compare with' });
  const metric = page.getByRole('combobox', { name: 'Comparison metric' });
  const rows = page.locator('.steps .step');
  await reference.selectOption('0');
  await expect(rows.first().locator('.delta')).toHaveText('Reference');
  const first = data.kernels[0].versions[0],
    last = data.kernels[0].versions.at(-1)!;
  const difference = (100 * (1 - last.sim.cycles / first.sim.cycles)).toFixed(1);
  await expect(rows.last().locator('.delta')).toHaveText('−' + difference + '%');
  await metric.selectOption({ label: 'Bank-conflict cycles' });
  await expect(rows.nth(1).locator('.delta')).toHaveText('+430,080 from 0');
  await expect(rows.last().locator('.delta')).toHaveText('Unchanged');
  await metric.selectOption({ label: 'Achieved occupancy' });
  await expect(rows.last().locator('.delta')).toHaveText(/pp$/);
  await metric.selectOption({ label: 'Mac median time' });
  await expect(rows.nth(1).locator('.delta')).toHaveCount(0);
  await rows.last().click();
  await expect(page.locator('#detail .change-guide')).toContainText(first.title);
  await page.reload();
  await expect(reference).toHaveValue('0');
  await expect(metric.locator('option:checked')).toHaveText('Mac median time');
  await expect(page.locator('#step-name')).toHaveText(last.title);
  await expect(rows.last().locator('.delta')).toHaveText(
    '−' + (100 * (1 - last.mac!.ms / first.mac!.ms)).toFixed(1) + '%',
  );
  await reference.selectOption('1');
  await expect(page.locator('#chart .change-guide')).toContainText('Choose a recorded reference');
  await expect(page.locator('#chart .delta')).toHaveCount(0);
  await page.locator('.ladders a[href="#transpose"]').click();
  await expect(reference).toHaveValue('-1');
  await expect(page.locator('#detail .delta')).toHaveCount(0);
  await page.goBack();
  await expect(reference).toHaveValue('1');
  await expect(page.locator('#step-name')).toHaveText(last.title);
  await reference.selectOption('-1');
  await expect(page.locator('.delta')).toHaveCount(0);
  await page.goto(pageURL + '#transpose?step=0xff&from=-1&metric=%3Cspan%3E');
  await expect(reference).toHaveValue('-1');
  await expect(rows.first()).toHaveAttribute('aria-pressed', 'true');
  await expect(metric).toHaveValue('0');
  await bounds(page);
});

test('reference comparisons fit every kernel and leave the numerical series intact', async ({ report: page }) => {
  const data = await snapshot(page);
  await page.setViewportSize({ width: 320, height: 660 });
  for (const k of data.kernels) {
    await page.goto(pageURL + '#' + k.name + '?step=1&from=1&metric=1');
    const values = page.locator('.steps .measure');
    await expect(values).toHaveCount(k.versions.length);
    for (const [i, row] of k.versions.entries())
      await expect(values.nth(i)).toContainText(row.sim.cycles.toLocaleString('en-US'));
    for (const index of [0, 3, 7, 9, 12]) {
      await page.locator('#metric').selectOption(String(index));
      await bounds(page);
      expect(await page.locator('main').innerText()).not.toMatch(/NaN|Infinity|undefined/);
    }
  }
});

test('browser history restores the first metric after changing it on another kernel', async ({ report: page }) => {
  const select = page.locator('#metric');
  await expect(select).toHaveValue('0');
  await page.locator('.ladders a[href="#transpose"]').click();
  await expect(page.locator('h1')).toHaveText('Matrix transpose');
  await select.selectOption({ label: 'Mac median time' });
  await page.goBack();
  await expect(page.locator('h1')).toHaveText('Reduction');
  await expect(select).toHaveValue('0', { timeout: 2000 });
  await page.goForward();
  await expect(page.locator('h1')).toHaveText('Matrix transpose');
  await expect(select.locator('option:checked')).toHaveText('Mac median time');
});
