import { expectBlur, expectGlassContrast, expectNoticeClear, expectScrollbars, withoutBackdropFilter } from '../checks.mjs';
import { bar, expect, find, sheet, test, tick } from './fixtures.mjs';

for (const colorScheme of ['light', 'dark']) {
  test(`${colorScheme}: text keeps its contrast on the bars and sheets`, async ({ page }) => {
    await page.emulateMedia({ colorScheme, reducedMotion: 'reduce' });
    await page.goto('/');
    await page.getByRole('button', { name: 'Try an example' }).click();
    await expectGlassContrast(page, 'header.topbar');
    await expectGlassContrast(page, '#bar');
    await find(page);
    await expect(sheet(page)).toContainText('nearest training rows');
    await expectGlassContrast(page, '#result');
    await page.keyboard.press('Escape');
    await page.getByRole('button', { name: 'About this demo' }).click();
    await expectGlassContrast(page, '#about');
  });
}

for (const [name, prepare] of [
  ['reduced transparency and more contrast', (page) => page.emulateMedia({ contrast: 'more', reducedMotion: 'reduce' })],
  ['no backdrop-filter', withoutBackdropFilter],
]) {
  test(`${name}: the job can still be done`, async ({ page }) => {
    await prepare(page);
    await page.goto('/');
    await tick(page, 'Nausea');
    await expect(bar(page)).toBeVisible();
    await find(page);
    await expect(sheet(page)).toContainText('No clear match');
    await expectGlassContrast(page, '#result');
  });
}

const SIZES = [[390, 844], [320, 640]];

for (const colorScheme of ['light', 'dark']) {
  test(`${colorScheme}: the glass still blurs when the lens cannot draw`, async ({ page }) => {
    await page.emulateMedia({ colorScheme, reducedMotion: 'reduce' });
    await page.goto('/');
    await page.getByRole('button', { name: 'Try an example' }).click();
    await expectBlur(page, 'header.topbar');
    await expectBlur(page, '#bar');
    await find(page);
    await expect(sheet(page)).toContainText('nearest training rows');
    await expectBlur(page, '#result');
    await page.keyboard.press('Escape');
    await page.getByRole('button', { name: 'About this demo' }).click();
    await expectBlur(page, '#about');
  });
}

test('no raw scrollbars, and the tallest sheet leaves the notice in view', async ({ page }) => {
  for (const [width, height] of SIZES) {
    await page.setViewportSize({ width, height });
    await page.goto('/');
    await expectScrollbars(page);
    await page.getByRole('button', { name: 'Try an example' }).click();
    await find(page);
    await expect(sheet(page)).toContainText('nearest training rows');
    await expectScrollbars(page);
    await page.keyboard.press('Escape');
    await page.getByRole('button', { name: 'About this demo' }).click();
    await expectNoticeClear(page);
    await expectScrollbars(page);
  }
});

test.describe('a refused request', () => {
  test.use({ allow: /status of 413|413 http/ }); // answered 413 on purpose

  test('a long unbroken server message stays inside the sheet', async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 640 });
    await page.route('**/predict', (route) => route.fulfill({ status: 413, contentType: 'application/json', body: JSON.stringify({ error: 'x'.repeat(120) }) }));
    await page.goto('/');
    await tick(page, 'Nausea');
    await find(page);
    await expect(sheet(page)).toContainText('xxxx');
    const [wide, room] = await sheet(page).locator('.sheet-body').evaluate((el) => [el.scrollWidth, el.clientWidth]);
    expect(wide).toBeLessThanOrEqual(room);
  });
});
