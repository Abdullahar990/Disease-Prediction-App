import { expectGlassContrast, withoutBackdropFilter } from '../checks.mjs';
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
