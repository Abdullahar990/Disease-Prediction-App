import { expect, find, sheet, test } from './fixtures.mjs';

for (const colorScheme of ['light', 'dark']) {
  test(`@screens ${colorScheme}`, async ({ page }) => {
    await page.emulateMedia({ reducedMotion: 'reduce', colorScheme });
    const shot = async (name) => {
      await page.evaluate(() => document.fonts.ready);
      await expect(page).toHaveScreenshot(`${name}-${colorScheme}.png`);
    };
    await page.goto('/');
    await shot('home');
    await page.getByRole('button', { name: 'Try an example' }).click();
    await page.evaluate(() => scrollTo({ top: 600, behavior: 'instant' }));
    await shot('chosen');
    await find(page);
    await expect(sheet(page)).toContainText('nearest training rows');
    await shot('result');
    await page.keyboard.press('Escape');
    await page.getByRole('button', { name: 'About this demo' }).click();
    await shot('about');
  });
}
