import { bar, EXAMPLE, expect, find, sheet, test, tick } from './fixtures.mjs';

test.beforeEach(({ page }) => page.goto('/'));

test('tick, remove a chip, find the closest match, close the sheet', async ({ page }) => {
  await expect(bar(page)).toBeHidden();
  for (const name of [...EXAMPLE, 'Nausea']) await tick(page, name);
  await expect(bar(page)).toContainText('4 selected');
  await page.getByRole('button', { name: 'Remove Nausea' }).click();
  await expect(bar(page)).toContainText('3 selected');
  await expect(page.getByRole('checkbox', { name: 'Nausea' })).not.toBeChecked();

  await find(page);
  await expect(sheet(page).getByRole('heading')).toHaveText('Closest label: Urinary tract infection');
  await expect(sheet(page).getByRole('heading')).toBeFocused();
  const text = await sheet(page).innerText();
  const shared = Number(text.match(/(\d+) of the 10 nearest training rows had this label/)[1]);
  await expect(sheet(page).locator('.marks span')).toHaveCount(10);
  await expect(sheet(page).locator('.marks .on')).toHaveCount(shared);
  await expect(sheet(page)).toContainText('Ties are common and are broken arbitrarily.');
  await expect(sheet(page)).toContainText('only knows 41 labels');
  await page.keyboard.press('Escape');
  await expect(sheet(page)).toBeHidden();
  await expect(bar(page)).toContainText('3 selected');
});

test('no clear match, then clear', async ({ page }) => {
  await tick(page, 'Nausea');
  await find(page);
  await expect(sheet(page).getByRole('heading')).toHaveText('No clear match');
  await expect(sheet(page).locator('.marks')).toHaveCount(0);
  await sheet(page).getByRole('button', { name: 'Close' }).click();
  await page.getByRole('button', { name: 'Clear' }).click();
  await expect(bar(page)).toBeHidden();
  await expect(page.getByRole('searchbox')).toBeFocused();
});

test('search narrows the groups, says when nothing fits and keeps ticks', async ({ page }) => {
  await page.getByRole('button', { name: 'Try an example' }).click();
  const search = page.getByRole('searchbox', { name: 'Search symptoms' });
  await search.fill('knee');
  await expect(page.getByRole('checkbox')).toHaveCount(1);
  await expect(page.getByRole('group')).toHaveCount(1);
  await search.fill('zzz');
  await expect(page.getByText('No symptoms match your search.')).toBeVisible();
  await expect(bar(page)).toContainText('3 selected');
  await search.press('Enter');
  await expect(sheet(page)).toBeHidden();
  await search.fill('');
  await expect(page.getByRole('checkbox')).toHaveCount(74);
});

test('the dark switch is remembered', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'light' });
  await page.getByRole('button', { name: 'About this demo' }).click();
  await page.getByRole('switch', { name: 'Dark appearance' }).check();
  await page.reload();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
});

test('Back brings the chosen symptoms and their bar back', async ({ page }) => {
  await page.goto('/');
  await tick(page, 'Nausea');
  await page.goto('about:blank');
  await page.goBack();
  await expect(page.getByRole('checkbox', { name: 'Nausea' })).toBeChecked();
  await expect(page.getByRole('button', { name: 'Find closest match' })).toBeVisible();
});
