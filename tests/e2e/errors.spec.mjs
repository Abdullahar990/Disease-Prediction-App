import { expect, find, sheet, test, tick } from './fixtures.mjs';

// Chromium and Firefox word a failed request differently.
test.use({ allow: /\/predict|Failed to load resource|Cross-Origin Request Blocked|NetworkError|due to access control/ });

const json = (status, body) => ({ status, contentType: 'application/json', body: JSON.stringify(body) });
const CASES = [
  ['unreachable server', (route) => route.abort(), 'Could not reach the server.'],
  ['server error', (route) => route.fulfill({ status: 500, body: 'boom' }), 'The server had a problem.'],
  ['unreadable answer', (route) => route.fulfill({ status: 200, body: '<html>' }), 'The server had a problem.'],
  ['rate limit', (route) => route.fulfill({ status: 429, body: 'slow down' }), 'Too many requests.'],
  ['size limit', (route) => route.fulfill(json(413, { error: 'The request is too large.' })), 'The request is too large.'],
  ['rejected without a reason', (route) => route.fulfill({ status: 403, body: 'no' }), 'The request was rejected.'],
];

test.beforeEach(async ({ page }) => {
  await page.goto('/');
  await tick(page, 'Nausea');
});

for (const [name, answer, message] of CASES) {
  test(`${name}: says so, and trying again works`, async ({ page }) => {
    await page.route('**/predict', answer);
    await find(page);
    await expect(sheet(page)).toContainText(message);
    await page.unroute('**/predict');
    await sheet(page).getByRole('button', { name: 'Try again' }).click();
    await expect(sheet(page).getByRole('heading')).toHaveText('No clear match');
  });
}

test('offline', async ({ page, context }) => {
  await context.setOffline(true);
  await find(page);
  await expect(sheet(page)).toContainText('You are offline.');
});

test('loading shows, and a late answer never reopens a closed sheet', async ({ page }) => {
  let release;
  const held = new Promise((done) => { release = done; });
  await page.route('**/predict', async (route) => { await held; await route.continue(); });
  await find(page);
  await expect(sheet(page).getByRole('heading')).toHaveText('Finding the closest match');
  await page.keyboard.press('Escape');
  const answered = page.waitForResponse('**/predict');
  release();
  await (await answered).finished();
  await expect(sheet(page)).toBeHidden();
});
