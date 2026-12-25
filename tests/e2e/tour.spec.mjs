// Pictures of every screen and state, for a person to look at. Run: TOUR=/some/folder npx playwright test tour --project=chromium-1440
import { expect, find, sheet, test, tick } from './fixtures.mjs';

const OUT = process.env.TOUR;
test.skip(!OUT, 'set TOUR to a folder');
test.skip(({ viewport }) => viewport.width < 700, 'sets its own widths');
test.use({ launchOptions: { ignoreDefaultArgs: ['--hide-scrollbars'] }, allow: /\/predict|Failed to load resource|404/ });

const SIZES = [[320, 640], [390, 844], [768, 1024], [1024, 768], [1440, 900], [1920, 1080]];
const down = (page, y = 1e6) => page.evaluate((top) => scrollTo({ top, behavior: 'instant' }), y);
const example = (page) => page.getByRole('button', { name: 'Try an example' }).click();
const many = async (page) => { for (const box of (await page.getByRole('checkbox').all()).filter((_, i) => i % 5 === 0)) await box.check(); };
const answer = async (page, status, body) => {
  await page.route('**/predict', (route) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) }));
  await tick(page, 'Nausea');
  await find(page);
};
const end = (page) => page.evaluate(() => { for (const el of document.querySelectorAll('dialog[open], dialog[open] *')) el.scrollTop = el.scrollHeight; });
const result = async (page) => { await example(page); await find(page); await expect(sheet(page)).toContainText('nearest training rows'); };
const about = (page) => page.getByRole('button', { name: 'About this demo' }).click();

const STATES = {
  home: () => {},
  'home-scrolled': (page) => down(page, 500),
  'home-bottom': down,
  'search-focused': (page) => page.getByRole('searchbox').click(),
  'search-some': (page) => page.getByRole('searchbox').fill('pain'),
  'search-none': (page) => page.getByRole('searchbox').fill('z'.repeat(80)),
  chosen: example,
  'chosen-many': many,
  'chosen-bottom': async (page) => { await many(page); await down(page); },
  loading: async (page) => { await page.route('**/predict', () => {}); await tick(page, 'Nausea'); await find(page); },
  result,
  'result-end': async (page) => { await result(page); await end(page); },
  'no-match': async (page) => { await tick(page, 'Nausea'); await find(page); await expect(sheet(page)).toContainText('share none'); },
  error: (page) => answer(page, 500, {}),
  'error-long': (page) => answer(page, 413, { error: `${'The request is far too large to be handled by this small demonstration. '.repeat(8)}${'x'.repeat(90)}` }),
  'label-long': (page) => answer(page, 200, { prediction: '(Vertigo) Paroxysmal Positional Vertigo and Dimorphic hemorrhoids (piles)', neighbours: 7, of: 10 }),
  about,
  'about-end': async (page) => { await about(page); await end(page); },
  'not-found': (page) => page.goto('/nothing-here'),
};

test('tour', async ({ page }) => {
  test.setTimeout(600_000);
  for (const colorScheme of ['light', 'dark']) {
    await page.emulateMedia({ colorScheme, reducedMotion: 'reduce' });
    for (const [width, height] of SIZES) {
      await page.setViewportSize({ width, height });
      for (const [name, open] of Object.entries(STATES)) {
        await page.unrouteAll({ behavior: 'ignoreErrors' });
        await page.goto('/');
        await page.evaluate(() => document.fonts.ready);
        await open(page);
        await page.waitForTimeout(120);
        await page.screenshot({ path: `${OUT}/${name}__${width}-${colorScheme}.png` });
      }
    }
  }
});
