import { expectAccessible, expectLayout, expectLinks, expectSheetKeyboard, expectTouchTargets, WIDTHS } from '../checks.mjs';
import { expect, find, once, sheet, test, tick } from './fixtures.mjs';

once();
const NOTICE = 'Student machine learning demo. Not medical advice.';
const many = async (page) => {
  await page.goto('/');
  for (const box of (await page.getByRole('checkbox').all()).slice(0, 8)) await box.check();
};
const SCREENS = {
  home: (page) => page.goto('/'),
  chosen: many,
  'nothing found': async (page) => { await page.goto('/'); await page.getByRole('searchbox').fill('z'.repeat(80)); },
  result: async (page) => { await page.goto('/'); await page.getByRole('button', { name: 'Try an example' }).click(); await find(page); await expect(sheet(page)).toContainText('nearest training rows'); },
  'no match': async (page) => { await page.goto('/'); await tick(page, 'Nausea'); await find(page); await expect(sheet(page)).toContainText('share none'); },
  about: async (page) => { await page.goto('/'); await page.getByRole('button', { name: 'About this demo' }).click(); },
};

for (const [name, open] of Object.entries(SCREENS)) {
  test(`${name}: layout at every width and touch targets`, async ({ page }) => {
    await open(page);
    for (const width of WIDTHS) {
      await page.setViewportSize({ width, height: width < 700 ? 700 : 900 });
      // The chip row scrolls sideways by design.
      await expectLayout(page, { ignore: '#chips' });
      await expectTouchTargets(page);
    }
  });

  test(`${name}: axe in light and dark`, async ({ page }) => {
    await open(page);
    for (const colorScheme of ['light', 'dark']) {
      await page.emulateMedia({ colorScheme, reducedMotion: 'reduce' });
      await expectAccessible(page);
    }
  });
}

test('the notice stays in view and the bars cover neither it nor the last rows', async ({ page }) => {
  await many(page);
  for (const width of WIDTHS) {
    await page.setViewportSize({ width, height: 640 });
    // The bars are measured again after a resize, so let that happen before scrolling to the end.
    await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
    await page.evaluate(() => scrollTo({ top: document.body.scrollHeight, behavior: 'instant' }));
    const notice = page.getByText(NOTICE);
    await expect(notice).toBeInViewport({ ratio: 1 });
    const n = await notice.boundingBox();
    const top = await page.getByRole('banner').boundingBox();
    const bottom = await page.locator('#bar').boundingBox();
    const last = await page.locator('.group label').last().boundingBox();
    const link = await page.getByRole('contentinfo').boundingBox();
    // Rounded to 0.01 px: Firefox reports this 10 px gap as 9.999998.
    expect(Number((top.y - (n.y + n.height)).toFixed(2)), `${width}px top gap`).toBeGreaterThanOrEqual(10);
    expect(bottom.y, `${width}px last row`).toBeGreaterThanOrEqual(last.y + last.height);
    expect(bottom.y, `${width}px footer`).toBeGreaterThanOrEqual(link.y + link.height);
  }
  await page.setViewportSize({ width: 320, height: 568 });
  await page.getByRole('button', { name: 'About this demo' }).click();
  await expect.poll(async () => {
    const n = await page.getByText(NOTICE).boundingBox();
    return (await page.locator('#about').boundingBox()).y - (n.y + n.height);
  }).toBeGreaterThanOrEqual(0);
});

test('sheets work by keyboard', async ({ page }) => {
  await page.goto('/');
  await expectSheetKeyboard(page, page.getByRole('button', { name: 'About this demo' }), page.locator('#about'));
  await tick(page, 'Nausea');
  await expectSheetKeyboard(page, page.getByRole('button', { name: 'Find closest match' }), sheet(page));
});

test('links answer', async ({ page, request }) => {
  await page.goto('/');
  await expectLinks(page, request);
});

test('bar and cards share both edges, and all text starts on one line', async ({ page }) => {
  await page.goto('/');
  await tick(page, 'Nausea');
  for (const width of WIDTHS) {
    await page.setViewportSize({ width, height: 800 });
    const edges = await page.evaluate(() => {
      const box = (s) => [...document.querySelectorAll(s)].map((el) => el.getBoundingClientRect());
      const span = (rects) => [Math.min(...rects.map((r) => r.left)), Math.max(...rects.map((r) => r.right))];
      const textLeft = (s) => {
        const range = document.createRange();
        range.selectNodeContents(document.querySelector(s));
        return range.getBoundingClientRect().left;
      };
      return {
        outer: { cards: span(box('.group')), topbar: span(box('.topbar')), bottombar: span(box('#bar')) },
        text: Object.fromEntries(['h1', '.intro p', '.group h2', 'footer p'].map((s) => [s, textLeft(s)])),
        icon: box('.topbar > .icon')[0].left,
      };
    });
    const [left, right] = edges.outer.cards;
    for (const [name, [l, r]] of Object.entries(edges.outer)) {
      expect(Math.abs(l - left), `${width}px left edge of ${name}`).toBeLessThan(1);
      expect(Math.abs(r - right), `${width}px right edge of ${name}`).toBeLessThan(1);
    }
    for (const [name, x] of Object.entries({ ...edges.text, icon: edges.icon })) {
      expect(Math.abs(x - (left + 20)), `${width}px "${name}" starts ${x - left}px inside the cards`).toBeLessThan(1);
    }
  }
});

test('the search placeholder fits its field on the narrowest phone', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 640 });
  await page.goto('/');
  const [text, room] = await page.getByRole('searchbox').evaluate((el) => {
    const pen = document.createElement('canvas').getContext('2d');
    pen.font = getComputedStyle(el).font;
    return [pen.measureText(el.placeholder).width, el.clientWidth];
  });
  expect(text).toBeLessThanOrEqual(room);
});
