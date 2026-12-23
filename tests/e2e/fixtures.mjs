import { expect, test as base } from '@playwright/test';
import { watch } from '../checks.mjs';

export { expect };

// Every test fails on console errors and failed requests.
export const test = base.extend({
  allow: [null, { option: true }], // one pattern for console errors a test causes on purpose
  healthy: [async ({ page, allow }, provide) => {
    const check = watch(page, { allow: allow ? [allow] : [] });
    await provide();
    check();
  }, { auto: true }],
});

// Checks that set their own window size run once, in the desktop project.
export const once = () => test.skip(({ viewport }) => viewport.width < 700, 'sets its own widths');

export const sheet = (page) => page.locator('#result');
export const bar = (page) => page.locator('#bar');
export const tick = (page, name) => page.getByRole('checkbox', { name, exact: true }).check();
export const find = (page) => page.getByRole('button', { name: 'Find closest match' }).click();
export const EXAMPLE = ['Bladder discomfort', 'Foul smell of urine', 'Continuous feel of urine'];
