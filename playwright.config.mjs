import { base } from './tests/playwright.base.mjs';

// The journeys run against the real app and model. CI has python on the path.
const python = process.env.CI ? 'python' : '.venv/bin/python';
export default base({ port: 3470, command: `${python} -m flask --app app run -p 3470` });
