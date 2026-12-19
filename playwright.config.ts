import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests/browser',
  timeout: 35_000,
  workers: 2,
  use: {
    launchOptions: { executablePath: process.env.BROWSER_EXECUTABLE_PATH },
    trace: 'retain-on-failure',
    offline: true,
    reducedMotion: 'reduce',
  },
  projects: [
    { name: 'desktop', use: { viewport: { width: 1440, height: 950 }, colorScheme: 'light' } },
    {
      name: 'phone',
      use: { viewport: { width: 375, height: 812 }, isMobile: true, hasTouch: true, colorScheme: 'dark' },
    },
  ],
});
