/**
 * Screenshot harness for the owner action surfaces of the hosts, pods and attach work:
 * the owner.action card, the install card's owner action list, and the app page's
 * standing grants box (rows, and a lookup that failed). Serves the isolated capture entry
 * (capture/owner-actions-hosts.tsx) with a programmatic Vite dev server on loopback.
 * Both themes. No gateway, no token.
 *
 * Usage (from website/): node capture/shoot-owner-actions-hosts.mjs [outDir]
 */
import { chromium } from 'playwright'
import { createServer } from 'vite'
import { mkdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, resolve } from 'node:path'
import { chromiumExecutable } from '../scripts/lib/chromium-executable.mjs'

const OUT = process.argv[2] || resolve(dirname(fileURLToPath(import.meta.url)), '../../temp-screenshots/owner-actions-hosts')
mkdirSync(OUT, { recursive: true })

const server = await createServer({
  configFile: './vite.config.ts',
  server: { host: '127.0.0.1', port: 5198, strictPort: false },
  logLevel: 'warn',
})
await server.listen()
const base = server.resolvedUrls?.local?.[0]?.replace(/\/$/, '') || `http://127.0.0.1:${server.config.server.port}`

const browser = await chromium.launch({ executablePath: chromiumExecutable(), env: { ...process.env, LD_LIBRARY_PATH: '' } })
const page = await browser.newPage({ viewport: { width: 760, height: 560 }, deviceScaleFactor: 2 })
page.on('pageerror', e => console.log('PAGE EXCEPTION:', e.message))

const WAIT = {
  card: '[data-testid="owner-action-notice"]',
  list: '[data-testid^="owner-actions-"]',
  grants: '[data-testid="owner-action-grants"]',
  'grants-error': '[data-testid="owner-action-grants"]',
}
for (const theme of ['light', 'dark']) {
  for (const [part, selector] of Object.entries(WAIT)) {
    await page.goto(`${base}/capture/owner-actions-hosts.html?part=${part}&theme=${theme}`)
    await page.waitForSelector(selector, { timeout: 20000 })
    await page.waitForTimeout(400)
    const root = page.getByTestId('capture-root')
    const path = `${OUT}/${part}-${theme}.png`
    await root.screenshot({ path })
    console.log('wrote', path)
  }
}
await browser.close()
await server.close()
