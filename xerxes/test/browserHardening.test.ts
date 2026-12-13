// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { symlink } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { ClientError, ValidationError } from '../src/core/errors.js'
import { BrowserManager, type BrowserAdapter } from '../src/operators/browser.js'
import { CdpBrowserAdapter, resolveCdpWebSocketUrl, type CdpConnection, type CdpConnectionFactory } from '../src/operators/cdpBrowser.js'
import { withTempDir } from './support/tempWorkspace.js'

const factory = (conn: FakeCdpConnection): CdpConnectionFactory => ({ connect: async () => conn })
const okVersionFetch = async () => Response.json({ webSocketDebuggerUrl: 'ws://127.0.0.1:9222/devtools/browser/id' })
const refIdOf = (obs: { readonly refId?: string }): string => { if (!obs.refId) throw new Error('observation did not include a refId'); return obs.refId }
const connectAdapter = (conn: FakeCdpConnection, screenshotDirectory: string) =>
  CdpBrowserAdapter.connect('http://127.0.0.1:9222', { connectionFactory: factory(conn), fetchImplementation: okVersionFetch, screenshotDirectory })

class FakeAdapter implements BrowserAdapter {
  closeCalls = 0
  async open(r: { readonly refId?: string; readonly url?: string }) { return { ...(r.refId === undefined ? {} : { refId: r.refId }), url: r.url ?? 'https://example.test', title: 'Fake page', links: [] } }
  async click(r: { readonly refId: string }) { return { refId: r.refId, url: 'https://example.test', title: 'Fake page', links: [] } }
  async find(refId: string, pattern: string) { return { refId, pattern, matchCount: 1, matches: [pattern] } }
  async screenshot(refId: string, o: { readonly fullPage: boolean; readonly path?: string }) { return { refId, path: o.path ?? '/tmp/fake.png', fullPage: o.fullPage } }
  async close() { this.closeCalls += 1 }
}

class FakeCdpConnection implements CdpConnection {
  readonly commands: Array<{ method: string; params: Readonly<Record<string, unknown>> | undefined; sessionId: string | undefined }> = []
  closed = false; private url = 'about:blank'
  constructor(private readonly opts: { readonly failAttach?: boolean; readonly screenshotData?: string } = {}) {}
  close() { this.closed = true }
  async command(method: string, params?: Readonly<Record<string, unknown>>, sessionId?: string): Promise<unknown> {
    this.commands.push({ method, params, sessionId })
    switch (method) {
      case 'Browser.getVersion': return { product: 'Fake Chromium' }
      case 'Target.createTarget': return { targetId: 'target-1' }
      case 'Target.attachToTarget': if (this.opts.failAttach) throw new ClientError('cdp', 'attach refused'); return { sessionId: 'session-1' }
      case 'Target.detachFromTarget': case 'Target.closeTarget': return {}
      case 'Page.navigate': this.url = String(params?.url); return { frameId: 'frame-1' }
      case 'Page.captureScreenshot': return { data: this.opts.screenshotData ?? 'iVBORw0KGgo=' }
      case 'Runtime.evaluate': {
        const expr = String(params?.expression ?? '')
        if (expr.includes('contentPreview')) return { result: { value: { url: this.url, title: 'Example browser page', contentPreview: 'Example rendered page', links: [{ url: 'https://example.test/next' }] } } }
        if (expr.includes('new RegExp')) return { result: { value: { ok: true, matchCount: 1, matches: ['Example'] } } }
        return { result: { value: { ok: true } } }
      }
      default: throw new Error(`unexpected CDP command: ${method}`)
    }
  }
}

test('CDP discovery pins the resolved WebSocket to the supplied endpoint host and port', async () => {
  const inits: Array<RequestInit | undefined> = []
  const badFetch = async (_u: string, init?: RequestInit) => { inits.push(init); return Response.json({ webSocketDebuggerUrl: 'ws://169.254.169.254/latest/meta-data' }) }
  await expect(resolveCdpWebSocketUrl(new URL('http://127.0.0.1:9222'), badFetch)).rejects.toBeInstanceOf(ClientError)
  expect(inits).toEqual([{ redirect: 'error' }])
  await expect(resolveCdpWebSocketUrl(new URL('http://127.0.0.1:9222'), async () => Response.json({ webSocketDebuggerUrl: 'ws://127.0.0.1:9999/devtools/browser/id' }))).rejects.toThrow('does not match the supplied endpoint')
  expect(await resolveCdpWebSocketUrl(new URL('http://127.0.0.1:9222'), okVersionFetch)).toBe('ws://127.0.0.1:9222/devtools/browser/id')
  expect(await resolveCdpWebSocketUrl(new URL('http://127.0.0.1:9222'), async () => Response.json({ webSocketDebuggerUrl: 'ws://browser.internal:9222/devtools/browser/id' }), { allowedHosts: ['browser.internal'] }))
    .toBe('ws://browser.internal:9222/devtools/browser/id')
  await expect(CdpBrowserAdapter.connect('http://127.0.0.1:9222', { connectionFactory: factory(new FakeCdpConnection()), fetchImplementation: badFetch })).rejects.toBeInstanceOf(ClientError)
})

test('CDP adapter closes an owned target when attach fails and closes owned pages on disconnect', () => withTempDir(async dir => {
  const failing = new FakeCdpConnection({ failAttach: true })
  const failed = await connectAdapter(failing, join(dir, 's1'))
  await expect(failed.open({ url: 'https://example.test', waitMs: 0 })).rejects.toThrow('attach refused')
  expect(failing.commands.filter(c => c.method === 'Target.closeTarget')).toEqual([{ method: 'Target.closeTarget', params: { targetId: 'target-1' }, sessionId: undefined }])
  await failed.close()

  const conn = new FakeCdpConnection(); const adapter = await connectAdapter(conn, join(dir, 's2'))
  expect(refIdOf(await adapter.open({ url: 'https://example.test', waitMs: 0 }))).toMatch(/^page_/)
  await adapter.close()
  expect(conn.commands.filter(c => c.method === 'Target.closeTarget')).toEqual([{ method: 'Target.closeTarget', params: { targetId: 'target-1' }, sessionId: undefined }])
  expect(conn.commands.map(c => c.method)).toContain('Target.detachFromTarget')
}, 'xerxes-cdp-hardening-'))

test('browser manager caps collected links and the in-page inspection caps anchors at the source', () => withTempDir(async dir => {
  const manyLinks = Array.from({ length: 500 }, (_, i) => ({ url: `https://example.test/${i}` }))
  const manager = new BrowserManager({
    adapter: {
      open: async r => ({ ...(r.refId === undefined ? {} : { refId: r.refId }), url: r.url ?? 'https://example.test', title: 'links', links: manyLinks }),
      click: async r => ({ refId: r.refId, url: 'https://example.test', title: 'links' }),
      find: async (refId, pattern) => ({ refId, pattern, matchCount: 0, matches: [] }),
      screenshot: async (refId, o) => ({ refId, path: o.path ?? '/tmp/fake.png', fullPage: o.fullPage }),
    },
  })
  const obs = await manager.open({ url: 'https://example.test' })
  expect(obs.links).toHaveLength(200); expect(obs.links[199]).toEqual({ id: 199, url: 'https://example.test/199' })

  const conn = new FakeCdpConnection(); const adapter = await connectAdapter(conn, dir)
  await adapter.open({ url: 'https://example.test', waitMs: 0 })
  const insp = conn.commands.find(c => c.method === 'Runtime.evaluate' && String(c.params?.expression).includes('contentPreview'))
  expect(String(insp?.params?.expression)).toContain("querySelectorAll('a[href]')).slice(0, 200)")
  await adapter.close()
}, 'xerxes-cdp-hardening-'))

test('browser find rejects catastrophic-backtracking patterns before they reach the page', () => withTempDir(async dir => {
  const conn = new FakeCdpConnection(); const adapter = await connectAdapter(conn, dir)
  const refId = refIdOf(await adapter.open({ url: 'https://example.test', waitMs: 0 }))
  const before = conn.commands.filter(c => c.method === 'Runtime.evaluate').length
  for (const pattern of ['(a+)+', '(\\w*)*', '.*.*', 'x'.repeat(300)]) await expect(adapter.find(refId, pattern)).rejects.toBeInstanceOf(ValidationError)
  expect(conn.commands.filter(c => c.method === 'Runtime.evaluate')).toHaveLength(before)
  await expect(adapter.find(refId, '(https?://)?example')).resolves.toMatchObject({ matchCount: 1 })
  await adapter.close()
}, 'xerxes-cdp-hardening-'))

test('browser wait_ms is clamped to sixty seconds with a validation error above it', async () => {
  const manager = new BrowserManager({ adapter: new FakeAdapter() })
  await expect(manager.open({ url: 'https://example.test', waitMs: 60_001 })).rejects.toBeInstanceOf(ValidationError)
  await expect(manager.open({ url: 'https://example.test', waitMs: 60_001 })).rejects.toThrow('at most 60000')
  const accepted = await manager.open({ url: 'https://example.test', waitMs: 60_000 })
  expect(accepted.refId).toMatch(/^page_/)
  expect((await manager.click(accepted.refId, { selector: '#go', waitMs: 60_000 })).refId).toBe(accepted.refId)
  await expect(manager.click(accepted.refId, { selector: '#go', waitMs: 86_400_000 })).rejects.toBeInstanceOf(ValidationError)
})

test('browser manager setAdapter closes the previous adapter before swapping', async () => {
  const first = new FakeAdapter(); const second = new FakeAdapter()
  const manager = new BrowserManager({ adapter: first })
  await manager.setAdapter(second); expect(first.closeCalls).toBe(1); expect(second.closeCalls).toBe(0)
  await manager.setAdapter(second); expect(second.closeCalls).toBe(0)
  await manager.setAdapter(undefined); expect(second.closeCalls).toBe(1)
  await expect(manager.open({ url: 'https://example.test' })).rejects.toThrow('no browser adapter is configured')
})

test('CDP screenshots reject oversized base64 payloads before decoding or writing', () => withTempDir(async screenshots => {
  const adapter = await connectAdapter(new FakeCdpConnection({ screenshotData: 'A'.repeat(50 * 1024 * 1024 + 1) }), screenshots)
  const refId = refIdOf(await adapter.open({ url: 'https://example.test', waitMs: 0 }))
  await expect(adapter.screenshot(refId, { fullPage: true })).rejects.toThrow('base64 capture limit')
  expect(await Bun.file(join(screenshots, `${refId}.png`)).exists()).toBeFalse()
  await adapter.close()
}, 'xerxes-cdp-hardening-'))

test('CDP screenshots refuse a symlink at the final screenshot path', () => withTempDir(async root => {
  const screenshots = join(root, 'screenshots'); const outside = join(root, 'outside.png'); const escaped = join(screenshots, 'capture.png')
  await Bun.write(join(screenshots, '.keep'), ''); await Bun.write(outside, 'do-not-overwrite'); await symlink(outside, escaped)
  const adapter = await connectAdapter(new FakeCdpConnection(), screenshots)
  const page = await adapter.open({ url: 'https://example.test', waitMs: 0 })
  await expect(adapter.screenshot(refIdOf(page), { fullPage: false, path: escaped })).rejects.toThrow('screenshot path must not be a symbolic link')
  expect(await Bun.file(outside).text()).toBe('do-not-overwrite')
  await adapter.close()
}, 'xerxes-cdp-hardening-'))

test('CDP screenshots refuse a symlinked screenshot directory and keep the directory private', () => withTempDir(async root => {
  const realDir = join(root, 'real'); const linkedDir = join(root, 'linked')
  await Bun.write(join(realDir, '.keep'), ''); await symlink(realDir, linkedDir)
  const adapter = await connectAdapter(new FakeCdpConnection(), linkedDir)
  await expect(adapter.screenshot(refIdOf(await adapter.open({ url: 'https://example.test', waitMs: 0 })), { fullPage: false })).rejects.toThrow('not a real directory')
  await adapter.close()

  const safe = await connectAdapter(new FakeCdpConnection(), join(root, 'safe'))
  const captured = await safe.screenshot(refIdOf(await safe.open({ url: 'https://example.test', waitMs: 0 })), { fullPage: false })
  expect(await Bun.file(captured.path).exists()).toBeTrue()
  await safe.close()
}, 'xerxes-cdp-hardening-'))
