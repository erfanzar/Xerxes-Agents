// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { PassThrough } from 'node:stream'
import { encode } from 'fast-png'
import { parseFactoryPreviewEvidence } from '../src/client/factoryPreview.js'
import { captureFactoryFrame, captureFactoryPreview, createFactoryPreviewCapture } from '../src/daemon/factoryPreview.js'

const reviewId = 'a'.repeat(64)
const preview = { path: 'web/index.html', content: '<!doctype html><html><head><meta charset="utf-8"><style>h1 {color: blue}</style></head><body><h1>Offline</h1></body></html>' }
const input = { reviewId, preview, signal: new AbortController().signal }
const viewport = { width: 1280, height: 900 }
function frame(blank = false) {
  const data = new Uint8Array(viewport.width * viewport.height * 3)
  if (!blank) data.fill(255, 0, 3000)
  return { ...viewport, contentWidth: viewport.width, pngBase64: Buffer.from(encode({ ...viewport, channels: 3, data })).toString('base64') }
}

test('offline HTML evidence is patch-bound, viewport-specific and makes no interaction claim', async () => {
  let document = ''
  const capture = createFactoryPreviewCapture(async html => { document = html; return frame() })
  const evidence = await capture(input)
  expect(document).toContain("default-src 'none'")
  expect(document).toContain("script-src 'none'")
  expect(document.indexOf('Content-Security-Policy')).toBeLessThan(document.indexOf('<h1>Offline'))
  expect(evidence).toMatchObject({ reviewId, path: preview.path, status: 'passed', viewport })
  expect(evidence.journey).toMatch(/static.*overflow/i)
  expect(evidence.pngBase64).toStartWith('iVBORw0KGgo')
  expect(parseFactoryPreviewEvidence(evidence)).toEqual(evidence)
  for (const change of [
    { reviewId: 'wrong' }, { path: '../secret.html' }, { status: 'failed' }, { journey: 'Clicked save' },
    { pngBase64: 'file:///x' }, { pngBase64: 'iVBORw0KGgo=' }, { pngBase64: 'A'.repeat(350_000) },
    { pngBase64: undefined }, { viewport: { ...viewport, width: 390 } }, { endpoint: 'ws://localhost' },
  ]) expect(parseFactoryPreviewEvidence({ ...evidence, ...change })).toBeUndefined()
})

test('active, external, local, and unsupported targets never reach the browser', async () => {
  let called = 0
  const capture = createFactoryPreviewCapture(async () => { called++; return frame() })
  for (const content of [
    '<script>alert(1)</script>', '<div onclick="alert(1)">Test</div>', '<iframe srcdoc="test"></iframe>',
    '<img src="https://invalid.test/">', '<link rel="dns-prefetch" href="//invalid.test">',
    '<a href="file:///tmp/x">file</a>', '<meta http-equiv="refresh" content="0;url=https://invalid.test">',
    '<style>@import "//invalid.test"</style>', '<style>div{background:u\\72l(//invalid.test)}</style>',
    '<p style="background:ur&#108;(file:///tmp/private)">Hello</p>', '<svg><use href="#x"/></svg>', 'a'.repeat(100_001),
  ]) {
    const result = await capture({ ...input, preview: { ...preview, content } })
    expect(result.status).toBe('unavailable')
    expect(result.pngBase64).toBeUndefined()
    expect(parseFactoryPreviewEvidence(result)).toEqual(result)
  }
  expect((await capture({ ...input, preview: { ...preview, path: 'component.tsx' } })).status).toBe('unavailable')
  expect(called).toBe(0)
})

test('missing browser does not expose host errors, and blank or overflowing layouts do not pass', async () => {
  const absent = createFactoryPreviewCapture(async () => { throw new Error('private path') })
  const unavailable = await absent(input)
  expect(unavailable.status).toBe('unavailable')
  expect(JSON.stringify(unavailable)).not.toContain('private path')
  expect(parseFactoryPreviewEvidence(unavailable)).toEqual(unavailable)
  const rendered = frame()
  for (const result of [frame(true), { ...rendered, contentWidth: 1281 }]) {
    const failed = await createFactoryPreviewCapture(async () => result)(input)
    expect(failed.status).toBe('failed')
    expect(failed.pngBase64).toBeUndefined()
    expect(parseFactoryPreviewEvidence(failed)).toEqual(failed)
  }
  for (const bad of [{ ...rendered, width: 390 }, { ...rendered, pngBase64: 'not a png' }]) {
    expect((await createFactoryPreviewCapture(async () => bad)(input)).status).toBe('unavailable')
  }
})

test('abort before launch, cancellation during rendering, and timeout release the fixture', async () => {
  await expect(captureFactoryPreview({ ...input, signal: AbortSignal.abort() })).rejects.toMatchObject({ name: 'AbortError' })
  for (const cancel of [true, false]) {
    const owner = new AbortController()
    let closed = false
    const capture = createFactoryPreviewCapture(async (_html, signal) => new Promise((_resolve, reject) => {
      signal.addEventListener('abort', () => { closed = true; reject(signal.reason) }, { once: true })
      if (cancel) owner.abort()
    }), 25)
    const promise = capture({ ...input, signal: owner.signal })
    if (cancel) await expect(promise).rejects.toMatchObject({ name: 'AbortError' })
    else expect((await promise).status).toBe('unavailable')
    expect(closed).toBe(true)
  }
})

test('private headless pipe fixture requires offline execution before markup, rejects network activity and closes both ends', async () => {
  const screenshot = frame().pngBase64
  for (const mode of ['static', 'request', 'stall'] as const) {
    const writer = new PassThrough(), reader = new PassThrough()
    const methods: string[] = []
    writer.on('data', (bytes: Buffer) => {
      const { id, method, params, sessionId } = JSON.parse(bytes.toString().slice(0, -1))
      methods.push(method)
      let result: unknown = {}
      if (method === 'Target.createTarget') {
        expect(params.url).toBe('about:blank')
        result = { targetId: 'fixture' }
      } else if (method === 'Target.attachToTarget') result = { sessionId: 'disposable' }
      else if (method === 'Emulation.setScriptExecutionDisabled') expect(params.value).toBe(true)
      else if (method === 'Network.setBlockedURLs') expect(params.urls).toEqual(['*'])
      else if (method === 'Network.emulateNetworkConditions') expect(params.offline).toBe(true)
      else if (method === 'Page.getFrameTree') result = { frameTree: { frame: { id: 'main', url: 'about:blank' }, childFrames: [] } }
      else if (method === 'Page.setDocumentContent') {
        expect(params.html).toContain("script-src 'none'")
        expect(methods).toContain('Emulation.setScriptExecutionDisabled')
        expect(methods).toContain('Network.setBlockedURLs')
        expect(methods).toContain('Network.emulateNetworkConditions')
        if (mode === 'stall') return
        if (mode === 'request') { reader.write('{"method":"Network.requestWillBeSent"}\0'); return }
      } else if (method === 'Page.getLayoutMetrics') {
        result = { cssContentSize: viewport, cssLayoutViewport: { clientWidth: viewport.width, clientHeight: viewport.height } }
      } else if (method === 'Page.captureScreenshot') result = { data: screenshot }
      const reply = JSON.stringify({ id, result, sessionId })
      reader.write(reply.slice(0, 10)); reader.write(reply.slice(10) + '\0')
    })
    const capture = createFactoryPreviewCapture((html, signal) => captureFactoryFrame(writer, reader, html, signal), mode === 'stall' ? 25 : 1000)
    const result = await capture(input)
    expect(result.status).toBe(mode === 'static' ? 'passed' : 'unavailable')
    expect(methods).toContain('Page.setDocumentContent')
    expect(methods.includes('Page.captureScreenshot')).toBe(mode === 'static')
    expect(methods.some(method => /^(Runtime|Input)\./.test(method))).toBe(false)
    expect(writer.destroyed && reader.destroyed).toBe(true)
    if (mode === 'stall') expect(result.journey).toContain('timed out')
  }
})
