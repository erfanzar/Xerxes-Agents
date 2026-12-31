// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { spawn } from 'node:child_process'
import { mkdtemp, realpath, rm } from 'node:fs/promises'
import { Readable, Writable } from 'node:stream'
import { FACTORY_PREVIEW_JOURNEYS as messages, FACTORY_PREVIEW_VIEWPORT as viewport, isFactoryPreviewPath, type FactoryPreviewEvidence } from '../client/factoryPreview.js'
import { isRecord } from '../core/parse.js'
import { validateCaptureImage } from '../hub/supervisor/abilities/captureImage.js'

interface PreviewInput {
  readonly preview: { readonly path: string; readonly content: string }
  readonly reviewId: string
  readonly signal: AbortSignal
}
interface Frame { width: number; height: number; contentWidth: number; pngBase64: string }
type Renderer = (html: string, signal: AbortSignal) => Promise<Frame>

const tags = new Set(('html head title meta style body header footer nav main aside article section div span p h1 h2 h3 h4 h5 h6 '
  + 'br hr b strong i em small mark sub sup u s pre code blockquote ol ul li dl dt dd table caption thead tbody tfoot tr th td '
  + 'figure figcaption time a button fieldset legend label input select option textarea details summary progress meter').split(' '))
const attrs = new Set(('class id title lang dir role style hidden name content charset type value placeholder disabled checked '
  + 'selected readonly min max step rows cols colspan rowspan for open tabindex required').split(' '))
const resourceCss = /[\\&]|\/\*|@(?:import|font-face|namespace)|(?:url|image|image-set|src|paint|local)\s*\(/i
const policy = `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'none'; base-uri 'none'; form-action 'none'">`

// Admission is intentionally narrower than the browser's parser. CSP, script
// disablement, offline mode and OS isolation are independent of this check.
function staticDocument({ path, content }: PreviewInput['preview']): string | undefined {
  if (!/\.html?$/i.test(path) || !content.trim() || content.includes('\0') || content.length > 100_000
    || Buffer.byteLength(content) > 100_000 || !content.isWellFormed()) return
  let allowed = true, count = 0, css = ''
  try {
    new HTMLRewriter().on('*', { element(el) {
      if (!tags.has(el.tagName) || ++count > 2500) allowed = false
      for (const [key, value] of el.attributes) {
        const name = key.toLowerCase()
        if (!attrs.has(name) && !/^(?:aria|data)-[\w-]+$/.test(name)) allowed = false
        if (name === 'style' && resourceCss.test(value)) allowed = false
        if (name === 'type' && el.tagName === 'input' && !/^(text|checkbox|radio|button|number|range)$/i.test(value)) allowed = false
      }
    } }).on('style', { text(chunk) { css += chunk.text } }).transform(content)
  } catch { return }
  if (allowed && count && !resourceCss.test(css)) return `<!doctype html>${policy}${content}`
}

function unavailable(): never { throw new Error('Isolated browser capture unavailable') }

/** The only DevTools transport is a private, explicitly created child pipe.
 * No listener, ambient endpoint, BrowserManager session or Runtime.evaluate. */
export async function captureFactoryFrame(writer: Writable, reader: Readable, html: string, signal: AbortSignal): Promise<Frame> {
  let id = 0, partial = '', sessionId: string | undefined, failed = false
  let pending: { resolve: (value: Record<string, unknown>) => void; reject: (reason: Error) => void } | undefined
  const stop = () => { failed = true; pending?.reject(new Error('Preview pipe closed')); pending = undefined }
  const receive = (bytes: Buffer) => {
    partial += bytes.toString('utf8')
    if (partial.length > 512 * 1024) return stop()
    const frames = partial.split('\0'); partial = frames.pop() ?? ''
    for (const text of frames) {
      let msg: unknown
      try { msg = JSON.parse(text) } catch { return stop() }
      if (!isRecord(msg)) return stop()
      if (msg.method === 'Network.requestWillBeSent' || msg.method === 'Inspector.detached') return stop()
      if (msg.id === undefined) continue
      if (!pending || msg.id !== id || msg.sessionId !== sessionId || !isRecord(msg.result) || msg.error) return stop()
      pending.resolve(msg.result); pending = undefined
    }
  }
  const send = (method: string, params: Record<string, unknown> = {}) => new Promise<Record<string, unknown>>((resolve, reject) => {
    if (failed || signal.aborted) unavailable()
    pending = { resolve, reject }
    writer.write(JSON.stringify({ id: ++id, method, params, sessionId }) + '\0')
  })
  signal.addEventListener('abort', stop, { once: true })
  reader.on('data', receive).once('end', stop).once('close', stop).once('error', stop)
  writer.once('error', stop).once('close', stop)
  try {
    const { targetId } = await send('Target.createTarget', { url: 'about:blank' })
    if (typeof targetId !== 'string' || !targetId) unavailable()
    const attached = await send('Target.attachToTarget', { targetId, flatten: true })
    if (typeof attached.sessionId !== 'string' || !attached.sessionId) unavailable()
    sessionId = attached.sessionId
    await send('Emulation.setScriptExecutionDisabled', { value: true })
    await send('Emulation.setDeviceMetricsOverride', { ...viewport, mobile: false, deviceScaleFactor: 1 })
    await send('Network.enable')
    await send('Network.setBlockedURLs', { urls: ['*'] })
    await send('Network.emulateNetworkConditions', { offline: true, latency: 0, downloadThroughput: 0, uploadThroughput: 0 })
    const frame = async () => {
      const { frameTree } = await send('Page.getFrameTree')
      if (!isRecord(frameTree) || !isRecord(frameTree.frame) || frameTree.frame.url !== 'about:blank'
        || typeof frameTree.frame.id !== 'string' || !frameTree.frame.id
        || (frameTree.childFrames !== undefined && (!Array.isArray(frameTree.childFrames) || frameTree.childFrames.length !== 0))) unavailable()
      return frameTree.frame.id
    }
    const frameId = await frame()
    await send('Page.setDocumentContent', { frameId, html })
    const { cssContentSize, cssLayoutViewport } = await send('Page.getLayoutMetrics')
    if (!isRecord(cssContentSize) || typeof cssContentSize.width !== 'number' || !isRecord(cssLayoutViewport)
      || typeof cssLayoutViewport.clientWidth !== 'number' || typeof cssLayoutViewport.clientHeight !== 'number') unavailable()
    const { data } = await send('Page.captureScreenshot', { format: 'png', fromSurface: true, captureBeyondViewport: false })
    if (typeof data !== 'string' || await frame() !== frameId || failed) unavailable()
    return { width: cssLayoutViewport.clientWidth, height: cssLayoutViewport.clientHeight, contentWidth: cssContentSize.width, pngBase64: data }
  } finally {
    signal.removeEventListener('abort', stop)
    reader.off('data', receive).destroy(); writer.destroy()
  }
}

// Fixed test installations only. Never fall back to the owner's browser, a
// project executable, a project-configured flag, an unsandboxed run, or PATH.
function launchPlan(temp: string): string[] {
  const args = ['--headless', '--remote-debugging-pipe', `--user-data-dir=${temp}/profile`, '--no-first-run',
    '--disable-extensions', '--disable-background-networking', '--disable-component-update', '--disable-sync',
    '--disable-default-apps', '--disable-breakpad', '--disable-gpu', '--mute-audio', '--hide-scrollbars',
    '--password-store=basic', '--use-mock-keychain', '--disable-javascript', 'about:blank']
  if (process.platform === 'darwin') {
    const bundle = '/Applications/Google Chrome for Testing.app'
    const policy = [
      '(version 1)', '(allow default)', '(deny network*)', '(deny file-read*)', '(deny file-write*)', '(deny mach-lookup)',
      '(deny process-info*)', '(allow process-info* (target self))', '(deny signal)', '(allow signal (target self))',
      `(allow file-read* (literal "/") (subpath "/System") (subpath "/usr/lib") (subpath "/usr/share") (subpath "${bundle}")`,
      ' (literal "/dev/random") (literal "/dev/urandom") (literal "/private/etc/localtime"))',
      `(allow file-read* file-write* (subpath "${temp}") (literal "/dev/null"))`,
    ].join('\n')
    return ['/usr/bin/sandbox-exec', '-p', policy, `${bundle}/Contents/MacOS/Google Chrome for Testing`, ...args]
  }
  if (process.platform === 'linux') {
    return ['/usr/bin/bwrap', '--unshare-all', '--die-with-parent', '--dev', '/dev', '--proc', '/proc', '--tmpfs', '/tmp',
      ...['/lib', '/lib64', '/usr/lib', '/usr/lib64', '/usr/share/fonts', '/etc/fonts', '/etc/ld.so.cache'].flatMap(p => ['--ro-bind-try', p, p]),
      '--dir', temp, '--chdir', temp, '--', '/usr/lib/chromium/chromium-headless-shell', ...args]
  }
  unavailable()
}

async function render(html: string, signal: AbortSignal): Promise<Frame> {
  signal.throwIfAborted()
  const temp = await mkdtemp(process.platform === 'darwin' ? '/private/tmp/xerxes-preview-' : '/tmp/xerxes-preview-')
  try {
    if (await realpath(temp) !== temp) unavailable()
    const [launcher, ...args] = launchPlan(temp)
    signal.throwIfAborted()
    if (!launcher) unavailable()
    const child = spawn(launcher, args, { cwd: temp, detached: true, stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'],
      env: { HOME: temp, TMPDIR: temp, XDG_CACHE_HOME: temp, XDG_CONFIG_HOME: temp, LANG: 'en_US.UTF-8' } })
    const exited = new Promise<void>(resolve => { child.once('error', () => resolve()); child.once('exit', () => resolve()) })
    try {
      const [, , , writer, reader] = child.stdio
      if (!(writer instanceof Writable) || !(reader instanceof Readable)) unavailable()
      return await captureFactoryFrame(writer, reader, html, signal)
    } finally {
      if (child.pid && child.exitCode === null && child.signalCode === null) {
        try { process.kill(-child.pid, 'SIGKILL') } catch (e) { if (!isRecord(e) || e.code !== 'ESRCH') throw e }
      }
      await exited
    }
  } finally { await rm(temp, { recursive: true, force: true, maxRetries: 2 }) }
}

export function createFactoryPreviewCapture(renderer: Renderer, timeoutMs = 12_000) {
  return async ({ preview, reviewId, signal }: PreviewInput): Promise<FactoryPreviewEvidence> => {
    signal.throwIfAborted()
    if (!isFactoryPreviewPath(preview.path) || !/^[a-f0-9]{64}$/.test(reviewId)) throw new Error('Invalid preview identity')
    const base = { reviewId, path: preview.path, viewport }
    const html = staticDocument(preview)
    if (!html) return { ...base, status: 'unavailable', journey: messages.unsupported }
    const deadline = new AbortController(), timer = setTimeout(() => deadline.abort(), timeoutMs)
    timer.unref?.()
    const bounded = AbortSignal.any([signal, deadline.signal])
    try {
      const frame = await renderer(html, bounded)
      bounded.throwIfAborted()
      if (frame.width !== viewport.width || frame.height !== viewport.height || !Number.isFinite(frame.contentWidth)
        || frame.contentWidth <= 0 || frame.pngBase64.length > 349_528) unavailable()
      const image = validateCaptureImage({ kind: 'xerxes-ui-capture/v1', view_id: reviewId.slice(0, 32), mime: 'image/png', ...viewport,
        captured_at: Date.now(), sha256: new Bun.CryptoHasher('sha256').update(Buffer.from(frame.pngBase64, 'base64')).digest('hex'), png_base64: frame.pngBase64 })
      const pngBase64 = image.imageUrl.slice('data:image/png;base64,'.length)
      const { decode } = await import('fast-png')
      const { data, channels } = decode(Buffer.from(pngBase64, 'base64'))
      bounded.throwIfAborted()
      let uniform = true
      for (let i = channels; i < data.length; i++) if (data[i] !== data[i % channels]) { uniform = false; break }
      if (uniform || frame.contentWidth > viewport.width) return { ...base, status: 'failed', journey: messages.failed }
      return { ...base, status: 'passed', journey: messages.passed, pngBase64 }
    } catch {
      signal.throwIfAborted()
      return { ...base, status: 'unavailable', journey: deadline.signal.aborted ? messages.timeout : messages.unavailable }
    } finally { clearTimeout(timer) }
  }
}

/** Invoke only after explicit owner opt-in for this reviewed target. */
export const captureFactoryPreview = createFactoryPreviewCapture(render)
