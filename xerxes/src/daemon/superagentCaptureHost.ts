// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { BunCdpConnectionFactory, type CdpConnection, type CdpConnectionFactory } from '../operators/cdpBrowser.js'
import { validateCaptureImage, type CaptureImage } from '../hub/supervisor/abilities/captureImage.js'
import type { DaemonRuntime } from './runtime.js'
import { openWorkspaceCapturePage } from './superagentCapturePage.js'

interface CaptureHostOptions {
  readonly runtime: Pick<DaemonRuntime, 'listSessions'>; readonly root: string
  readonly sourceMachine: string; readonly browserMachine: string; readonly endpoint: string; readonly targetId: string
  readonly enabled: boolean; readonly allowViewNavigation: boolean; readonly current: () => boolean; readonly now: () => number
  readonly connectionFactory?: CdpConnectionFactory
  readonly admit: (image: CaptureImage, view: { readonly root: string; readonly viewId: string }, signal?: AbortSignal) => Promise<void>
}

const VALID_WIDTHS = new Set([390, 768, 1280, 1440])
const FATAL_TARGET_EVENTS = new Set(['Target.targetDestroyed', 'Target.targetCrashed'])
const FATAL_PAGE_EVENTS = new Set(['Inspector.detached', 'Inspector.targetCrashed', 'Page.frameDetached', 'Page.frameAttached', 'Page.javascriptDialogOpening'])
const ARMED_NAV_EVENTS = new Set(['Page.frameNavigated', 'Page.frameStartedNavigating', 'Page.navigatedWithinDocument', 'DOM.documentUpdated'])
function record(value: unknown): value is Record<string, unknown> { return typeof value === 'object' && value !== null && !Array.isArray(value) }
function unavailable(): never { throw new Error('Workspace capture unavailable, cancelled or authority changed') }

/** Captures only its owned inert task-summary page. It is not a screenshot of the ordinary desktop/mobile app. */
export function createWorkspaceCaptureHost(options: CaptureHostOptions) {
  const { runtime, root, sourceMachine, browserMachine, endpoint, targetId, enabled, allowViewNavigation, current, now, admit } = options
  const factory = options.connectionFactory ?? new BunCdpConnectionFactory()
  let busy = false, previousUrl: string | undefined
  return async (width: number, signal?: AbortSignal) => {
    if (typeof sourceMachine !== 'string' || !sourceMachine || browserMachine !== sourceMachine || enabled !== true || allowViewNavigation !== true || typeof admit !== 'function' || !targetId || !VALID_WIDTHS.has(width) || busy) unavailable()
    let address: URL
    try { address = new URL(endpoint) } catch { return unavailable() }
    if ((address.protocol !== 'ws:' && address.protocol !== 'wss:') || (address.hostname !== '127.0.0.1' && address.hostname !== '[::1]')
      || address.username || address.password || address.search || address.hash || !address.pathname.startsWith('/devtools/browser/')) unavailable()
    busy = true
    const deadline = new AbortController(), timer = setTimeout(() => deadline.abort(), 10_000)
    timer.unref?.()
    const bounded = AbortSignal.any([deadline.signal, ...(signal === undefined ? [] : [signal])])
    let connection: CdpConnection | undefined, page: ReturnType<typeof openWorkspaceCapturePage> | undefined
    let sessionId: string | undefined, frameId: string | undefined, armed = false, closing: Promise<void> | undefined
    const loaded = new Set<string>()
    let loadChanged = (): void => {}
    const live = (): void => { if (bounded.aborted || !current() || (page !== undefined && !page.current())) unavailable() }
    const cleanup = (): Promise<void> => {
      page?.close()
      if (closing !== undefined) return closing
      if (connection === undefined) return Promise.resolve()
      const owned = connection
      return (closing = (async () => { try { await owned.close() } catch { unavailable() } })())
    }
    const work = (async () => {
      live()
      connection = await factory.connect(endpoint, { signal: bounded, maxMessageBytes: 384 * 1024, onEvent(event) {
        if ((event.method === 'Target.detachedFromTarget' && (event.params.sessionId === sessionId || event.params.targetId === targetId))
          || (FATAL_TARGET_EVENTS.has(event.method) && event.params.targetId === targetId)) { deadline.abort(); return }
        if (event.sessionId !== sessionId || sessionId === undefined) return
        if (event.method === 'Page.lifecycleEvent' && event.params.name === 'load' && event.params.frameId === frameId && typeof event.params.loaderId === 'string') {
          if (loaded.size >= 8) { deadline.abort(); return }
          loaded.add(event.params.loaderId); loadChanged(); return
        }
        if (FATAL_PAGE_EVENTS.has(event.method) || (armed && ARMED_NAV_EVENTS.has(event.method))) deadline.abort()
      } })
      live()
      const target = await connection.command('Target.getTargetInfo', { targetId }); live()
      if (!record(target) || !record(target.targetInfo) || target.targetInfo.targetId !== targetId || target.targetInfo.type !== 'page'
        || (target.targetInfo.url !== 'about:blank' && target.targetInfo.url !== previousUrl)) unavailable()
      const attached = await connection.command('Target.attachToTarget', { targetId, flatten: true }); live()
      if (!record(attached) || typeof attached.sessionId !== 'string' || !attached.sessionId) unavailable()
      sessionId = attached.sessionId
      const cmd = async (method: string, params: Readonly<Record<string, unknown>> = {}): Promise<unknown> => { live(); const r = await connection?.command(method, params, sessionId); live(); return r }
      const frame = async (url: string): Promise<void> => {
        const tree = await cmd('Page.getFrameTree')
        if (!record(tree) || !record(tree.frameTree) || !record(tree.frameTree.frame) || typeof tree.frameTree.frame.id !== 'string'
          || tree.frameTree.frame.url !== url || (frameId !== undefined && tree.frameTree.frame.id !== frameId)
          || (Array.isArray(tree.frameTree.childFrames) && tree.frameTree.childFrames.length > 0)) unavailable()
        frameId = tree.frameTree.frame.id
      }
      await cmd('Page.enable'); await cmd('Page.setLifecycleEventsEnabled', { enabled: true })
      await frame(String(target.targetInfo.url)); await cmd('Network.setBypassServiceWorker', { bypass: true })
      page = openWorkspaceCapturePage(runtime, root, now(), bounded); previousUrl = page.url
      const nav = await cmd('Page.navigate', { url: page.url })
      if (!record(nav) || nav.frameId !== frameId || typeof nav.loaderId !== 'string' || nav.errorText !== undefined) unavailable()
      const loader = nav.loaderId
      if (!loaded.has(loader)) await new Promise<void>((resolve, reject) => {
        const clean = (): void => { bounded.removeEventListener('abort', stop); loadChanged = () => {} }
        const stop = (): void => { clean(); reject(new Error('Workspace capture load cancelled')) }
        loadChanged = () => { if (loaded.has(loader)) { clean(); resolve() } }
        bounded.addEventListener('abort', stop, { once: true })
        if (bounded.aborted) stop(); else loadChanged()
      })
      live(); await frame(page.url)
      const identity = async (): Promise<void> => {
        const doc = await cmd('DOM.getDocument', { depth: 0 })
        if (!record(doc) || !record(doc.root) || typeof doc.root.nodeId !== 'number') unavailable()
        const marker = await cmd('DOM.querySelector', { nodeId: doc.root.nodeId, selector: 'meta[name="xerxes-capture-view"]' })
        if (!record(marker) || typeof marker.nodeId !== 'number' || marker.nodeId <= 0) unavailable()
        const attrs = await cmd('DOM.getAttributes', { nodeId: marker.nodeId })
        if (!record(attrs) || !Array.isArray(attrs.attributes)) unavailable()
        const at = attrs.attributes.indexOf('content')
        if (at < 0 || at % 2 !== 0 || attrs.attributes[at + 1] !== page?.viewId) unavailable()
      }
      await identity(); await cmd('Emulation.setDeviceMetricsOverride', { width, height: 900, deviceScaleFactor: 1, mobile: false })
      armed = true
      const captured = await cmd('Page.captureScreenshot', { format: 'png', fromSurface: true, captureBeyondViewport: false, clip: { x: 0, y: 0, width, height: 900, scale: 1 } })
      await frame(page.url); await identity()
      if (!record(captured) || typeof captured.data !== 'string' || captured.data.length > 349528) unavailable()
      const raw = { kind: 'xerxes-ui-capture/v1', view_id: page.viewId, mime: 'image/png', width, height: 900, captured_at: now(), sha256: new Bun.CryptoHasher('sha256').update(Buffer.from(captured.data, 'base64')).digest('hex'), png_base64: captured.data }
      const image = validateCaptureImage(raw)
      await admit(image, Object.freeze({ root: page.root, viewId: page.viewId }), bounded); live()
      return Object.freeze({ ...raw, sha256: image.sha256, png_base64: image.imageUrl.slice('data:image/png;base64,'.length) })
    })()
    const operation = work.finally(cleanup)
    let cancel = (): void => {}
    const cancelled = new Promise<never>((_r, reject) => { cancel = () => reject(new Error('Workspace capture unavailable, cancelled or authority changed')); bounded.addEventListener('abort', cancel, { once: true }); if (bounded.aborted) cancel() })
    try { return await Promise.race([operation, cancelled]) }
    catch { unavailable() }
    finally { clearTimeout(timer); bounded.removeEventListener('abort', cancel); void cleanup().catch(() => {}); void operation.then(() => { busy = false }, () => { busy = false }) }
  }
}
