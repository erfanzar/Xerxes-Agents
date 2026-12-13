// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { session as electronSession, shell, WebContentsView, type BrowserWindow, type Session } from 'electron'

import { isRecord } from '../../core/parse.js'
import { planBrowserViewPlacement, type BrowserViewSize } from './browserTabPlacement.js'
import { resolveSuspendedBrowserUrl } from './perfHygiene.js'
import { browserLoadError, browserUrl, type RemoteNetwork } from './remoteNetwork.js'

export interface BrowserState {
  readonly url: string; readonly title: string; readonly loading: boolean
  readonly canGoBack: boolean; readonly canGoForward: boolean; readonly via: string | null; readonly error?: string
}
export interface BrowserBounds { readonly x: number; readonly y: number; readonly width: number; readonly height: number }
export interface BrowserTabOptions { readonly hiddenSuspendMs?: number }
export const DEFAULT_BROWSER_HIDDEN_SUSPEND_MS = 90_000
let partitions = 0

export class BrowserTab {
  private view: WebContentsView | null = null; private bounds: BrowserBounds | null = null
  private shown = false; private hostHidden = false; private attached = false; private viewVisible = false
  private lastPaintedSize: BrowserViewSize | null = null
  private repaintTimer: ReturnType<typeof setTimeout> | undefined; private suspendTimer: ReturnType<typeof setTimeout> | undefined
  private error: string | undefined; private closed = false; private generation = 0
  private routeSetup: Promise<WebContentsView> | undefined; private proxyPort: number | undefined
  private retryUrl = ''; private suspendedUrl = ''; private suspendedTitle = ''; private readonly hiddenSuspendMs: number

  constructor(
    private readonly window: BrowserWindow, private readonly network: () => RemoteNetwork | null,
    private readonly publish: (state: BrowserState) => void, options: BrowserTabOptions = {},
  ) { this.hiddenSuspendMs = Math.max(0, options.hiddenSuspendMs ?? DEFAULT_BROWSER_HIDDEN_SUSPEND_MS) }

  private async ensure(): Promise<WebContentsView> {
    if (this.closed || this.window.isDestroyed()) throw new Error('The window is closed')
    if (this.routeSetup) return this.routeSetup
    const setup = this.prepare(this.generation); this.routeSetup = setup
    try { return await setup } finally { if (this.routeSetup === setup) this.routeSetup = undefined }
  }

  private async prepare(generation: number): Promise<WebContentsView> {
    const network = this.network()
    const stillCurrent = () => { if (generation !== this.generation || network !== this.network() || this.closed || this.window.isDestroyed()) throw new Error('The Browser workspace changed; open the address again') }
    const existing = this.view && !this.view.webContents.isDestroyed() ? this.view : null
    const port = network ? await network.socksPort() : undefined; stillCurrent()
    const ses: Session = existing?.webContents.session ?? electronSession.fromPartition(`xerxes-browser-${process.pid}-${++partitions}`)
    if (port !== undefined && (!existing || this.proxyPort !== port)) {
      await ses.setProxy({ mode: 'fixed_servers', proxyRules: `socks5://127.0.0.1:${port}`, proxyBypassRules: '<-loopback>' }); stillCurrent()
      if (existing) { await ses.closeAllConnections(); stillCurrent() }
    }
    this.proxyPort = port
    if (existing) return existing
    ses.setPermissionRequestHandler((_c, _p, cb) => cb(false)); ses.setPermissionCheckHandler(() => false); ses.on('will-download', e => e.preventDefault())
    const view = new WebContentsView({ webPreferences: {
      session: ses, sandbox: true, contextIsolation: true, backgroundThrottling: true, enableWebSQL: false,
      nodeIntegration: false, nodeIntegrationInSubFrames: false, webviewTag: false, safeDialogs: true, spellcheck: false,
    } })
    const contents = view.webContents
    if (network) contents.setWebRTCIPHandlingPolicy('disable_non_proxied_udp')
    contents.setWindowOpenHandler(({ url }) => { if (/^https?:/i.test(url)) void contents.loadURL(url); return { action: 'deny' } })
    contents.on('will-navigate', (e, url) => { if (!/^https?:/i.test(url)) e.preventDefault() })
    const active = () => this.view === view && !this.closed, send = () => { if (active()) this.emit() }
    contents.on('did-start-loading', () => { if (active()) { this.error = undefined; this.place(); send() } })
    contents.on('did-stop-loading', send); contents.on('did-navigate-in-page', send); contents.on('page-title-updated', send)
    contents.on('did-navigate', (_e, url) => { if (active() && /^https?:\/\//i.test(url)) this.retryUrl = ''; send() })
    contents.on('did-fail-load', (_e, code, desc, url, mainFrame) => {
      if (!active() || !mainFrame || code === -3) return
      if (/^https?:\/\//i.test(url)) this.retryUrl = url
      this.error = browserLoadError(code, desc, url, this.network()?.label ?? null); this.place(); send()
    })
    contents.on('render-process-gone', () => { this.error = 'The page crashed; reload it'; send() })
    this.view = view; this.place(); return view
  }

  state(): BrowserState {
    const c = this.view && !this.view.webContents.isDestroyed() ? this.view.webContents : null
    return {
      url: this.retryUrl || c?.getURL() || this.suspendedUrl, title: c?.getTitle() ?? this.suspendedTitle,
      loading: c?.isLoading() ?? false, canGoBack: c?.navigationHistory.canGoBack() ?? false,
      canGoForward: c?.navigationHistory.canGoForward() ?? false, via: this.network()?.label ?? null, ...(this.error ? { error: this.error } : {}),
    }
  }

  private emit(): void { if (!this.closed) this.publish(this.state()) }
  private clearTimers(): void { clearTimeout(this.suspendTimer); this.suspendTimer = undefined; clearTimeout(this.repaintTimer); this.repaintTimer = undefined }
  private scheduleSuspend(): void {
    if (this.closed || !this.view || this.hiddenSuspendMs <= 0 || this.suspendTimer !== undefined) return
    this.suspendTimer = setTimeout(() => { this.suspendTimer = undefined; if (!this.shown || this.hostHidden || !this.bounds || this.error) this.suspend() }, this.hiddenSuspendMs); this.suspendTimer.unref?.()
  }

  async open(input: unknown): Promise<BrowserState> {
    const url = browserUrl(String(input ?? '')), generation = this.generation
    clearTimeout(this.suspendTimer); this.suspendTimer = undefined
    this.suspendedUrl = ''; this.suspendedTitle = ''; this.retryUrl = url; this.error = undefined
    try {
      const view = await this.ensure()
      if (view !== this.view || generation !== this.generation) throw new Error('The Browser workspace changed; open the address again')
      void view.webContents.loadURL(url).catch(() => {})
    } finally { if (generation === this.generation) this.emit() }
    return this.state()
  }

  async navigate(action: 'back' | 'forward' | 'reload' | 'stop'): Promise<BrowserState> {
    const c = this.view?.webContents
    if (action === 'reload' && (this.retryUrl || (!c && this.suspendedUrl))) return this.open(this.retryUrl || this.suspendedUrl)
    if (!c || c.isDestroyed()) return this.state()
    if (action === 'stop') { c.stop(); return this.state() }
    if ((action === 'back' && !c.navigationHistory.canGoBack()) || (action === 'forward' && !c.navigationHistory.canGoForward())) return this.state()
    const view = await this.ensure()
    if (view !== this.view || view.webContents !== c) return this.state()
    this.retryUrl = ''
    if (action === 'reload') c.reload(); else if (action === 'back') c.navigationHistory.goBack(); else c.navigationHistory.goForward()
    return this.state()
  }

  private restoreOrPlace(): void {
    if (this.shown && !this.hostHidden && !this.view && !this.routeSetup && this.suspendedUrl && !this.closed) { void this.open(this.suspendedUrl).catch(() => {}); return }
    this.place()
  }

  setBounds(value: unknown): void {
    const r = isRecord(value) ? value : null
    const ok = r && (['x', 'y', 'width', 'height'] as const).every(k => typeof r[k] === 'number' && Number.isFinite(r[k] as number))
    this.bounds = ok ? { x: Math.round(r.x as number), y: Math.round(r.y as number), width: Math.max(0, Math.round(r.width as number)), height: Math.max(0, Math.round(r.height as number)) } : null
    this.shown = Boolean(this.bounds && this.bounds.width > 0 && this.bounds.height > 0); this.restoreOrPlace()
  }

  setHostHidden(hidden: boolean): void { this.hostHidden = hidden; this.restoreOrPlace() }

  private place(): void {
    clearTimeout(this.repaintTimer); this.repaintTimer = undefined
    const view = this.view
    if (!view || this.window.isDestroyed()) return
    const plan = planBrowserViewPlacement({ shown: this.shown, hostHidden: this.hostHidden, hasError: Boolean(this.error), bounds: this.bounds, wasVisible: this.viewVisible, lastPaintedSize: this.lastPaintedSize })
    if (plan.action === 'show') {
      clearTimeout(this.suspendTimer); this.suspendTimer = undefined
      this.window.contentView.addChildView(view); this.attached = true; view.setVisible(true)
      if (!view.webContents.isDestroyed()) { view.webContents.setBackgroundThrottling(false); view.webContents.setAudioMuted(false) }
      if (plan.nudgeBounds) {
        view.setBounds(plan.nudgeBounds)
        this.repaintTimer = setTimeout(() => {
          this.repaintTimer = undefined
          if (this.closed || this.window.isDestroyed() || this.view !== view || !this.viewVisible || !this.bounds) return
          view.setBounds(this.bounds); if (!view.webContents.isDestroyed()) view.webContents.invalidate?.()
        }, 16); this.repaintTimer.unref?.()
      } else { view.setBounds(plan.bounds); if (plan.invalidate && !view.webContents.isDestroyed()) view.webContents.invalidate?.() }
      this.viewVisible = true; this.lastPaintedSize = { width: plan.bounds.width, height: plan.bounds.height }
    } else {
      this.viewVisible = false; view.setVisible(false)
      if (this.attached && !this.window.isDestroyed()) { this.window.contentView.removeChildView(view); this.attached = false }
      if (!view.webContents.isDestroyed()) { view.webContents.setBackgroundThrottling(true); view.webContents.setAudioMuted(true) }
      this.scheduleSuspend()
    }
  }

  async openExternal(): Promise<void> {
    const url = this.view?.webContents.getURL() || this.retryUrl || this.suspendedUrl
    if (!/^https?:/i.test(url)) return
    if (this.network() && /^(localhost|127\.|0\.0\.0\.0|\[::1\]|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(new URL(url).hostname)) {
      throw new Error('This address only exists on the remote machine. Forward its port from the Ports list to open it in your browser.')
    }
    await shell.openExternal(url)
  }

  private detachAndClose(view: WebContentsView | null): void {
    this.generation++; this.routeSetup = undefined; this.proxyPort = undefined; this.retryUrl = ''; this.view = null; this.viewVisible = false; this.lastPaintedSize = null
    if (!view) return
    if (this.attached && !this.window.isDestroyed()) this.window.contentView.removeChildView(view)
    this.attached = false
    if (!view.webContents.isDestroyed()) { void view.webContents.session.clearCache().catch(() => {}); void view.webContents.session.closeAllConnections().catch(() => {}); view.webContents.close() }
  }

  suspend(): void {
    this.clearTimers()
    const view = this.view
    if (!view) return
    const c = !view.webContents.isDestroyed() ? view.webContents : null, currentUrl = c?.getURL() ?? ''
    const preserved = resolveSuspendedBrowserUrl(currentUrl, this.retryUrl)
    if (preserved) { this.suspendedUrl = preserved; this.suspendedTitle = preserved === currentUrl ? (c?.getTitle() ?? '') : '' }
    this.detachAndClose(view); this.emit()
  }

  reset(): void { this.clearTimers(); this.suspendedUrl = ''; this.suspendedTitle = ''; this.error = undefined; this.detachAndClose(this.view); this.emit() }
  close(): void { this.reset(); this.closed = true }
}
