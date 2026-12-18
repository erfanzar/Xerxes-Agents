// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useLayoutEffect, useRef, useState, type ReactElement } from 'react'
import { CopyButton } from './CopyButton.js'
import { desktopError } from './desktopRpc.js'
import { Icon } from './Icon.js'
import { localMachineLabel } from './runModeView.js'

export interface BrowserStateView { url: string; title: string; loading: boolean; canGoBack: boolean; canGoForward: boolean; via: string | null; error?: string }
export interface BrowserBoundsRect { readonly x: number; readonly y: number; readonly width: number; readonly height: number }
interface PortRow { remote: number; local: number; state: 'starting' | 'ready' | 'failed'; error?: string }

export const BROWSER_OVERLAY_SELECTOR = '[role="menu"],[role="dialog"],[role="listbox"],.rail-add__menu,.palette,.modelpop,.hints,.t3-popover,.acp-picker__pop,.acp-pop,.combo-pop,.btw-model-pop,.swarm-model-picker,.decision-dock,.findbar,.artifact-toast,.notify-stack,.t3-details-card,.notice-stack,.workspace-notice,.modal'
export const displayUrl = (url: string): string => url.replace(/^http:\/\//, '').replace(/\/$/, '')

export function browserStateOf(v: unknown): BrowserStateView | null {
  if (!v || typeof v !== 'object' || Array.isArray(v)) return null
  const r = v as Record<string, unknown>
  return typeof r.url !== 'string' ? null : { url: r.url, title: typeof r.title === 'string' ? r.title : '', loading: r.loading === true, canGoBack: r.canGoBack === true, canGoForward: r.canGoForward === true, via: typeof r.via === 'string' ? r.via : null, ...(typeof r.error === 'string' ? { error: r.error } : {}) }
}

export function rectOverlapsAny(target: BrowserBoundsRect, obstacles: readonly BrowserBoundsRect[]): boolean {
  if (target.width <= 0 || target.height <= 0) return false
  const tRight = target.x + target.width, tBottom = target.y + target.height
  return obstacles.some(o => o.width > 0 && o.height > 0 && o.x < tRight && o.x + o.width > target.x && o.y < tBottom && o.y + o.height > target.y)
}

export function browserOverlayVisible(
  style: Pick<CSSStyleDeclaration, 'display' | 'visibility' | 'pointerEvents' | 'opacity'>,
  element: { getAnimations(): readonly { playState: AnimationPlayState; transitionProperty?: string }[] },
): boolean {
  if (style.display === 'none' || style.visibility === 'hidden' || style.pointerEvents === 'none') return false
  // @starting-style makes an opening menu transparent on the only DOM mutation we see.
  return style.opacity !== '0' || element.getAnimations().some(a => a.transitionProperty === 'opacity' && a.playState === 'running')
}

function overlayCoversBox(box: HTMLElement, rect: DOMRect): boolean {
  if (typeof document === 'undefined' || rect.width <= 0 || rect.height <= 0) return false
  const obstacles: BrowserBoundsRect[] = []
  for (const el of document.querySelectorAll(BROWSER_OVERLAY_SELECTOR)) {
    if (el === box || box.contains(el) || el.contains(box) || (el instanceof HTMLElement && el.hidden)) continue
    if (typeof window !== 'undefined' && typeof window.getComputedStyle === 'function') {
      if (!browserOverlayVisible(window.getComputedStyle(el), el)) continue
    }
    const r = el.getBoundingClientRect()
    if (r.width > 0 && r.height > 0) obstacles.push({ x: r.left, y: r.top, width: r.width, height: r.height })
  }
  return rectOverlapsAny({ x: rect.left, y: rect.top, width: rect.width, height: rect.height }, obstacles)
}

export function BrowserPanel(): ReactElement {
  const bridge = typeof window === 'undefined' ? undefined : window.xerxes, page = useRef<HTMLDivElement>(null)
  const editingRef = useRef(false)
  const [state, setState] = useState<BrowserStateView | null>(null), [address, setAddress] = useState(''), [error, setError] = useState('')
  const [ports, setPorts] = useState<{ via: string | null; ports: PortRow[] }>({ via: null, ports: [] }), [portInput, setPortInput] = useState(''), [showPorts, setShowPorts] = useState(false)

  const loadPorts = async (): Promise<void> => {
    if (!bridge?.browser) return
    const r = await bridge.browser('ports') as { via?: unknown; ports?: unknown }
    setPorts({ via: typeof r.via === 'string' ? r.via : null, ports: Array.isArray(r.ports) ? r.ports as PortRow[] : [] })
  }
  useEffect(() => {
    if (!bridge?.browser) return
    let alive = true
    void bridge.browser('state').then(v => { const next = browserStateOf(v); if (alive && next) { setState(next); if (!editingRef.current) setAddress(displayUrl(next.url)) } }).catch(() => {})
    void loadPorts().catch(() => {})
    const off = bridge.onBrowserState?.(v => { const next = browserStateOf(v); if (next) { setState(next); setAddress(current => editingRef.current ? current : displayUrl(next.url)) } })
    return () => { alive = false; off?.() }
  }, [])

  useLayoutEffect(() => {
    const box = page.current
    if (!box || !bridge?.browser) return
    let occluded = typeof document !== 'undefined' && document.documentElement.hasAttribute('data-occluded'), lastSent = '', raf = 0
    const sync = (force = false) => {
      raf = 0; const r = box.getBoundingClientRect()
      const payload: BrowserBoundsRect | null = occluded || r.width <= 0 || r.height <= 0 || overlayCoversBox(box, r)
        ? null : { x: r.left, y: r.top, width: r.width, height: r.height }
      // A zoom change can leave the CSS rect unchanged. Use pixel ratio only to invalidate
      // the cache; main converts the unrounded edges using the workspace's actual zoom.
      const key = payload ? `${payload.x},${payload.y},${payload.width},${payload.height},${window.devicePixelRatio}` : 'null'
      if (!force && key === lastSent) return
      lastSent = key; void bridge.browser!('bounds', { rect: payload }).catch(() => {})
    }
    const schedule = () => { if (!raf) raf = requestAnimationFrame(() => sync(false)) }
    // A menu can slide across the page edge or fade out without another DOM mutation.
    const onOverlayTransition = (event: TransitionEvent) => {
      if (event.target instanceof Element && event.target.matches(BROWSER_OVERLAY_SELECTOR)) schedule()
    }
    const onWake = () => { if (typeof document === 'undefined' || !document.hidden) sync(true) }
    sync(true); schedule()
    const ro = new ResizeObserver(schedule); ro.observe(box)
    const mo = typeof MutationObserver !== 'undefined' ? new MutationObserver(schedule) : null
    if (mo && document.body) mo.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['open', 'hidden', 'data-context-full', 'data-review'] })
    window.addEventListener('resize', schedule); window.addEventListener('focus', onWake); document.addEventListener('visibilitychange', onWake)
    document.addEventListener('transitionend', onOverlayTransition); document.addEventListener('transitioncancel', onOverlayTransition)
    const offOccluded = bridge.onOccluded?.(next => { occluded = next; sync(!next) })
    return () => {
      if (raf) cancelAnimationFrame(raf)
      ro.disconnect(); mo?.disconnect(); offOccluded?.()
      window.removeEventListener('resize', schedule); window.removeEventListener('focus', onWake); document.removeEventListener('visibilitychange', onWake)
      document.removeEventListener('transitionend', onOverlayTransition); document.removeEventListener('transitioncancel', onOverlayTransition)
      lastSent = 'null'; void bridge.browser!('bounds', { rect: null }).catch(() => {})
    }
  }, [])

  const run = async (work: () => Promise<unknown>): Promise<void> => { setError(''); try { await work() } catch (e) { setError(desktopError(e)) } }
  if (typeof bridge?.browser !== 'function') return <p className="studio-muted browser-panel__empty">The browser is available in the desktop app.</p>
  const via = state?.via ?? ports.via
  return <div className="browser-panel">
    <form className="browser-panel__bar" onSubmit={e => { e.preventDefault(); void run(async () => { editingRef.current = false; const n = browserStateOf(await bridge.browser!('open', { url: address })); if (n) setState(n) }) }}>
      <button type="button" className="browser-panel__back" aria-label="Back" title="Back" disabled={!state?.canGoBack} onClick={() => void run(() => bridge.browser!('back'))}><Icon name="arrow" size={13} /></button>
      <button type="button" aria-label="Forward" title="Forward" disabled={!state?.canGoForward} onClick={() => void run(() => bridge.browser!('forward'))}><Icon name="arrow" size={13} /></button>
      <button type="button" aria-label={state?.loading ? 'Stop' : 'Reload'} title={state?.loading ? 'Stop' : 'Reload'} disabled={!state?.url} onClick={() => void run(() => bridge.browser!(state?.loading ? 'stop' : 'reload'))}><Icon name={state?.loading ? 'close' : 'retry'} size={13} /></button>
      <input className="browser-panel__address" aria-label="Address" spellCheck={false} autoCapitalize="off" value={address} placeholder={via ? `localhost:8080 on ${via}` : 'localhost:8080'} onFocus={e => { editingRef.current = true; e.currentTarget.select() }} onBlur={() => { editingRef.current = false }} onChange={e => setAddress(e.target.value)} />
      <button type="button" aria-label="Ports" title="Forwarded ports" aria-pressed={showPorts} onClick={() => { setShowPorts(v => !v); void loadPorts().catch(() => {}) }}><Icon name="tree" size={13} /></button>
      <button type="button" aria-label="Open in your browser" title="Open in your browser" disabled={!state?.url} onClick={() => void run(() => bridge.browser!('external'))}><Icon name="expand" size={13} /></button>
    </form>
    <p className={`browser-panel__via${via ? ' is-remote' : ''}`} role="status"><Icon name={via ? 'cloud' : 'laptop'} size={12} />{via ? <>Traffic leaves from <strong>{via}</strong>. localhost here is that machine.</> : <>Traffic leaves from {localMachineLabel()}.</>}</p>
    {error && <p className="browser-panel__error" role="alert">{error}</p>}
    {showPorts && <section className="browser-panel__ports" aria-label="Forwarded ports">
      {via ? <form onSubmit={e => { e.preventDefault(); void run(async () => { const p = portInput.trim(); if (!p) return; await bridge.browser!('port-forward', { remote: Number(p) }); setPortInput(''); await loadPorts() }) }}><input aria-label="Remote port" inputMode="numeric" placeholder={`Port on ${via}`} value={portInput} onChange={e => setPortInput(e.target.value.replace(/[^0-9]/g, '').slice(0, 5))} /><button type="submit" className="btn btn--solid" disabled={!portInput}>Forward</button></form>
        : <p className="studio-muted">Local workspace: ports are already on {localMachineLabel()}.</p>}
      {ports.ports.map(row => <div key={row.remote} className="browser-panel__port" data-state={row.state}>
        <span>{row.remote} → <code>localhost:{row.local}</code></span>
        <span className="browser-panel__portstate">{row.state === 'failed' ? row.error ?? 'Failed' : row.state === 'ready' ? 'Ready' : 'Starting'}</span>
        <button type="button" className="btn" disabled={row.state !== 'ready'} onClick={() => void run(async () => { setAddress(`localhost:${row.remote}`); await bridge.browser!('open', { url: `localhost:${row.remote}` }) })}>Open</button>
        <CopyButton text={`http://localhost:${row.local}/`} label="Copy URL" />
        <button type="button" className="btn btn--ghost" onClick={() => void run(async () => { await bridge.browser!('unforward', { remote: row.remote }); await loadPorts() })}>Stop</button>
      </div>)}
    </section>}
    <div ref={page} className="browser-panel__page" aria-label={state?.title || 'Page'}>
      {!state?.url && <p className="studio-muted">Type an address, or just a port such as <code>8080</code>.</p>}
      {state?.url && state.error && <div className="browser-panel__failed" role="alert"><strong>Couldn’t open {displayUrl(state.url)}</strong><p>{state.error}</p><button type="button" className="btn" onClick={() => void run(() => bridge.browser!('reload'))}>Try again</button></div>}
    </div>
  </div>
}
