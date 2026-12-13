// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState, useSyncExternalStore } from 'react'

const defaultDoc = (): Document | undefined => (typeof document !== 'undefined' ? document : undefined)
const isVscodeDoc = (d: Document | undefined): boolean => d?.documentElement?.getAttribute?.('data-host') === 'vscode' || d?.documentElement?.dataset?.host === 'vscode'

export const pageIsBackground = (doc: Document | undefined = defaultDoc()): boolean =>
  Boolean(doc && (doc.visibilityState === 'hidden' || doc.hidden === true || doc.documentElement?.hasAttribute?.('data-occluded')))
export const pageIsUnfocused = (doc: Document | undefined = defaultDoc()): boolean =>
  Boolean(doc && !isVscodeDoc(doc) && (doc.documentElement?.hasAttribute?.('data-window-unfocused') || (typeof doc.hasFocus === 'function' && !doc.hasFocus())))
export const pageIsInactive = (doc: Document | undefined = defaultDoc()): boolean => pageIsBackground(doc) || pageIsUnfocused(doc)
export const isPerfPaused = (doc: Document | undefined = defaultDoc()): boolean =>
  Boolean(doc && (doc.documentElement?.getAttribute?.('data-perf-paused') === 'true' || pageIsInactive(doc)))

const perfListeners = new Set<() => void>(), themeListeners = new Set<() => void>()
let lastPerfPaused: boolean | null = null, themeObserver: MutationObserver | null = null

export function syncPerfPaused(doc: Document | undefined = defaultDoc()): boolean {
  if (!doc?.documentElement) return false
  const paused = pageIsInactive(doc), root = doc.documentElement
  if (paused) { if (root.getAttribute?.('data-perf-paused') !== 'true') root.setAttribute?.('data-perf-paused', 'true') }
  else if (root.hasAttribute?.('data-perf-paused')) root.removeAttribute?.('data-perf-paused')
  if (typeof doc.querySelectorAll === 'function') {
    for (const node of doc.querySelectorAll('svg')) {
      const svg = node as SVGSVGElement & { pauseAnimations?: () => void; unpauseAnimations?: () => void }
      try { if (paused) svg.pauseAnimations?.(); else svg.unpauseAnimations?.() } catch { /* stub */ }
    }
  }
  if (lastPerfPaused !== paused) { lastPerfPaused = paused; for (const fn of perfListeners) fn() }
  return paused
}

export function subscribePerfPaused(listener: () => void): () => void {
  perfListeners.add(listener); return () => { perfListeners.delete(listener) }
}
export const usePerfPaused = (): boolean => useSyncExternalStore(subscribePerfPaused, () => isPerfPaused(), () => false)

export function useActiveClock(intervalMs: number, active = true, initial?: number): number {
  const [now, setNow] = useState(() => initial ?? Date.now())
  useEffect(() => {
    if (!active) return
    const tick = (): void => { if (!pageIsInactive()) setNow(Date.now()) }
    const timer = setInterval(tick, intervalMs), unsub = subscribePerfPaused(tick)
    return () => { clearInterval(timer); unsub() }
  }, [intervalMs, active])
  return now
}

export function installPerfPauseListeners(win: Window | undefined = typeof window !== 'undefined' ? window : undefined, doc: Document | undefined = defaultDoc()): () => void {
  if (!doc) return () => {}
  const vscode = isVscodeDoc(doc)
  if (vscode) doc.documentElement?.removeAttribute?.('data-window-unfocused')
  const sync = (): void => { syncPerfPaused(doc) }
  const onFocus = (): void => { doc.documentElement?.removeAttribute?.('data-window-unfocused'); sync() }
  const onBlur = (): void => {
    if (vscode || (doc.activeElement?.tagName === 'IFRAME' && typeof doc.hasFocus === 'function' && doc.hasFocus())) return
    doc.documentElement?.setAttribute?.('data-window-unfocused', ''); sync()
  }
  doc.addEventListener?.('visibilitychange', sync)
  win?.addEventListener?.('focus', onFocus)
  if (!vscode) win?.addEventListener?.('blur', onBlur)
  const observer = typeof MutationObserver !== 'undefined' && doc.documentElement ? new MutationObserver(sync) : null
  observer?.observe(doc.documentElement!, { attributes: true, attributeFilter: vscode ? ['data-occluded'] : ['data-occluded', 'data-window-unfocused'] })
  sync()
  return () => { doc.removeEventListener?.('visibilitychange', sync); win?.removeEventListener?.('focus', onFocus); if (!vscode) win?.removeEventListener?.('blur', onBlur); observer?.disconnect() }
}

export const readDocumentTheme = (doc: Document | undefined = defaultDoc()): 'dark' | 'light' =>
  doc?.documentElement?.getAttribute?.('data-theme') === 'light' ? 'light' : 'dark'

export function subscribeDocumentTheme(listener: () => void): () => void {
  themeListeners.add(listener)
  if (!themeObserver && typeof document !== 'undefined' && typeof MutationObserver !== 'undefined' && document.documentElement) {
    themeObserver = new MutationObserver(() => { for (const cb of themeListeners) cb() })
    themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
  }
  return () => { themeListeners.delete(listener); if (!themeListeners.size && themeObserver) { themeObserver.disconnect(); themeObserver = null } }
}
