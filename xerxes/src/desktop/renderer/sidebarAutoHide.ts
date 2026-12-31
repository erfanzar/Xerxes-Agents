// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useSyncExternalStore } from 'react'
import { pageIsBackground } from './pageVisibility.js'

/** The threads panel closes itself after this long without being used. */
export const SIDEBAR_IDLE_MS = 60_000

/** Longer than the slide in atelier.css. It has finished, and shows nothing, before the mark comes off. */
export const SIDEBAR_LEAVE_MS = 400

const STORAGE_KEY = 'xerxes.desktop.sidebar-auto-hide.v1'
const SIDEBAR = '#session-sidebar'
const SIDEBAR_AREA = `${SIDEBAR}, .panel-divider[aria-label="Resize sessions"]`
const ACTIVITY = ['pointermove', 'pointerdown', 'wheel', 'keydown', 'input', 'focusin', 'dragover'] as const
const listeners = new Set<() => void>()

/** On unless the user turned it off. */
export function loadSidebarAutoHide(): boolean {
  try { return localStorage.getItem(STORAGE_KEY) !== '0' } catch { return true }
}

export function saveSidebarAutoHide(on: boolean): void {
  try { localStorage.setItem(STORAGE_KEY, on ? '1' : '0') } catch { /* the choice cannot be kept without storage */ }
  for (const listener of listeners) listener()
}

function subscribe(listener: () => void): () => void {
  // Other windows and retained workspace views share this storage.
  const onStorage = (e: StorageEvent): void => { if (e.key === STORAGE_KEY || e.key === null) listener() }
  listeners.add(listener); window.addEventListener('storage', onStorage)
  return () => { listeners.delete(listener); window.removeEventListener('storage', onStorage) }
}

export const useSidebarAutoHideChoice = (): boolean => useSyncExternalStore(subscribe, loadSidebarAutoHide, () => true)

export interface SidebarIdleOptions {
  readonly events: Pick<EventTarget, 'addEventListener' | 'removeEventListener'>
  readonly isSidebarEvent: (event: Event) => boolean
  /** Checked when the time is up. While true, the panel gets another full wait. */
  readonly inUse: () => boolean
  readonly onIdle: () => void
  readonly idleMs?: number
  readonly now?: () => number
}

/** Calls `onIdle` once, after a full wait in which nothing touched the panel. */
export function watchSidebarIdle({ events, isSidebarEvent, inUse, onIdle, idleMs = SIDEBAR_IDLE_MS, now = Date.now }: SidebarIdleOptions): () => void {
  let last = now(), timer: ReturnType<typeof setTimeout>
  const touch = (e: Event): void => { if (isSidebarEvent(e)) last = now() }
  // Pointer moves only store a time, so the timer is not rebuilt for each one.
  const check = (): void => {
    if (now() - last >= idleMs) {
      if (!inUse()) { stop(); onIdle(); return }
      last = now()
    }
    timer = setTimeout(check, Math.max(1, last + idleMs - now()))
  }
  const stop = (): void => { clearTimeout(timer); for (const type of ACTIVITY) events.removeEventListener(type, touch, true) }
  for (const type of ACTIVITY) events.addEventListener(type, touch, { capture: true, passive: true })
  timer = setTimeout(check, idleMs)
  return stop
}

/** A half-typed search or rename, or a menu opened from the panel, would be lost or orphaned by hiding it. */
function sidebarHasOpenWork(): boolean {
  const side = document.querySelector(SIDEBAR)
  if (!side) return false
  return side.querySelector('[aria-haspopup][aria-expanded="true"]') !== null
    || [...side.querySelectorAll<HTMLInputElement | HTMLTextAreaElement>('input:not([type="checkbox"]):not([type="radio"]), textarea')].some(field => field.value !== '')
}

export function useSidebarAutoHide({ open, menuOpen, hide }: { readonly open: boolean; readonly menuOpen: boolean; readonly hide: () => void }): void {
  const enabled = useSidebarAutoHideChoice() && open
  const latest = useRef({ menuOpen, hide }); latest.current = { menuOpen, hide }
  useEffect(() => {
    if (!enabled) return
    return watchSidebarIdle({
      events: document,
      isSidebarEvent: e => e.target instanceof Element && e.target.closest(SIDEBAR_AREA) !== null,
      // A retained view in the background must not save its older layout over the visible one.
      inUse: () => pageIsBackground() || latest.current.menuOpen || sidebarHasOpenWork(),
      onIdle: () => {
        const side = document.querySelector<HTMLElement>(SIDEBAR), hadFocus = side?.contains(document.activeElement) === true
        // The panel closes at once for the rest of the app. The mark only keeps it drawn while it slides out.
        if (side) { side.dataset.leaving = ''; setTimeout(() => { delete side.dataset.leaving }, SIDEBAR_LEAVE_MS) }
        latest.current.hide()
        // Hiding drops focus to the page, so hand it to the button that brings the panel back.
        if (hadFocus) requestAnimationFrame(() => [...document.querySelectorAll<HTMLElement>('[aria-controls="session-sidebar"]')].find(b => b.offsetParent !== null)?.focus())
      },
    })
  }, [enabled])
}
