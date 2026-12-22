// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ArtemisGuideHost, GuideBounds, GuideTarget, GuideTopic } from './artemisGuide.js'
import type { Store } from './store.js'

// Only Xerxes-owned buttons in these renderer surfaces. Never search free-form page text or
// interpolate a spoken request into a selector. The legacy layout uses its existing labels.
const BUTTONS: Readonly<Record<GuideTopic, string>> = {
  model: '.chat__composer-host .composer__toolbar :is(button[data-t3-model-trigger="true"], button[data-artemis-guide="model"], .composer__model > button[title="Choose model"], .composer__model > button.acp-model-chip[aria-label*=" model:"])',
  'new-thread': '#session-sidebar button[data-artemis-guide="new-thread"], #session-sidebar button[aria-label="New thread"], #session-sidebar button.newchat, #session-sidebar .vibes-nav button[title^="Start a new task"]',
  settings: '#session-sidebar button[data-artemis-guide="settings"], #session-sidebar button[aria-label="Settings"], #session-sidebar .studio-side-bottom > button',
  voice: '[role="dialog"][aria-label="Settings"] button[data-artemis-guide="voice"]',
  permissions: '[role="dialog"][aria-label="Settings"] button[data-artemis-guide="permissions"]',
  models: '[role="dialog"][aria-label="Settings"] button[data-artemis-guide="models"]',
}
const blocked = '[hidden], [inert], [aria-hidden="true"], [aria-disabled="true"]'
const margin = 8

type VisibleElement = Pick<Element, 'isConnected' | 'closest' | 'checkVisibility' | 'getClientRects'>
type VisibleControl = VisibleElement & Pick<Element, 'matches' | 'getBoundingClientRect' | 'contains'>

function rendered(element: VisibleElement): boolean {
  return element.isConnected && !element.closest('[hidden], [inert], [aria-hidden="true"]') &&
    element.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true, contentVisibilityAuto: true }) && element.getClientRects().length > 0
}

/** A covered or clipped control isn't usable, even if it has a layout box. */
export function visibleGuideBounds(button: VisibleControl, window: Pick<Window, 'innerWidth' | 'innerHeight'>, document: Pick<Document, 'elementFromPoint'>): GuideBounds | undefined {
  if (button.matches(':disabled') || button.closest(blocked) || !rendered(button)) return undefined
  const { left, top, width, height, right, bottom } = button.getBoundingClientRect()
  if (width <= 0 || height <= 0 || left < 0 || top < 0 || right > window.innerWidth || bottom > window.innerHeight) return undefined
  const inset = Math.min(3, width / 2, height / 2)
  const centerX = left + width / 2, centerY = top + height / 2
  // Sample edge midpoints rather than corners, which are outside rounded buttons.
  for (const [x, y] of [[centerX, centerY], [centerX, top + inset], [centerX, bottom - inset], [left + inset, centerY], [right - inset, centerY]] as const) {
    if (!button.contains(document.elementFromPoint(x, y))) return undefined
  }
  return { left, top, width, height }
}

export function handleGuideEscape(event: Pick<KeyboardEvent, 'key' | 'isComposing' | 'defaultPrevented' | 'preventDefault' | 'stopImmediatePropagation'>, dismiss: () => void): void {
  if (event.key !== 'Escape' || event.isComposing || event.defaultPrevented) return
  event.preventDefault()
  event.stopImmediatePropagation()
  dismiss()
}

export function createArtemisGuideHost(window: Window, store: Pick<Store, 'getSnapshot' | 'openSettings'>): ArtemisGuideHost<HTMLButtonElement> {
  const { document } = window
  const modals = (): Element[] => Array.from(document.querySelectorAll('[aria-modal="true"]')).filter(rendered)
  return {
    available: () => document.visibilityState === 'visible',
    find(topic) {
      const root = document.getElementById('root')
      if (!root) return []
      const openModals = modals()
      const targets: GuideTarget<HTMLButtonElement>[] = []
      for (const control of root.querySelectorAll<HTMLButtonElement>(BUTTONS[topic])) {
        if (openModals.some(modal => !modal.contains(control))) continue
        if (topic === 'settings' && (control.getAttribute('aria-label') || control.textContent?.trim()) !== 'Settings') continue
        const bounds = visibleGuideBounds(control, window, document)
        if (bounds) targets.push({ control, bounds })
      }
      return targets
    },
    canOpenSettings: () => !store.getSnapshot().settingsOpen && modals().length === 0,
    openSettings: tab => store.openSettings(tab),
    draw: (target, message) => drawGuide(window, target, message),
    onDismiss(callback) {
      // Window capture runs before Settings and the app's own Escape handlers. Dismissing
      // a guide must not close a modal or stop the running task in the same keystroke.
      const onKey = (event: KeyboardEvent): void => handleGuideEscape(event, callback)
      const onVisibility = (): void => { if (document.visibilityState !== 'visible') callback() }
      window.addEventListener('keydown', onKey, true)
      window.addEventListener('pagehide', callback)
      window.addEventListener('blur', callback)
      document.addEventListener('visibilitychange', onVisibility)
      return () => {
        window.removeEventListener('keydown', onKey, true)
        window.removeEventListener('pagehide', callback)
        window.removeEventListener('blur', callback)
        document.removeEventListener('visibilitychange', onVisibility)
      }
    },
    frame(callback) {
      const id = window.requestAnimationFrame(callback)
      return () => window.cancelAnimationFrame(id)
    },
    timeout(ms, callback) {
      const id = window.setTimeout(callback, ms)
      return () => window.clearTimeout(id)
    },
  }
}

function drawGuide(window: Window, initial: GuideTarget<HTMLButtonElement>, message: string) {
  const { document } = window
  const visual = document.createElement('div'), ring = document.createElement('div'), caption = document.createElement('div')
  visual.setAttribute('aria-hidden', 'true')
  // The marker is static for all motion preferences; updates only track its target's position.
  Object.assign(visual.style, { position: 'fixed', inset: '0', pointerEvents: 'none', zIndex: 'calc(var(--z-dialog, 1200) + 1)' })
  Object.assign(ring.style, { position: 'absolute', boxSizing: 'border-box', border: '2px solid var(--x-focus, var(--x-accent))', borderRadius: 'var(--r-md)', pointerEvents: 'none' })
  Object.assign(caption.style, {
    position: 'absolute', boxSizing: 'border-box', width: 'max-content', maxWidth: 'min(260px, calc(100vw - 16px))', padding: '6px 10px',
    background: 'var(--x-popover)', color: 'var(--x-title)', border: '1px solid var(--x-hairline)', borderRadius: 'var(--r-md)',
    font: '400 var(--ui-font, 13px)/1.4 var(--sans)', pointerEvents: 'none',
  })
  caption.textContent = message
  visual.append(ring, caption)
  document.body.append(visual)

  const status = document.createElement('div')
  status.className = 'sr-only'
  status.setAttribute('role', 'status')
  status.setAttribute('aria-live', 'polite')
  status.setAttribute('aria-atomic', 'true')
  // Place the live region inside a modal's accessibility scope when the target is inside one.
  ;(initial.control.closest('[aria-modal="true"]') ?? document.body).append(status)

  let placement = ''
  const position = ({ left, top, width, height }: GuideBounds): void => {
    const { innerWidth, innerHeight } = window
    const key = `${left}:${top}:${width}:${height}:${innerWidth}:${innerHeight}`
    if (key === placement) return
    placement = key
    Object.assign(ring.style, { left: `${left}px`, top: `${top}px`, width: `${width}px`, height: `${height}px` })
    const center = left + (width - caption.offsetWidth) / 2
    const below = top + height + margin
    const y = below + caption.offsetHeight <= innerHeight - margin ? below : top - caption.offsetHeight - margin
    caption.style.left = `${Math.max(margin, Math.min(center, innerWidth - caption.offsetWidth - margin))}px`
    caption.style.top = `${Math.max(margin, y)}px`
  }
  position(initial.bounds)
  return {
    update(target: GuideTarget<HTMLButtonElement>) {
      // Set live-region text after its initial empty render. No focus or target attributes change.
      if (!status.textContent) status.textContent = `${message} Press Escape to dismiss the guide.`
      position(target.bounds)
    },
    dismiss() { visual.remove(); status.remove() },
  }
}
