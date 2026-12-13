// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Visual-viewport keyboard inset tracking (`--keyboard-inset`, `--visual-height`, `data-keyboard`). */

export interface VisualViewportLike { readonly height: number; readonly offsetTop: number }

export function keyboardInset(innerHeight: number, viewport: VisualViewportLike | null | undefined): number {
  if (viewport == null) return 0
  const inset = innerHeight - viewport.height - viewport.offsetTop
  return Number.isFinite(inset) && inset > 1 ? Math.round(inset) : 0
}

export interface KeyboardInsetHost {
  readonly innerHeight: number
  readonly visualViewport: (VisualViewportLike & Pick<EventTarget, 'addEventListener' | 'removeEventListener'>) | null
  readonly addEventListener?: EventTarget['addEventListener'] | undefined
  readonly removeEventListener?: EventTarget['removeEventListener'] | undefined
  readonly requestAnimationFrame?: ((callback: () => void) => number) | undefined
  readonly cancelAnimationFrame?: ((handle: number) => void) | undefined
}

export interface KeyboardInsetRoot {
  readonly style: Pick<CSSStyleDeclaration, 'setProperty' | 'removeProperty'>
  readonly setAttribute?: ((qualifiedName: string, value: string) => void) | undefined
  readonly removeAttribute?: ((qualifiedName: string) => void) | undefined
}

const KEYBOARD_OPEN_THRESHOLD_PX = 100

export function trackKeyboardInset(host: KeyboardInsetHost, root: KeyboardInsetRoot): () => void {
  const viewport = host.visualViewport
  if (viewport === null) return () => {}
  let rafHandle: number | undefined
  const apply = (): void => {
    root.style.setProperty('--keyboard-inset', `${keyboardInset(host.innerHeight, viewport)}px`)
    if (Number.isFinite(viewport.height) && viewport.height > 0) root.style.setProperty('--visual-height', `${Math.round(viewport.height)}px`)
    const shrunk = host.innerHeight - viewport.height
    if (Number.isFinite(shrunk) && shrunk > KEYBOARD_OPEN_THRESHOLD_PX) root.setAttribute?.('data-keyboard', 'open')
    else root.removeAttribute?.('data-keyboard')
  }
  const schedule = (): void => {
    apply()
    if (host.requestAnimationFrame === undefined) return
    if (rafHandle !== undefined) host.cancelAnimationFrame?.(rafHandle)
    rafHandle = host.requestAnimationFrame(() => { rafHandle = undefined; apply() })
  }
  apply()
  for (const ev of ['resize', 'scroll'] as const) { viewport.addEventListener(ev, schedule); host.addEventListener?.(ev, schedule) }
  return () => {
    if (rafHandle !== undefined) host.cancelAnimationFrame?.(rafHandle)
    for (const ev of ['resize', 'scroll'] as const) { viewport.removeEventListener(ev, schedule); host.removeEventListener?.(ev, schedule) }
    root.style.removeProperty('--keyboard-inset')
    root.style.removeProperty('--visual-height')
    root.removeAttribute?.('data-keyboard')
  }
}
