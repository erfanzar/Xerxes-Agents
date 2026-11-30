// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * iOS keeps the layout viewport full height while the keyboard is up, so a
 * sticky composer sits behind the keyboard. The visual viewport shrinks; the
 * difference is how far the composer has to rise (`--keyboard-inset`).
 */

export interface VisualViewportLike {
  readonly height: number
  readonly offsetTop: number
}

export function keyboardInset(innerHeight: number, viewport: VisualViewportLike | null | undefined): number {
  if (viewport === null || viewport === undefined) return 0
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

/** A visual viewport shrunk by at least this many CSS pixels indicates an open software keyboard. */
const KEYBOARD_OPEN_THRESHOLD_PX = 100

/** Keeps `--keyboard-inset`, `--visual-height` and `data-keyboard` on `root` in step with the visual viewport; returns the detach function. */
export function trackKeyboardInset(host: KeyboardInsetHost, root: KeyboardInsetRoot): () => void {
  const viewport = host.visualViewport
  if (viewport === null) return () => {}
  let rafHandle: number | undefined
  const apply = (): void => {
    const inset = keyboardInset(host.innerHeight, viewport)
    root.style.setProperty('--keyboard-inset', `${inset}px`)
    if (Number.isFinite(viewport.height) && viewport.height > 0) {
      root.style.setProperty('--visual-height', `${Math.round(viewport.height)}px`)
    }
    const shrunk = host.innerHeight - viewport.height
    if (Number.isFinite(shrunk) && shrunk > KEYBOARD_OPEN_THRESHOLD_PX) {
      root.setAttribute?.('data-keyboard', 'open')
    } else {
      root.removeAttribute?.('data-keyboard')
    }
  }
  // iOS WebKit often settles visualViewport.offsetTop one frame after resize/focus.
  const schedule = (): void => {
    apply()
    if (host.requestAnimationFrame === undefined) return
    if (rafHandle !== undefined) host.cancelAnimationFrame?.(rafHandle)
    rafHandle = host.requestAnimationFrame(() => {
      rafHandle = undefined
      apply()
    })
  }
  apply()
  viewport.addEventListener('resize', schedule)
  viewport.addEventListener('scroll', schedule)
  host.addEventListener?.('resize', schedule)
  host.addEventListener?.('scroll', schedule)
  return () => {
    if (rafHandle !== undefined) host.cancelAnimationFrame?.(rafHandle)
    viewport.removeEventListener('resize', schedule)
    viewport.removeEventListener('scroll', schedule)
    host.removeEventListener?.('resize', schedule)
    host.removeEventListener?.('scroll', schedule)
    root.style.removeProperty('--keyboard-inset')
    root.style.removeProperty('--visual-height')
    root.removeAttribute?.('data-keyboard')
  }
}
