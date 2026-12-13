// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, type RefObject } from 'react'

const focusOwners: Array<{ readonly root: HTMLElement }> = []

export function handleDialogEscape(event: Pick<KeyboardEvent, 'key' | 'preventDefault' | 'stopImmediatePropagation'>, close: () => void, ownsFocus: boolean): void {
  if (event.key !== 'Escape' || !ownsFocus) return
  event.preventDefault()
  event.stopImmediatePropagation()
  close()
}

export function useDialogFocus(ref: RefObject<HTMLElement | null>, enabled = true): void {
  useEffect(() => {
    if (!enabled || !ref.current) return
    const root = ref.current.closest<HTMLElement>('[role="dialog"]') ?? ref.current
    const previous = document.activeElement, owner = { root }
    focusOwners.push(owner)
    const ownsTabIndex = !root.hasAttribute('tabindex')
    if (ownsTabIndex) root.tabIndex = -1
    let active = true
    const contain = (e: FocusEvent): void => {
      if (e.type === 'focusout' && e.relatedTarget instanceof Node && root.contains(e.relatedTarget)) return
      queueMicrotask(() => { if (active && focusOwners.at(-1) === owner && root.isConnected && !root.contains(document.activeElement)) root.focus() })
    }
    const focusable = () => Array.from(root.querySelectorAll<HTMLElement>('button,input,select,textarea,a[href],summary,[tabindex],[contenteditable="true"]'))
      .filter(el => el.tabIndex >= 0 && !el.matches(':disabled') && !el.closest('[inert]') && el.getClientRects().length > 0 && getComputedStyle(el).visibility === 'visible')
    ;(ref.current.matches('input,textarea') ? ref.current : root).focus()
    const onKey = (e: KeyboardEvent): void => {
      if (e.key !== 'Tab' || focusOwners.at(-1) !== owner) return
      const els = focusable(), first = els[0], last = els.at(-1)
      if (!first) { e.preventDefault(); root.focus(); return }
      if (document.activeElement === root || !root.contains(document.activeElement) || (e.shiftKey ? document.activeElement === first : document.activeElement === last)) {
        e.preventDefault()
        ;(e.shiftKey ? last : first)?.focus()
      }
    }
    root.addEventListener('keydown', onKey)
    document.addEventListener('focusin', contain, true)
    document.addEventListener('focusout', contain, true)
    return () => {
      active = false
      const wasTop = focusOwners.at(-1) === owner
      const idx = focusOwners.indexOf(owner)
      if (idx >= 0) focusOwners.splice(idx, 1)
      root.removeEventListener('keydown', onKey)
      document.removeEventListener('focusin', contain, true)
      document.removeEventListener('focusout', contain, true)
      if (ownsTabIndex) root.removeAttribute('tabindex')
      if (!wasTop) return
      const parent = focusOwners.at(-1)?.root
      if (previous instanceof HTMLElement && previous.isConnected && !previous.matches(':disabled') && (!parent || parent.contains(previous))) previous.focus({ preventScroll: true })
      else if (parent?.isConnected) parent.focus({ preventScroll: true })
    }
  }, [enabled, ref])
}
