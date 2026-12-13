// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Keyboard focus movement for ARIA menus. Browser-safe. */
export function menuDestination(key: string, current: number, count: number): number | undefined {
  if (!count) return
  if (key === 'Home') return 0
  if (key === 'End') return count - 1
  if (key === 'ArrowDown') return (current + 1) % count
  if (key === 'ArrowUp') return current <= 0 ? count - 1 : current - 1
}

export function moveMenuFocus(event: Pick<KeyboardEvent, 'key' | 'defaultPrevented' | 'altKey' | 'ctrlKey' | 'metaKey' | 'preventDefault' | 'stopPropagation'>, root: HTMLElement): void {
  if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey) return
  const items = [...root.querySelectorAll<HTMLElement>('[role="menuitem"],[role="menuitemradio"],[role="menuitemcheckbox"]')]
    .filter(item => !item.matches(':disabled,[aria-disabled="true"]') && !item.closest('[inert]') && item.getClientRects().length > 0)
  const next = menuDestination(event.key, items.findIndex(item => item === root.ownerDocument.activeElement), items.length)
  if (next === undefined) return
  event.preventDefault(); event.stopPropagation()
  items[next]?.focus()
}
