// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** A trigger outside the list enters at the first (Down) or last (Up) item. */
export function menuDestination(key: string, current: number, count: number): number | undefined {
  if (!count) return
  switch (key) {
    case 'Home': return 0
    case 'End': return count - 1
    case 'ArrowDown': return (current + 1) % count
    case 'ArrowUp': return current <= 0 ? count - 1 : current - 1
  }
}

/** Move focus without activating a command or stealing modified browser shortcuts. */
export function moveMenuFocus(event: Pick<KeyboardEvent, 'key' | 'defaultPrevented' | 'altKey' | 'ctrlKey' | 'metaKey' | 'preventDefault' | 'stopPropagation'>, root: HTMLElement): void {
  if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey) return
  const items = [...root.querySelectorAll<HTMLElement>('[role="menuitem"],[role="menuitemradio"],[role="menuitemcheckbox"]')]
    .filter(item => !item.matches(':disabled,[aria-disabled="true"]') && !item.closest('[inert]') && item.getClientRects().length > 0)
  const next = menuDestination(event.key, items.findIndex(item => item === root.ownerDocument.activeElement), items.length)
  if (next === undefined) return
  event.preventDefault()
  event.stopPropagation()
  items[next]?.focus()
}
