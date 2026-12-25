// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Small choices kept in the window's own storage; without one, or when it is refused, the fallback applies. */

export function readStorage(key: string, fallback = ''): string {
  if (typeof window === 'undefined') return fallback
  try { return window.localStorage.getItem(key) ?? fallback } catch { return fallback }
}

export function writeStorage(key: string, value: string): void {
  if (typeof window === 'undefined') return
  try { window.localStorage.setItem(key, value) } catch {}
}
