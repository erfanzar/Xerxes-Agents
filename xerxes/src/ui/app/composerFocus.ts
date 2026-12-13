// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export const COMPOSER_DOUBLE_SPACE_MS = 400

export interface ComposerFocusTarget { readonly focused: boolean; focus(): void }

let target: ComposerFocusTarget | null = null
let lastSpaceAt = 0

export function registerComposerFocusTarget(next: ComposerFocusTarget | null): void { target = next; lastSpaceAt = 0 }
export const isComposerFocused = (): boolean => target?.focused ?? false

export function focusComposer(): boolean {
  if (!target || target.focused) return false
  target.focus()
  return true
}

interface PrintableInputModifiers { readonly ctrl?: boolean; readonly meta?: boolean; readonly super?: boolean }

export function focusComposerOnPrintableInput(input: string, modifiers: PrintableInputModifiers = {}): boolean {
  if (modifiers.ctrl || modifiers.meta || modifiers.super || input.length !== 1 || input < ' ') return false
  return focusComposer()
}

export function resetComposerFocusTracking(): void { lastSpaceAt = 0 }

export function refocusComposerOnDoubleSpace(now: number = Date.now()): boolean {
  if (isComposerFocused()) { lastSpaceAt = 0; return false }
  const isDouble = lastSpaceAt > 0 && now - lastSpaceAt <= COMPOSER_DOUBLE_SPACE_MS
  lastSpaceAt = now
  return isDouble ? focusComposer() : false
}
