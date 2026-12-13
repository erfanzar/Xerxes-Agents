// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export interface HintItem { readonly kind?: 'command' | 'skill'; readonly value: string; readonly label: string; readonly meta: string }

export function wantsHints(draft: string): boolean {
  if (/\s$/.test(draft) && draft.trim() !== '/skill') return false
  const text = draft.trim()
  return text.startsWith('/') && (!/\s/.test(text) || /^\/skill\s+\S*$/.test(text))
}

export const applyCompletion = (value: string): string => (/\S$/.test(value) ? `${value} ` : value)
