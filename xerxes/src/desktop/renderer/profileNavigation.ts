// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

// A single Settings dialog in this renderer owns the guard. Never impede a session change.
let guard: (() => boolean) | undefined
export function guardProfileNavigation(check: () => boolean): () => void {
  guard = check
  return () => { if (guard === check) guard = undefined }
}
export function allowProfileNavigation(): boolean { return guard?.() ?? true }
