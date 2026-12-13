// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Validated postMessage frames between the VS Code webview and extension host. */

export interface InvokeFrame { readonly kind: 'invoke'; readonly id: number; readonly channel: string; readonly args: readonly unknown[] }
export type ResultFrame =
  | { readonly kind: 'result'; readonly id: number; readonly ok: true; readonly value: unknown }
  | { readonly kind: 'result'; readonly id: number; readonly ok: false; readonly error: string }
export interface PushFrame { readonly kind: 'push'; readonly channel: string; readonly value: unknown }

const CHANNEL = /^[a-z][a-z0-9:-]{0,63}$/i

export function invokeFrame(value: unknown): InvokeFrame | null {
  if (!value || typeof value !== 'object') return null
  const f = value as Record<string, unknown>
  return f.kind === 'invoke' && Number.isSafeInteger(f.id) && typeof f.channel === 'string' && CHANNEL.test(f.channel) && Array.isArray(f.args) && f.args.length <= 8
    ? { kind: 'invoke', id: f.id as number, channel: f.channel, args: f.args }
    : null
}

export function hostFrame(value: unknown): ResultFrame | PushFrame | null {
  if (!value || typeof value !== 'object') return null
  const f = value as Record<string, unknown>
  if (f.kind === 'result' && Number.isSafeInteger(f.id)) {
    return f.ok === true
      ? { kind: 'result', id: f.id as number, ok: true, value: f.value }
      : { kind: 'result', id: f.id as number, ok: false, error: typeof f.error === 'string' ? f.error : 'Request failed' }
  }
  return f.kind === 'push' && typeof f.channel === 'string' && CHANNEL.test(f.channel)
    ? { kind: 'push', channel: f.channel, value: f.value }
    : null
}
