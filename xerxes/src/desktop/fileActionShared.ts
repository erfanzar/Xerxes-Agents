// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Shared open/reveal file action contract for preload, renderer, and hosts. */

import { isAbsolutePath } from './chatMediaShared.js'

export const FILE_ACTION_CHANNEL = 'desktop:file-action'
export type FileAction = 'open' | 'reveal'
export interface FileActionRequest { readonly action: FileAction; readonly path: string; readonly cwd: string }
export type FileActionResult = { readonly ok: true } | { readonly ok: false; readonly error: string }

const plainText = (v: unknown): v is string => typeof v === 'string' && v.length > 0 && v.length <= 4096 && !/[\x00-\x1f\x7f]/.test(v)

export function fileActionRequestOf(value: unknown): FileActionRequest | { readonly error: string } {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return { error: 'the file request is not valid' }
  const { action, path, cwd } = value as Record<string, unknown>
  if (action !== 'open' && action !== 'reveal') return { error: 'the file action is not valid' }
  if (!plainText(path)) return { error: 'the file path is not valid' }
  if (!plainText(cwd) || !isAbsolutePath(cwd)) return { error: 'the task folder is not an absolute path' }
  return { action, path, cwd }
}

export function asFileActionResult(value: unknown): FileActionResult {
  if (value && typeof value === 'object' && (value as { ok?: unknown }).ok === true) return { ok: true }
  const error = value && typeof value === 'object' ? (value as { error?: unknown }).error : undefined
  return { ok: false, error: typeof error === 'string' && error ? error.slice(0, 300) : 'the file could not be opened' }
}
