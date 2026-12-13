// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Bounded LRU text draft store with optional Web Storage persistence. Browser-safe. */

export interface DraftStore { get(key: string): string; set(key: string, text: string): void; clear(key: string): void }
export interface DraftStorage { getItem(key: string): string | null; setItem(key: string, value: string): void; removeItem(key: string): void }
export interface DraftStoreOptions { readonly storage?: DraftStorage | null; readonly maxLength?: number }

export const DRAFT_STORAGE_KEY = 'xerxes.drafts.v1'
export const DRAFT_MAX_LENGTH = 20_000

function browserStorage(): DraftStorage | null {
  try { return (globalThis as { localStorage?: DraftStorage }).localStorage ?? null } catch { return null }
}

function load(storage: DraftStorage | null, limit: number, maxLength: number): Map<string, string> {
  const drafts = new Map<string, string>()
  if (!storage) return drafts
  try {
    const raw = storage.getItem(DRAFT_STORAGE_KEY)
    const parsed = raw ? (JSON.parse(raw) as unknown) : undefined
    if (!Array.isArray(parsed)) return drafts
    for (const entry of parsed) {
      if (Array.isArray(entry) && typeof entry[0] === 'string' && typeof entry[1] === 'string' && entry[1] !== '') {
        drafts.set(entry[0], entry[1].slice(0, maxLength))
      }
    }
  } catch { return new Map() }
  while (drafts.size > limit) drafts.delete(drafts.keys().next().value as string)
  return drafts
}

export function createDraftStore(limit = 50, options: DraftStoreOptions = {}): DraftStore {
  const storage = options.storage === undefined ? browserStorage() : options.storage
  const maxLength = options.maxLength ?? DRAFT_MAX_LENGTH
  const drafts = load(storage, limit, maxLength)
  const persist = (): void => {
    if (!storage) return
    try {
      if (drafts.size === 0) storage.removeItem(DRAFT_STORAGE_KEY)
      else storage.setItem(DRAFT_STORAGE_KEY, JSON.stringify([...drafts.entries()]))
    } catch { /* quota or disabled */ }
  }
  return {
    get: key => drafts.get(key) ?? '',
    set(key, text) {
      const value = text.slice(0, maxLength)
      if (!value) { if (drafts.delete(key)) persist(); return }
      drafts.delete(key)
      drafts.set(key, value)
      while (drafts.size > limit) {
        const oldest = drafts.keys().next().value
        if (oldest === undefined) break
        drafts.delete(oldest)
      }
      persist()
    },
    clear: key => { if (drafts.delete(key)) persist() },
  }
}

export function draftAfterAccepted(current: string, sent: string): string {
  if (current === sent || current.trim() === sent.trim()) return ''
  return current.startsWith(sent) ? current.slice(sent.length).replace(/^\s+/, '') : current
}
