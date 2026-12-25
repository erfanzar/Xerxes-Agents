// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AttachedFile } from '../attachFilesShared.js'
import type { ComposerImage, FreshDraft } from '../freshTask.js'

type DraftStorage = Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>
const MAX_CACHED_DRAFTS = 256
const memory = new Map<string, string>()
const pending = new Map<string, ReturnType<typeof setTimeout>>()
// Attachments stay in this renderer, keyed like text. Never put base64 data in web storage.
export function attachmentDrafts<T>() {
  const attachments = new Map<string, T[]>()
  const empty: T[] = []
  const read = (key: string) => attachments.get(key) ?? empty
  const update = (key: string, change: (files: T[]) => T[]): T[] => {
    const next = change(read(key))
    attachments.delete(key)
    if (next.length) attachments.set(key, next)
    if (attachments.size > 8) attachments.delete(attachments.keys().next().value!)
    return next
  }
  return { read, update }
}

export const { read: readDraftImages, update: updateDraftImages } = attachmentDrafts<ComposerImage>()

export const { read: readDraftFiles, update: updateDraftFiles } = attachmentDrafts<AttachedFile>()

export function composerDraft(key: string): FreshDraft | undefined {
  const text = readDraft(key), images = readDraftImages(key)
  return text || images.length ? { kind: 'composer', text, images } : undefined
}

export function draftKey(workspace: string, session: string): string {
  return `xerxes.desktop.draft.v1:${JSON.stringify([workspace, session])}`
}

export interface DraftIdentity { key: string; workspace: string; sessionId: string }

function setMemory(key: string, text: string): void {
  if (memory.has(key)) memory.delete(key)
  else if (memory.size >= MAX_CACHED_DRAFTS) { const first = memory.keys().next().value; if (first !== undefined) memory.delete(first) }
  memory.set(key, text)
}

export function acceptedDraft(origin: DraftIdentity, current: DraftIdentity, sent: string, text: string): string {
  if (readDraft(origin.key) === sent) writeDraft(origin.key, '')
  if (origin.key !== current.key || text !== sent) return text
  writeDraft(current.key, '')
  return ''
}

export function transitionDraft(previous: DraftIdentity, next: DraftIdentity, text: string): string {
  writeDraft(previous.key, text)
  if (previous.key === next.key) return text
  const saved = readDraft(next.key)
  if (!previous.sessionId && next.sessionId && previous.workspace === next.workspace && text && !saved) {
    writeDraft(next.key, text); writeDraft(previous.key, '')
    return text
  }
  return saved
}

function windowStorage(): DraftStorage | undefined {
  try { return window.sessionStorage } catch { return undefined }
}

export function readDraft(key: string, storage = windowStorage()): string {
  if (memory.has(key)) return memory.get(key)!
  try { return storage?.getItem(key) ?? '' } catch { return memory.get(key) ?? '' }
}

export function queueDraft(key: string, text: string): void {
  setMemory(key, text)
  if (!pending.has(key)) {
    const timer = setTimeout(() => flushDraft(key), 250)
    ;(timer as { unref?: () => void }).unref?.()
    pending.set(key, timer)
  }
}

export function flushDraft(key: string, storage = windowStorage()): void {
  if (pending.has(key)) writeDraft(key, memory.get(key) ?? '', storage)
}

export function writeDraft(key: string, text: string, storage = windowStorage()): void {
  const timer = pending.get(key)
  if (timer !== undefined) { clearTimeout(timer); pending.delete(key) }
  setMemory(key, text)
  try { if (text) storage?.setItem(key, text); else storage?.removeItem(key) } catch { /* in-memory fallback */ }
}

const DRAFT_PREFIX = 'xerxes.desktop.draft.v1:'
export const UPDATE_DRAFT_STASH_KEY = 'xerxes.desktop.update-draft-stash.v1'
const STASH_TTL_MS = 30 * 60 * 1000, STASH_MAX_BYTES = 2 * 1024 * 1024
type StashStorage = Pick<Storage, 'getItem' | 'setItem' | 'removeItem' | 'key' | 'length'>

/** Before an owner-confirmed update quit: copy text drafts (never attachments) to one persistent, short-lived stash. */
export function stashDraftsForUpdate(session: StashStorage | undefined = windowStorage() as StashStorage | undefined, persistent: Pick<Storage, 'setItem'> | undefined = (() => { try { return window.localStorage } catch { return undefined } })(), now = Date.now()): number {
  for (const key of [...pending.keys()]) flushDraft(key, session)
  const drafts: Record<string, string> = {}
  try {
    for (let i = 0; session && i < session.length; i++) {
      const key = session.key(i)
      if (key?.startsWith(DRAFT_PREFIX)) { const text = session.getItem(key); if (text) drafts[key] = text }
    }
  } catch { /* fall back to memory below */ }
  for (const [key, text] of memory) if (key.startsWith(DRAFT_PREFIX) && text && drafts[key] === undefined) drafts[key] = text
  const body = JSON.stringify({ at: now, drafts })
  if (Object.keys(drafts).length === 0 || body.length > STASH_MAX_BYTES) return 0
  try { persistent?.setItem(UPDATE_DRAFT_STASH_KEY, body) } catch { return 0 }
  return Object.keys(drafts).length
}

/** On launch: restore a fresh stash once, never overwriting a newer draft, then delete it. */
export function restoreUpdateDrafts(session: DraftStorage | undefined = windowStorage(), persistent: Pick<Storage, 'getItem' | 'removeItem'> | undefined = (() => { try { return window.localStorage } catch { return undefined } })(), now = Date.now()): number {
  let raw: string | null | undefined
  try { raw = persistent?.getItem(UPDATE_DRAFT_STASH_KEY); persistent?.removeItem(UPDATE_DRAFT_STASH_KEY) } catch { return 0 }
  if (!raw) return 0
  let restored = 0
  try {
    const parsed = JSON.parse(raw) as { at?: unknown; drafts?: unknown }
    if (typeof parsed.at !== 'number' || now - parsed.at > STASH_TTL_MS || now < parsed.at || typeof parsed.drafts !== 'object' || parsed.drafts === null) return 0
    for (const [key, text] of Object.entries(parsed.drafts as Record<string, unknown>)) {
      if (!key.startsWith(DRAFT_PREFIX) || typeof text !== 'string' || !text || readDraft(key, session)) continue
      writeDraft(key, text.slice(0, 200_000), session); restored++
    }
  } catch { return 0 }
  return restored
}
