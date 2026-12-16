// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useSyncExternalStore } from 'react'
import { ATTACH_LIMIT, type AttachmentResult, type DraftAttachment } from '../superagentDrop.js'
import { attachmentDrafts } from './drafts.js'
import type { Snapshot } from './store.js'

// These panels unmount on navigation. Keep unsent text in this renderer only,
// including replies to a send that completes after its panel has gone away.
const drafts = new Map<string, string>()
const listeners = new Set<() => void>()
function subscribe(notify: () => void): () => void {
  listeners.add(notify)
  return () => listeners.delete(notify)
}

export function panelDraft(key: string) {
  const read = (): string => drafts.get(key) ?? ''
  const write = (value: string): void => {
    drafts.delete(key)
    if (value) drafts.set(key, value)
    if (drafts.size > 256) drafts.delete(drafts.keys().next().value!)
    for (const notify of listeners) notify()
  }
  const restore = (unsent: string): void => {
    const newer = read()
    if (unsent) write(newer && newer !== unsent ? unsent + '\n\n' + newer : unsent)
  }
  return { read, write, restore }
}

const media = attachmentDrafts<DraftAttachment>()
const loading = new Map<string, number>()
const notifyDrafts = () => { for (const notify of listeners) notify() }

export function panelAttachments(key: string) {
  const read = () => media.read(key)
  const pending = () => loading.get(key) ?? 0
  const update = (change: (files: DraftAttachment[]) => DraftAttachment[]) => {
    media.update(key, change)
    notifyDrafts()
  }
  const discard = (id: string) => {
    if (typeof window !== 'undefined') void window.xerxes?.superagentCall?.('superagent.discard', { id }).catch(() => { /* also expires in the daemon */ })
  }
  async function attach(files: readonly Promise<AttachmentResult>[]): Promise<string> {
    loading.set(key, pending() + files.length)
    notifyDrafts()
    const results = await Promise.allSettled(files), errors = new Set<string>()
    const added: DraftAttachment[] = []
    for (const result of results) {
      if (result.status === 'rejected') errors.add(result.reason instanceof Error ? result.reason.message : 'Unable to attach this file.')
      else if (!result.value.ok) errors.add(result.value.error)
      else added.push(result.value.attachment)
    }
    if (read().length + added.length > 4) {
      errors.add(ATTACH_LIMIT)
      for (const item of added.splice(0)) discard(item.id)
    }
    const remaining = pending() - files.length
    if (remaining) loading.set(key, remaining)
    else loading.delete(key)
    update(current => [...current, ...added])
    return [...errors].join(' ')
  }
  return {
    read, pending, attach,
    remove(id: string) { update(files => files.filter(f => f.id !== id)); discard(id) },
    take() { const files = read(); update(() => []); return files },
    restore(files: DraftAttachment[]) { if (files.length) update(current => [...files, ...current]) },
  }
}

export function usePanelAttachments(key: string) {
  const draft = panelAttachments(key)
  const files = useSyncExternalStore(subscribe, draft.read, draft.read)
  const preparing = useSyncExternalStore(subscribe, draft.pending, draft.pending) > 0
  return { ...draft, files, preparing }
}

export function usePanelDraft(key: string, initial = '') {
  const draft = panelDraft(key)
  const text = useSyncExternalStore(subscribe, draft.read, () => draft.read() || initial)
  return { ...draft, text }
}

export function useSideQuestionDraft(snap: Snapshot, initial = '') {
  return usePanelDraft(JSON.stringify(['side', snap.storageScope, snap.cwd, snap.currentId || snap.sessionKey]), initial)
}
