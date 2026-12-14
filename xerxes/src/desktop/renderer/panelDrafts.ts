// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useSyncExternalStore } from 'react'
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
    write(newer && newer !== unsent ? unsent + '\n\n' + newer : unsent)
  }
  return { read, write, restore }
}

export function usePanelDraft(key: string, initial = '') {
  const draft = panelDraft(key)
  const text = useSyncExternalStore(subscribe, draft.read, () => draft.read() || initial)
  return { ...draft, text }
}

export function useSideQuestionDraft(snap: Snapshot, initial = '') {
  return usePanelDraft(JSON.stringify(['side', snap.storageScope, snap.cwd, snap.currentId || snap.sessionKey]), initial)
}
