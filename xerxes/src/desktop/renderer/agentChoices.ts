// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useSyncExternalStore } from 'react'

import { isVscodeHost } from './host.js'
import { readStorage, writeStorage } from './storage.js'

/**
 * Whether the app shows its agent controls: running another agent (Claude
 * Code, Codex, Antigravity) instead of Xerxes, the harness mode, and how
 * eagerly a task splits itself up. Most people pick a model and start, so
 * these stay out of the way until someone turns them on in Settings.
 */

const KEY = 'xerxes.desktop.showAgents.v1', CHANGED = 'xerxes:show-agents'

/** VS Code has no such setting and always shows them. */
export const showsAgentChoices = (): boolean => isVscodeHost() || readStorage(KEY) === 'on'

export function setShowsAgentChoices(on: boolean): void {
  writeStorage(KEY, on ? 'on' : 'off')
  if (typeof window !== 'undefined') window.dispatchEvent(new Event(CHANGED))
}

export const useShowsAgentChoices = (): boolean => useSyncExternalStore(
  listener => { window.addEventListener(CHANGED, listener); return () => window.removeEventListener(CHANGED, listener) },
  showsAgentChoices, showsAgentChoices,
)
