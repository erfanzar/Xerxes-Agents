// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Messages written before the model they were meant for could answer: while the
 * local model downloads, or while a change of mode waits for other work. Each
 * belongs to one chat and is kept across a restart of the app. Pictures are not
 * (image data never goes into web storage), so such a message then asks first.
 */

import { readStorage, writeStorage } from './storage.js'
import type { HeldMessage, LocalSetupThenView } from './types.js'

const HELD_KEY = 'xerxes.desktop.held.v1', CHOICE_KEY = 'xerxes.desktop.localChoice.v1'
const MAX_HELD = 20, MAX_TEXT = 200_000

export interface ChatPlace { readonly workspace: string; readonly sessionId: string; readonly blank: boolean }

/** Whether a message was written in this chat. One written before its chat had a first message belongs to the next empty chat in that folder. */
export const belongsHere = (held: HeldMessage, here: ChatPlace): boolean =>
  held.workspace === here.workspace && (held.sessionId !== '' && held.sessionId === here.sessionId || !held.started && here.blank)

const parse = (raw: string): unknown => { try { return JSON.parse(raw) } catch { return null } }
const str = (v: unknown): string => typeof v === 'string' ? v : ''
const rec = (v: unknown): Record<string, unknown> => typeof v === 'object' && v !== null ? v as Record<string, unknown> : {}

export function readHeld(): HeldMessage[] {
  const list = parse(readStorage(HELD_KEY, '[]'))
  return (Array.isArray(list) ? list : []).flatMap(item => {
    const h = rec(item), mode = h.mode
    if (!str(h.id) || !str(h.text) || (mode !== 'private' && mode !== 'hybrid' && mode !== 'cloud')) return []
    return [{ id: str(h.id), text: str(h.text), images: typeof h.images === 'number' ? h.images : 0, mode, workspace: str(h.workspace), sessionId: str(h.sessionId), started: h.started === true }]
  })
}
export const writeHeld = (list: readonly HeldMessage[]): void =>
  writeStorage(HELD_KEY, JSON.stringify(list.slice(-MAX_HELD).map(h => ({ id: h.id, text: h.text.slice(0, MAX_TEXT), images: h.images, mode: h.mode, workspace: h.workspace, sessionId: h.sessionId, started: h.started }))))

/** A choice of Local or Hybrid whose download did not finish, so that it can be offered again. */
export function readUnfinished(): LocalSetupThenView | null {
  const c = rec(parse(readStorage(CHOICE_KEY, 'null')))
  if (c.mode !== 'private' && c.mode !== 'hybrid') return null
  return { mode: c.mode, lead: c.lead === 'local' || c.lead === 'cloud' ? c.lead : null, profile: str(c.profile) || null, model: str(c.model) || null }
}
export const writeUnfinished = (choice: LocalSetupThenView | null): void => writeStorage(CHOICE_KEY, JSON.stringify(choice))
