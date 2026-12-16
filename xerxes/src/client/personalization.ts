// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Wire types shared by Desktop and its local daemon. No filesystem IDs or chat history. */
// Safety bounds, not product limits. Requests and replies carry a whole profile, so
// PROFILE_BYTES_LIMIT must stay below the daemon's 16 MiB socket frame and output caps.
export const PROFILE_TEXT_LIMIT = 10_000
export const PROFILE_NOTES_LIMIT = 10_000
export const PROFILE_IMPORT_LIMIT = PROFILE_NOTES_LIMIT
export const PROFILE_PASTE_LIMIT = 2_000_000
export const PROFILE_BYTES_LIMIT = 12 * 1024 * 1024
/** Most notes one request can recall, for a direct "what do you know about me?". */
export const PROFILE_RECALL_LIMIT = 200
export const PROFILE_CATEGORIES = ['background', 'communication', 'workflow', 'preference', 'experience'] as const
export type ProfileCategory = typeof PROFILE_CATEGORIES[number]
export type ProfileScope = 'global' | 'project'
export const LOCAL_PROFILE_SOURCES = ['legacy', 'claude', 'codex'] as const
export type LocalProfileSource = typeof LOCAL_PROFILE_SOURCES[number]
export type ProfileSource = 'manual' | 'chatgpt' | 'chat' | 'import' | 'paste' | LocalProfileSource
export const PROFILE_SOURCE_LABELS: Record<ProfileSource, string> = {
  manual: 'Added by you', chatgpt: 'ChatGPT import', chat: 'From chat', import: 'Imported', paste: 'Pasted text',
  legacy: 'USER.md', claude: 'Claude Code', codex: 'Codex',
}
export function isImportSource(source: unknown): source is ProfileImportEntry['source'] {
  return source === 'chatgpt' || source === 'import' || source === 'paste' || LOCAL_PROFILE_SOURCES.some(s => s === source)
}

/** File locations are for the preview only. Never persist them with a note. */
export interface LocalProfilePreview {
  source: LocalProfileSource
  path: string
  files: number
  drafts: Array<ProfileDraft & { readonly file: string }>
  duplicates: number
  sensitive: number
  unsafe: number
  unreadable: number
  binary: number
  large: number
  limited: boolean
}

export interface ProfileDraft {
  readonly text: string
  readonly category: ProfileCategory
  readonly scope: ProfileScope
}
export interface ProfileNote extends ProfileDraft {
  readonly id: string
  readonly source: ProfileSource
  readonly createdAt: number
  readonly updatedAt: number
}
export interface ProfileSuggestion extends ProfileNote { readonly replacesId?: string }
/** `excerpt` holds the relevant parts of a note too long to send whole. */
export interface ProfileMatch { readonly id: string; readonly reason: string; readonly excerpt?: string }
export interface ProfileSnapshot {
  readonly revision: number
  readonly enabled: boolean
  readonly learning: boolean
  readonly chatOff: boolean
  readonly notes: readonly ProfileNote[]
  readonly suggestions: readonly ProfileSuggestion[]
  readonly used: readonly ProfileMatch[]
}
export interface ProfileImportEntry {
  readonly note: ProfileDraft
  readonly source: 'chatgpt' | 'import' | 'paste' | LocalProfileSource
  readonly replaceId?: string
}
export type ProfileMutation =
  | { readonly action: 'configure'; readonly enabled: boolean; readonly learning: boolean }
  | { readonly action: 'chat'; readonly off: boolean }
  | { readonly action: 'save'; readonly note: ProfileDraft; readonly id?: string }
  | { readonly action: 'forget'; readonly id: string }
  | { readonly action: 'accept'; readonly id: string; readonly note: ProfileDraft; readonly replaceId?: string }
  | { readonly action: 'dismiss'; readonly id: string }
  | { readonly action: 'import'; readonly entries: readonly ProfileImportEntry[] }
