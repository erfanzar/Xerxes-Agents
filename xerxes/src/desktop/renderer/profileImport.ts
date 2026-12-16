// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { PROFILE_IMPORT_LIMIT, PROFILE_PASTE_LIMIT, type LocalProfilePreview, type ProfileDraft, type ProfileImportEntry, type ProfileNote, type ProfileScope } from '../../client/personalization.js'
import { CHAT_DRAFTS, comparableText, extractProfileDrafts, profileIndex, profileTextProblem } from '../../client/personalizationRecall.js'
import { isPrivateProblem, parseProfileText, type ProfileRejection } from '../../client/profileParse.js'
import type { ImportInput } from './profileImportFiles.js'
import { ProfileImportError, yieldImport } from './profileImportZip.js'

export const tooLong = `This text is over the safety limit of ${PROFILE_PASTE_LIMIT.toLocaleString('en-US')} characters. Import it in two parts.`

export interface ImportCandidate {
  note: ProfileDraft
  file?: string
  source: ProfileImportEntry['source']
  selected: boolean
  replacement: string | null
}

export interface ImportPreview {
  candidates: ImportCandidate[]
  /** Chat messages without a preference or fact. Anything else left out is in `rejected`. */
  skipped: number
  rejected: ProfileRejection[]
  sources?: Array<Omit<LocalProfilePreview, 'drafts'> & { count: number }>
}

export async function previewImport(input: ImportInput, selected: ReadonlySet<number>, scope: ProfileScope, source: ImportCandidate['source'], signal: AbortSignal): Promise<ImportPreview> {
  const candidates: ImportCandidate[] = [], rejected: ProfileRejection[] = [], seen = new Set<string>()
  let skipped = input.skipped
  function add(note: ProfileDraft) {
    const problem = profileTextProblem(note.text), key = `${note.scope}\0${comparableText(note.text)}`
    const reason = problem ?? (seen.has(key) ? 'Repeated in this import.' :
      candidates.length >= PROFILE_IMPORT_LIMIT ? `Over the safety limit of ${PROFILE_IMPORT_LIMIT.toLocaleString('en-US')} notes in one import.` : undefined)
    if (reason) rejected.push(isPrivateProblem(reason) ? { reason } : { reason, text: note.text })
    else { seen.add(key); candidates.push({ note, source, selected: false, replacement: null }) }
  }
  await yieldImport(signal)
  let next = performance.now() + 10
  for (const draft of input.drafts) {
    add(draft)
    if (performance.now() >= next) { await yieldImport(signal); next = performance.now() + 10 }
  }
  if (input.summary != null) {
    if (input.summary.length > PROFILE_PASTE_LIMIT) throw new ProfileImportError(tooLong)
    const parsed = parseProfileText(input.summary, scope)
    rejected.push(...parsed.rejected)
    for (const draft of parsed.drafts) add(draft)
  }
  for (const [index, thread] of input.threads.entries()) {
    if (!selected.has(index)) continue
    for (const turn of thread.turns) {
      const drafts = extractProfileDrafts(turn, 'chat', scope)
      if (!drafts.length) skipped++
      if (drafts.length === CHAT_DRAFTS) {
        const start = turn.replace(/\s+/g, ' ').trim().slice(0, 200), reason = `Only the first ${CHAT_DRAFTS} notes are read from one chat message. Paste this message to read all of it.`
        rejected.push(isPrivateProblem(profileTextProblem(start)) ? { reason } : { reason, text: start })
      }
      for (const draft of drafts) add(draft)
      if (performance.now() >= next) { await yieldImport(signal); next = performance.now() + 10 }
    }
  }
  signal.throwIfAborted()
  return { candidates, skipped, rejected }
}

/** Reuse the same unchecked, editable review as pasted notes and exports. */
export async function previewLocalSources(scan: () => Promise<LocalProfilePreview[]>, scope: ProfileScope, signal: AbortSignal): Promise<ImportPreview> {
  signal.throwIfAborted()
  const results = await scan()
  signal.throwIfAborted()
  const candidates: ImportCandidate[] = [], rejected: ProfileRejection[] = [], seen = new Set<string>(), sources: NonNullable<ImportPreview['sources']> = []
  for (const { drafts, ...stats } of results) {
    const input = { threads: [], drafts: drafts.map(({ text, category }) => ({ text, category, scope })), skipped: 0 }
    const files = new Map(drafts.map(draft => [draft.text, draft.file]))
    const batch = await previewImport(input, new Set(), scope, stats.source, signal)
    const start = candidates.length
    rejected.push(...batch.rejected)
    for (const item of batch.candidates) {
      const key = comparableText(item.note.text)
      if (seen.has(key)) stats.duplicates++
      else { seen.add(key); candidates.push({ ...item, file: files.get(item.note.text) ?? stats.path }) }
    }
    sources.push({ ...stats, count: candidates.length - start })
  }
  signal.throwIfAborted()
  return { candidates, sources, skipped: 0, rejected }
}

/** Only approved draft fields leave the renderer. Validate the entire selection
 * again after every edit; never let a replacement toggle authorize a different note. */
export function reviewSelection(candidates: readonly ImportCandidate[], notes: readonly ProfileNote[], saved = profileIndex(notes)) {
  const pending = profileIndex()
  const entries: ProfileImportEntry[] = []
  let blocked = false
  const checks = candidates.map(({ note: draft, source, selected, replacement }, index) => {
    const note = { text: draft.text.trim(), category: draft.category, scope: draft.scope }
    const conflict = saved.conflict(note)
    let error = profileTextProblem(note.text)
    if (!error && saved.duplicate(note)) error = 'Already saved in this scope.'
    if (selected) {
      if (!error && (pending.duplicate(note) || pending.conflict(note))) error = 'Another checked note overlaps. Choose one or edit it.'
      if (!error && conflict && replacement !== conflict.id) error = 'Confirm replacement or uncheck this note.'
      if (error) blocked = true
      else {
        entries.push({ note, source, ...(conflict ? { replaceId: conflict.id } : {}) })
        pending.add({ ...note, source, id: String(index), createdAt: 0, updatedAt: 0 })
      }
    }
    return { error, conflict }
  })
  return { checks, entries: blocked || entries.length > PROFILE_IMPORT_LIMIT ? [] : entries }
}

/** Check every note that can be saved as it stands, keeping replacements the owner already confirmed.
 * Duplicates and conflicts stay unchecked, each with its reason on the card. */
export function selectImportable(candidates: readonly ImportCandidate[], notes: readonly ProfileNote[]): ImportCandidate[] {
  const pending = profileIndex(), saved = profileIndex(notes)
  return candidates.map((candidate, index) => {
    const draft = candidate.note, note = { ...draft, text: draft.text.trim() }
    const conflict = saved.conflict(note)
    if (profileTextProblem(note.text) || saved.duplicate(note) || pending.duplicate(note) || pending.conflict(note) ||
      (conflict && candidate.replacement !== conflict.id)) return { ...candidate, selected: false }
    pending.add({ ...note, source: candidate.source, id: String(index), createdAt: 0, updatedAt: 0 })
    return { ...candidate, selected: true }
  })
}
