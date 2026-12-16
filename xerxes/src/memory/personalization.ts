// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, randomUUID } from 'node:crypto'
import { homedir } from 'node:os'
import { isAbsolute, resolve } from 'node:path'
import { isImportSource, PROFILE_IMPORT_LIMIT, PROFILE_RECALL_LIMIT, type ProfileDraft, type ProfileMatch, type ProfileNote, type ProfileSnapshot, type ProfileSource } from '../client/personalization.js'
import { comparableText, profileConflict, profileIndex, sameProfileText, type ProfileIndex } from '../client/personalizationRecall.js'
import { xerxesHome } from '../daemon/paths.js'
import { accessProfile, draft, fields, invalid, MAX_BLOCKED, MAX_NOTES, MAX_OFF, MAX_PENDING, PersonalizationError, type ProfileFile, type Row } from './personalizationFile.js'
import { isPlainRecord } from './shared.js'

export { PersonalizationError }

/** Only the daemon constructs this binding. No paths or chat IDs in mutation payloads. */
export interface ProfileContext { readonly projectRoot: string; readonly sessionId: string }
interface ChatKeys { readonly project: string; readonly chat: string }
type Keys = ChatKeys | { readonly project: null; readonly chat: null }
const globalKeys = { project: null, chat: null } as const
interface Use extends ProfileMatch { readonly updatedAt: number }
const hash = (value: string): string => createHash('sha256').update(value, 'utf8').digest('hex')
function keys(ctx: ProfileContext): ChatKeys {
  if (!isAbsolute(ctx.projectRoot) || !ctx.sessionId.trim()) invalid('Personal memory requires a local project and chat.')
  // Use the already bound session root. Re-resolving symlinks mid-chat could
  // silently switch the namespace (and reset this chat's explicit exclusion).
  const project = hash(resolve(ctx.projectRoot))
  return { project, chat: hash(`${project}\0${ctx.sessionId}`) }
}
const visible = (row: Row, keys: Keys): boolean => row.project === null || row.project === keys.project
const stale = (): never => { throw new PersonalizationError('stale', 'Personal memory changed. Refresh and review the latest notes before saving.') }
const atLimit = (message: string): never => { throw new PersonalizationError('limit', message) }

function find(rows: Row[], k: Keys, id: unknown): Row {
  if (typeof id !== 'string') invalid()
  return rows.find(row => row.note.id === id && visible(row, k)) ?? stale()
}

// Keep only a scoped one-way digest after dismissal/deletion. A global dismissal
// also suppresses project suggestions. Never evict old digests to make room.
function fingerprint(project: string | null, text: string): string {
  return hash(`${project ?? 'global'}\0${text.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '')}`)
}
function block(file: ProfileFile, row: Row): void {
  const digest = fingerprint(row.project, row.note.text)
  if (file.blocked.length < MAX_BLOCKED && !file.blocked.includes(digest)) file.blocked.push(digest)
  if (file.blocked.length === MAX_BLOCKED) file.learning = false
}

function create(note: ProfileDraft, source: ProfileSource, k: Keys, old?: Row): Row {
  if (note.scope === 'project' && !k.project) invalid('Open a private Xerxes chat to save project notes.')
  const now = Date.now(), previous = old?.note
  return {
    project: note.scope === 'project' ? k.project : null,
    note: { ...note, source, id: previous?.id ?? randomUUID(), createdAt: previous?.createdAt ?? now,
      updatedAt: previous ? Math.max(now, previous.updatedAt + 1) : now },
  }
}

/** Retire pending versions together with their target. A later accept must never
 * silently replace a newly edited note or bring back a forgotten correction. */
function retire(file: ProfileFile, old: Row): void {
  block(file, old)
  file.pending = file.pending.filter(row => {
    if (row.project !== old.project || !profileConflict(row.note, [old.note])) return true
    block(file, row)
    return false
  })
}

const visibleIndex = (file: ProfileFile, k: Keys): ProfileIndex => profileIndex(file.notes.filter(row => visible(row, k)).map(row => row.note))

function approve(file: ProfileFile, k: Keys, note: ProfileDraft, source: ProfileSource, old?: Row, index = visibleIndex(file, k)): Row {
  const next = create(note, source, k, old)
  if (old) index.remove(old.note)
  if (index.duplicate(note)) throw new PersonalizationError('duplicate', 'That note is already saved in this scope.')
  if (index.conflict(note)) throw new PersonalizationError('conflict', 'This conflicts with a saved note. Review and replace that note instead.')
  if (old) {
    retire(file, old)
    file.notes[file.notes.indexOf(old)] = next
  } else {
    if (file.notes.length >= MAX_NOTES) atLimit('Personal memory is full. Forget a note before adding more.')
    file.notes.push(next)
  }
  index.add(next.note)
  return next
}

/** An approved note answers any pending suggestion with the same text. */
function settle(file: ProfileFile, approved: readonly Row[]): void {
  if (!file.pending.length) return
  const key = (row: Row) => `${row.project ?? 'global'}\0${comparableText(row.note.text)}`
  const saved = new Set(approved.map(key))
  file.pending = file.pending.filter(row => !saved.has(key(row)))
}

function replaceTarget(file: ProfileFile, k: Keys, note: ProfileDraft, id: unknown): Row | undefined {
  if (id === undefined) return
  const target = find(file.notes, k, id)
  if (target.note.scope !== note.scope || !profileConflict(note, [target.note])) stale()
  return target
}

/** Validate the entire untrusted update under the same CAS lock as its write.
 * Mutate only this freshly decoded copy. Any failed entry aborts the whole batch. */
function change(file: ProfileFile, k: Keys, m: unknown): void {
  if (!isPlainRecord(m)) invalid()
  switch (m.action) {
    case 'configure':
      fields(m, 'action enabled learning')
      if (typeof m.enabled !== 'boolean' || typeof m.learning !== 'boolean') invalid()
      if (m.learning && file.blocked.length === MAX_BLOCKED) atLimit('Suggestion suppression storage is full. Automatic suggestions are disabled.')
      file.enabled = m.enabled
      file.learning = m.learning
      return
    case 'chat':
      fields(m, 'action off')
      if (!k.chat || typeof m.off !== 'boolean') invalid()
      file.off = file.off.filter(v => v !== k.chat)
      if (m.off) {
        if (file.off.length >= MAX_OFF) atLimit('Chat exclusion storage is full. Disable personal memory in Settings instead.')
        file.off.push(k.chat)
      }
      return
    case 'save': {
      fields(m, 'action note id')
      const old = m.id === undefined ? undefined : find(file.notes, k, m.id)
      return settle(file, [approve(file, k, draft(m.note), old?.note.source ?? 'manual', old)])
    }
    case 'forget': {
      fields(m, 'action id')
      const old = find(file.notes, k, m.id)
      retire(file, old)
      file.notes.splice(file.notes.indexOf(old), 1)
      return
    }
    case 'dismiss':
    case 'accept': {
      fields(m, m.action === 'dismiss' ? 'action id' : 'action id note replaceId')
      const suggestion = find(file.pending, k, m.id)
      block(file, suggestion)
      file.pending.splice(file.pending.indexOf(suggestion), 1)
      if (m.action === 'dismiss') return
      const note = draft(m.note)
      return settle(file, [approve(file, k, note, 'chat', replaceTarget(file, k, note, m.replaceId))])
    }
    case 'import': {
      fields(m, 'action entries')
      if (!Array.isArray(m.entries) || !m.entries.length || m.entries.length > PROFILE_IMPORT_LIMIT) invalid(`Select 1–${PROFILE_IMPORT_LIMIT} notes to import.`)
      const replaced = new Set<string>(), approved: Row[] = [], index = visibleIndex(file, k)
      for (const entry of m.entries as unknown[]) {
        fields(entry, 'note source replaceId')
        const { source } = entry
        if (!isImportSource(source)) invalid()
        const note = draft(entry.note), old = replaceTarget(file, k, note, entry.replaceId)
        if (old) {
          if (replaced.has(old.note.id)) invalid('Select only one replacement for each saved note.')
          replaced.add(old.note.id)
        }
        approved.push(approve(file, k, note, source, old, index))
      }
      return settle(file, approved)
    }
    default: invalid()
  }
}

/** A private per-owner store. No raw messages, imported files, project paths,
 * or session keys are retained. Even recall evidence is process-local only. */
export class PersonalizationStore {
  private readonly home: string
  private readonly usage = new Map<string, Use[]>()

  constructor(home = xerxesHome(), private readonly userHome = homedir()) { this.home = resolve(home) }

  private snapshot(file: ProfileFile, k: Keys): ProfileSnapshot {
    const notes = file.notes.filter(row => visible(row, k)).map(row => row.note)
    const pending = file.pending.filter(row => visible(row, k)), index = profileIndex(pending.length ? notes : [])
    const suggestions = pending.map(({ note }) => {
      const target = index.conflict(note)
      return target ? { ...note, replacesId: target.id } : note
    })
    const chatOff = k.chat !== null && file.off.includes(k.chat)
    const used = !k.chat || !file.enabled || chatOff ? [] : (this.usage.get(k.chat) ?? [])
      .filter(use => notes.some(n => n.id === use.id && n.updatedAt === use.updatedAt))
      .map(({ id, reason }) => ({ id, reason }))
    return { revision: file.revision, enabled: file.enabled, learning: file.learning, chatOff, notes, suggestions, used }
  }

  async get(ctx: ProfileContext | null): Promise<ProfileSnapshot> {
    const k = ctx === null ? globalKeys : keys(ctx)
    return accessProfile(this.home, false, file => this.snapshot(file, k))
  }

  async update(ctx: ProfileContext | null, revision: number, mutation: unknown, eligible?: () => boolean): Promise<ProfileSnapshot> {
    const k = ctx === null ? globalKeys : keys(ctx)
    const snapshot = await accessProfile(this.home, true, file => {
      if (eligible && !eligible()) throw new PersonalizationError('unavailable', 'The private chat is no longer active.')
      if (revision !== file.revision) stale()
      change(file, k, mutation)
      file.revision++
      return this.snapshot(file, k)
    })
    if (!snapshot.enabled) this.usage.clear()
    else if (snapshot.chatOff && k.chat) this.usage.delete(k.chat)
    return snapshot
  }

  async suggest(ctx: ProfileContext, drafts: readonly ProfileDraft[], eligible?: () => boolean): Promise<ProfileSnapshot> {
    const k = keys(ctx)
    return accessProfile(this.home, true, file => {
      if (eligible && !eligible()) throw new PersonalizationError('unavailable', 'The private chat is no longer active.')
      if (!file.learning || file.off.includes(k.chat) || file.blocked.length === MAX_BLOCKED) return this.snapshot(file, k)
      let changed = false
      for (const candidate of drafts.slice(0, 10)) {
        if (file.pending.length >= MAX_PENDING) break
        const note = draft(candidate)
        if (file.blocked.includes(fingerprint(null, note.text)) || file.blocked.includes(fingerprint(k.project, note.text))) continue
        if ([...file.notes, ...file.pending].some(row => visible(row, k) && sameProfileText(row.note.text, note.text))) continue
        file.pending.push(create(note, 'chat', k))
        changed = true
      }
      if (changed) file.revision++
      return this.snapshot(file, k)
    })
  }

  async recordUsed(ctx: ProfileContext, snapshot: ProfileSnapshot, matches: readonly ProfileMatch[]): Promise<void> {
    const k = keys(ctx)
    this.usage.delete(k.chat)
    if (!matches.length || !snapshot.enabled || snapshot.chatOff) return
    await accessProfile(this.home, false, file => {
      if (!file.enabled || file.off.includes(k.chat)) return
      const uses: Use[] = []
      for (const { id, reason } of matches.slice(0, PROFILE_RECALL_LIMIT)) {
        const original = snapshot.notes.find(n => n.id === id)
        if (original && file.notes.some(row => visible(row, k) && row.note.id === id && row.note.updatedAt === original.updatedAt)) {
          uses.push({ id, reason: reason.slice(0, 200), updatedAt: original.updatedAt })
        }
      }
      if (this.usage.size >= 256) this.usage.delete(this.usage.keys().next().value!)
      this.usage.set(k.chat, uses)
    })
  }

  async legacy(): Promise<string> {
    const { scanUserProfile } = await import('./personalizationSources.js')
    const result = await scanUserProfile(this.home, this.userHome)
    if (result.unsafe || result.binary || result.large || result.unreadable) {
      throw new PersonalizationError('unavailable', 'Cannot safely preview the local USER.md. Check permissions and the 32 KiB size limit.')
    }
    return result.drafts.map(n => n.text).join('\n')
  }

  async scan() {
    const { scanLocalProfiles } = await import('./personalizationSources.js')
    return scanLocalProfiles(this.home, this.userHome)
  }
}
