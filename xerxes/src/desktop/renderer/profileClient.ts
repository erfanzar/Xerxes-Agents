// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isImportSource, LOCAL_PROFILE_SOURCES, PROFILE_CATEGORIES, PROFILE_IMPORT_LIMIT, PROFILE_TEXT_LIMIT, type LocalProfilePreview, type ProfileMutation, type ProfileNote, type ProfileSnapshot, type ProfileSuggestion } from '../../client/personalization.js'
import { profileTextProblem } from '../../client/personalizationRecall.js'
import { isPlainObject } from '../../client/wireSchema.js'
import { isVscodeHost } from './host.js'
import { store, type Snapshot } from './store.js'

export function profileAvailable(snap: Snapshot): boolean {
  return snap.personalizationSupported === true && !isVscodeHost() && snap.storageScope === '' &&
    snap.connection === 'online' && !snap.noWorkspace && !snap.navigating && !snap.acpConnecting &&
    (!snap.acpBinding || snap.acpBinding.transport === 'native') && (!snap.savedAcpBinding || snap.savedAcpBinding.transport === 'native') &&
    Boolean(snap.sessionKey && snap.currentId && snap.cwd)
}

// Never broaden the composer gate above. The global route goes to a separate
// owner socket, even when the local window happens to show an external agent.
export function profileSettingsMode(snap: Snapshot): 'chat' | 'global' | null {
  if (isVscodeHost() || snap.storageScope !== '' || snap.navigating || snap.acpConnecting) return null
  if (profileAvailable(snap)) return 'chat'
  return snap.noWorkspace || snap.connection !== 'connecting' ? 'global' : null
}

export function profileKey(snap: Snapshot): string {
  return JSON.stringify([snap.storageScope, snap.noWorkspace, snap.sessionKey, snap.currentId, snap.cwd, snap.sessionOpenRevision, profileSettingsMode(snap)])
}

const validNumber = (n: unknown): n is number => typeof n === 'number' && Number.isSafeInteger(n) && n >= 0
const validId = (id: unknown): id is string => typeof id === 'string' && id.length > 0 && id.length <= 256
function validNote(row: unknown): row is ProfileNote {
  return isPlainObject(row) && validId(row.id) && typeof row.text === 'string' && Boolean(row.text.trim()) && row.text.length <= PROFILE_TEXT_LIMIT &&
    PROFILE_CATEGORIES.some(c => c === row.category) && (row.scope === 'project' || row.scope === 'global') &&
    (row.source === 'manual' || row.source === 'chat' || isImportSource(row.source)) && validNumber(row.createdAt) && validNumber(row.updatedAt)
}
function validSuggestion(row: unknown): row is ProfileSuggestion {
  return validNote(row) && (!('replacesId' in row) || validId(row.replacesId))
}
function validSnapshot(data: unknown, snap: Snapshot): data is ProfileSnapshot {
  if (!isPlainObject(data) || !validNumber(data.revision) || typeof data.enabled !== 'boolean' || typeof data.learning !== 'boolean' ||
    typeof data.chatOff !== 'boolean' || !Array.isArray(data.notes) || !data.notes.every(validNote) || !Array.isArray(data.suggestions) ||
    !data.suggestions.every(validSuggestion) || !Array.isArray(data.used)) return false
  if (!profileAvailable(snap) && (data.chatOff || data.used.length || [...data.notes, ...data.suggestions].some(n => n.scope !== 'global'))) return false
  const ids = new Set(data.notes.map(n => n.id))
  if (ids.size !== data.notes.length || !data.used.every((r: unknown) => isPlainObject(r) && validId(r.id) && ids.has(r.id) && typeof r.reason === 'string')) return false
  for (const suggestion of data.suggestions) {
    if (ids.has(suggestion.id)) return false
    ids.add(suggestion.id)
  }
  return true
}

function validSource(row: unknown, index: number): row is LocalProfilePreview {
  return isPlainObject(row) && row.source === LOCAL_PROFILE_SOURCES[index] && typeof row.path === 'string' && !!row.path &&
    [row.files, row.duplicates, row.sensitive, row.unsafe, row.unreadable, row.binary, row.large].every(validNumber) &&
    typeof row.limited === 'boolean' && Array.isArray(row.drafts) && row.drafts.length <= PROFILE_IMPORT_LIMIT &&
    row.drafts.every((n: unknown) => isPlainObject(n) && typeof n.file === 'string' && n.scope === 'global' && PROFILE_CATEGORIES.some(c => c === n.category) &&
      typeof n.text === 'string' && !profileTextProblem(n.text))
}

const unavailable = 'Couldn’t open your notes. Check that the local Xerxes app is up to date, then refresh.'
const invalid = 'Unrecognized personal memory response. Update the local runtime and refresh.'
const failure: Record<string, string> = {
  stale: 'Your profile changed. Refresh and review the changes before saving.',
  duplicate: 'A matching note is already saved in that scope.',
  conflict: 'A saved note conflicts with this change. Review the existing note before replacing it.',
  invalid: 'Check the note text, scope and category, then try again.',
  limit: 'Personal memory reached its safety limit of 10,000 notes or 12 MB. Forget unused notes or import fewer.',
  busy: 'Wait for the current turn to finish, then try again.',
}

// Check the live binding both before dispatch (a stale event must never send a draft)
// and after resolution, independently of React render timing. Do not retain profile data.
export function createProfileClient(current: () => Snapshot, call: (method: string, params: Record<string, unknown>) => Promise<unknown>) {
  async function request(snap: Snapshot, method: string, params: Record<string, unknown> = {}) {
    const check = () => {
      if (!profileSettingsMode(snap) || profileKey(snap) !== profileKey(current())) throw new Error(unavailable)
    }
    check()
    let result: unknown
    const binding = profileAvailable(snap) ? { session_key: snap.sessionKey, session_id: snap.currentId } : { global: true }
    try { result = await call(method, { ...binding, ...params }) }
    catch { throw new Error(unavailable) }
    check()
    if (!isPlainObject(result) || result.ok !== true) {
      const code = isPlainObject(result) && typeof result.code === 'string' ? result.code : ''
      throw new Error(Object.hasOwn(failure, code) ? failure[code] : unavailable)
    }
    return result
  }
  return {
    async superagentMemory(snap: Snapshot, params: Record<string, unknown>) {
      const { entries } = await request(snap, 'personalization.superagent', params)
      if (!Array.isArray(entries) || entries.length > 500) throw new Error(invalid)
      return entries.map((row: unknown) => {
        if (!isPlainObject(row) || !validId(row.key) || typeof row.text !== 'string' || !validNumber(row.updatedAt) || typeof row.kind !== 'string') throw new Error(invalid)
        if ((row.reading !== undefined && row.reading !== true) || (row.quote !== undefined && typeof row.quote !== 'string')) throw new Error(invalid)
        return { key: row.key, text: row.text, kind: row.kind, updatedAt: row.updatedAt, reading: row.reading, quote: row.quote }
      })
    },
    async getProfile(snap: Snapshot): Promise<ProfileSnapshot> {
      const { profile } = await request(snap, 'personalization.get')
      if (!validSnapshot(profile, snap)) throw new Error(invalid)
      return profile
    },
    async updateProfile(snap: Snapshot, revision: number, mutation: ProfileMutation): Promise<ProfileSnapshot> {
      const { profile } = await request(snap, 'personalization.update', { revision, mutation })
      if (!validSnapshot(profile, snap) || profile.revision < revision) throw new Error(invalid)
      return profile
    },
    async readLegacyProfile(snap: Snapshot): Promise<string> {
      if (!profileAvailable(snap)) throw new Error(unavailable)
      const { text } = await request(snap, 'personalization.legacy')
      if (typeof text !== 'string' || text.length > 32768) throw new Error(invalid)
      return text
    },
    async scanProfileSources(snap: Snapshot): Promise<LocalProfilePreview[]> {
      const { sources } = await request(snap, 'personalization.scan')
      if (!Array.isArray(sources) || sources.length !== LOCAL_PROFILE_SOURCES.length || !sources.every(validSource)) throw new Error(invalid)
      return sources
    },
  }
}

export const { getProfile, updateProfile, scanProfileSources, readLegacyProfile, superagentMemory } = createProfileClient(() => store.getSnapshot(), (method, params) => window.xerxes.call(method, params))
