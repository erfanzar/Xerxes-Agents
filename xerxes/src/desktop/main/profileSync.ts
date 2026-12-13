// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { statSync, watch } from 'node:fs'
import { stat } from 'node:fs/promises'
import { dirname } from 'node:path'

import { errorMessage, isRecord } from '../../core/parse.js'
import { readCached } from './jsonStore.js'

export type ProfileImportCall = (method: string, params: Record<string, unknown>) => Promise<Record<string, unknown>>
export interface ProfileCopyResult { readonly imported: readonly string[]; readonly selected?: string; readonly error?: string }

async function readProfilesDoc(profilesFile: string): Promise<Record<string, unknown> | undefined> {
  const res = await readCached<unknown>(profilesFile, raw => JSON.parse(raw), 'profiles-doc')
  if (res.ok) return isRecord(res.value) ? res.value : undefined
  if (res.missing) return undefined
  throw res.error ?? new Error('Could not read profiles file')
}

export async function localKeyedProfiles(profilesFile: string): Promise<Record<string, unknown>[]> {
  const doc = await readProfilesDoc(profilesFile)
  if (!doc || !isRecord(doc.profiles)) return []
  return Object.entries(doc.profiles).flatMap(([name, value]) => {
    if (!isRecord(value) || typeof value.api_key !== 'string' || !value.api_key.trim()) return []
    return [{
      name, provider: value.provider, base_url: value.base_url, api_key: value.api_key, model: value.model,
      ...(typeof value.responses_api === 'boolean' ? { responses_api: value.responses_api } : {}),
      ...(value.sampling && typeof value.sampling === 'object' ? { sampling: value.sampling } : {}),
    }]
  })
}

export async function localActiveProfile(profilesFile: string): Promise<string | undefined> {
  const doc = await readProfilesDoc(profilesFile)
  return typeof doc?.active === 'string' && doc.active.trim() ? doc.active.trim() : undefined
}

export async function copyProfilesToRemote(call: ProfileImportCall, profilesFile: string): Promise<ProfileCopyResult> {
  try {
    const profiles = await localKeyedProfiles(profilesFile)
    if (!profiles.length) return { imported: [] }
    const active = await localActiveProfile(profilesFile)
    const result = await call('provider.import', { profiles, ...(active ? { active } : {}) })
    if (result.ok !== true) return { imported: [], error: typeof result.error === 'string' ? result.error : 'The host runtime refused the profiles.' }
    return {
      imported: Array.isArray(result.imported) ? result.imported.filter((n): n is string => typeof n === 'string') : [],
      ...(typeof result.selected === 'string' ? { selected: result.selected } : {}),
    }
  } catch (error) {
    return { imported: [], error: errorMessage(error) }
  }
}

const statStamp = (s: { dev: bigint; ino: bigint; size: bigint; mtimeNs: bigint; ctimeNs: bigint } | undefined): string | undefined =>
  s ? `${s.dev}:${s.ino}:${s.size}:${s.mtimeNs}:${s.ctimeNs}` : undefined

/** Watch the profiles directory and invoke `changed` when the target file's stat stamp changes. */
export function watchProfiles(profilesFile: string, changed: () => void, debounceMs = 500): () => void {
  let previous: string | undefined, timer: ReturnType<typeof setTimeout> | undefined, watcher: ReturnType<typeof watch> | undefined, disposed = false
  try {
    previous = statStamp(statSync(profilesFile, { bigint: true, throwIfNoEntry: false }))
    watcher = watch(dirname(profilesFile), () => {
      clearTimeout(timer)
      timer = setTimeout(() => {
        void stat(profilesFile, { bigint: true }).then(statStamp, err => {
          const code = (err as NodeJS.ErrnoException | undefined)?.code
          if (code === 'ENOENT' || code === 'ENOTDIR') return undefined
          console.warn(`Cannot inspect ${profilesFile} for profile changes: ${errorMessage(err)}`)
          return previous
        }).then(current => {
          if (disposed || current === previous) return
          previous = current
          changed()
        })
      }, debounceMs)
      timer.unref?.()
    })
    watcher.on('error', err => console.warn(`Stopped watching ${profilesFile}: ${errorMessage(err)}`))
  } catch (err) {
    console.warn(`Cannot watch ${profilesFile}; profiles reach the host on each connect and task open: ${errorMessage(err)}`)
  }
  return () => { disposed = true; clearTimeout(timer); watcher?.close() }
}
