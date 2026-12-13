// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { createHash } from 'node:crypto'
import { mkdirSync, readdirSync, readFileSync, statSync, unlinkSync, utimesSync, writeFileSync } from 'node:fs'
import { readdir, stat, unlink, utimes } from 'node:fs/promises'
import { homedir } from 'node:os'
import { join } from 'node:path'

const HASH_LENGTHS = [8, 16, 32, 64] as const
const HASH_RE = /^[0-9a-f]{8,64}$/
const TOKEN_HASH_RE = /#([0-9a-f]{8,64})\s*\]\]\s*$/
const MAX_FILES = 512
const MAX_TOTAL_BYTES = 32 * 1024 * 1024
const READ_CACHE_MAX = 64

interface CachedPaste { mtimeMs: number; ctimeMs: number; size: number; text: string }
const readCache = new Map<string, CachedPaste>()
const knownDirs = new Set<string>()
let asyncPrunePending = false

const pasteDirectory = (env: NodeJS.ProcessEnv = process.env) =>
  join((env.XERXES_HOME ?? '').trim() || join(homedir(), '.xerxes'), 'pastes')
const snippetPath = (hash: string, env: NodeJS.ProcessEnv = process.env) => join(pasteDirectory(env), `${hash}.txt`)

function cacheSet(file: string, entry: CachedPaste) {
  readCache.delete(file); readCache.set(file, entry)
  if (readCache.size > READ_CACHE_MAX) readCache.delete(readCache.keys().next().value!)
}

async function prunePasteStoreAsync(dir: string, maxBytes = MAX_TOTAL_BYTES, maxFiles = MAX_FILES): Promise<void> {
  try {
    const names = (await readdir(dir)).filter(n => n.endsWith('.txt'))
    const stats = (await Promise.all(names.map(async n => {
      const p = join(dir, n)
      try { const s = await stat(p); return { mtime: s.mtimeMs, path: p, size: s.size } } catch { return null }
    }))).filter((x): x is { mtime: number; path: string; size: number } => x !== null).sort((a, b) => b.mtime - a.mtime)
    let total = 0
    for (const [i, f] of stats.entries()) {
      total += f.size
      if (i < maxFiles && total <= maxBytes) continue
      readCache.delete(f.path)
      await unlink(f.path).catch(() => undefined)
    }
  } catch { /* directory removed or unreadable */ }
}

function scheduleAsyncPrune(dir: string) {
  if (asyncPrunePending) return
  asyncPrunePending = true
  queueMicrotask(() => { void prunePasteStoreAsync(dir).finally(() => { asyncPrunePending = false }) })
}

export function storePasteSnippet(text: string, env: NodeJS.ProcessEnv = process.env): null | string {
  if (!text) return null
  try {
    const dir = pasteDirectory(env)
    if (!knownDirs.has(dir)) {
      mkdirSync(dir, { mode: 0o700, recursive: true })
      if (knownDirs.size >= 32) knownDirs.clear()
      knownDirs.add(dir)
    }
    const digest = createHash('sha256').update(text).digest('hex')
    for (const length of HASH_LENGTHS) {
      const hash = digest.slice(0, length), file = join(dir, `${hash}.txt`)
      let st
      try { st = statSync(file) } catch { st = null }
      if (!st) {
        try { writeFileSync(file, text, { mode: 0o600 }) } catch {
          mkdirSync(dir, { mode: 0o700, recursive: true }); writeFileSync(file, text, { mode: 0o600 })
        }
        try { const ns = statSync(file); cacheSet(file, { mtimeMs: ns.mtimeMs, ctimeMs: ns.ctimeMs, size: ns.size, text }) } catch { /* ignore */ }
        scheduleAsyncPrune(dir)
        return hash
      }
      if (readFileSync(file, 'utf8') === text) {
        cacheSet(file, { mtimeMs: st.mtimeMs, ctimeMs: st.ctimeMs, size: st.size, text })
        const now = new Date()
        void utimes(file, now, now).catch(() => { try { utimesSync(file, now, now) } catch { /* ignore */ } })
        return hash
      }
    }
    return null
  } catch { return null }
}

export function readPasteSnippet(hash: string, env: NodeJS.ProcessEnv = process.env): null | string {
  if (!HASH_RE.test(hash)) return null
  const file = snippetPath(hash, env)
  try {
    const st = statSync(file), cached = readCache.get(file)
    if (cached && cached.mtimeMs === st.mtimeMs && cached.ctimeMs === st.ctimeMs && cached.size === st.size) return cached.text
    const text = readFileSync(file, 'utf8')
    cacheSet(file, { mtimeMs: st.mtimeMs, ctimeMs: st.ctimeMs, size: st.size, text })
    return text
  } catch { readCache.delete(file); return null }
}

export const tagPasteToken = (label: string, hash: string): string =>
  label.endsWith(']]') ? `${label.replace(/\s*\]\]$/, '')} #${hash} ]]` : label

export const pasteTokenHash = (token: string): null | string => TOKEN_HASH_RE.exec(token)?.[1] ?? null

export interface PasteStoreLimits { maxBytes?: number; maxFiles?: number }

export function prunePasteStore(
  env: NodeJS.ProcessEnv = process.env,
  { maxBytes = MAX_TOTAL_BYTES, maxFiles = MAX_FILES }: PasteStoreLimits = {},
): void {
  try {
    const dir = pasteDirectory(env)
    const files = readdirSync(dir)
      .filter(n => n.endsWith('.txt'))
      .flatMap(n => {
        const p = join(dir, n)
        try { const s = statSync(p); return [{ mtime: s.mtimeMs, path: p, size: s.size }] } catch { return [] }
      })
      .sort((a, b) => b.mtime - a.mtime)
    let total = 0
    for (const [i, f] of files.entries()) {
      total += f.size
      if (i < maxFiles && total <= maxBytes) continue
      readCache.delete(f.path)
      try { unlinkSync(f.path) } catch { /* ignore */ }
    }
  } catch { /* ignore */ }
}
