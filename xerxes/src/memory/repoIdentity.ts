// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { realpath } from 'node:fs/promises'
import { isAbsolute } from 'node:path'
import { isMissing } from './shared.js'

const MAX_CACHE_ENTRIES = 512

/** Strip credentials, protocol, and port to derive a canonical remote identity. */
export function normalizeRepoRemote(remote: string): string | undefined {
  const text = remote.trim().replace(/\/+$/u, '')
  if (!text || text.startsWith('.') || isAbsolute(text)) return undefined
  let host: string, path: string
  if (/^[a-z][a-z\d+.-]*:\/\//iu.test(text)) {
    try { const u = new URL(text); if (!u.hostname) return undefined; host = u.hostname.toLowerCase(); path = u.pathname } catch { return undefined }
  } else {
    const m = /^(?:[^/@]+@)?(\[[^\]]+\]|[^/:]+)(?::\d+)?:([\s\S]+)$/u.exec(text)
    if (!m) return undefined
    host = m[1]!.toLowerCase(); path = m[2]!
  }
  path = path.replace(/^\/+|\/+$/gu, '').replace(/\.git$/u, '')
  return host && path ? `${host}/${path}` : undefined
}

/** Bounded, non-interactive git invocation. Missing git returns undefined. */
export async function lessonGit(root: string, args: readonly string[]): Promise<{ code: number; text: string } | undefined> {
  let proc: Bun.Subprocess<'ignore', 'pipe', 'pipe'>
  try {
    proc = Bun.spawn(['git', '-C', root, ...args], {
      stdin: 'ignore', stdout: 'pipe', stderr: 'pipe',
      env: { ...Bun.env, GIT_TERMINAL_PROMPT: '0', GIT_OPTIONAL_LOCKS: '0' },
    })
  } catch (error) { if (isMissing(error)) return undefined; throw error }
  let timer: ReturnType<typeof setTimeout> | undefined
  const timeout = new Promise<undefined>(resolve => {
    timer = setTimeout(() => { proc.kill('SIGKILL'); resolve(undefined) }, 5_000)
    timer.unref?.()
  })
  try {
    return await Promise.race([
      Promise.all([proc.exited, new Response(proc.stdout).text(), new Response(proc.stderr).text()]).then(([code, text]) => ({ code, text: text.trim() })),
      timeout,
    ])
  } finally { clearTimeout(timer) }
}

interface CacheEntry { pending: Promise<string | undefined>; retryAt: number }

/** Cache repository identity by canonical git root with 60s retry backoff on undefined. */
export function createRepoIdentityResolver(options: { readonly now?: () => number } = {}): (workspace: string) => Promise<string | undefined> {
  const now = options.now ?? Date.now
  const roots = new Map<string, CacheEntry>(), workspaces = new Map<string, CacheEntry>()
  const cached = (map: Map<string, CacheEntry>, key: string, load: () => Promise<string | undefined>): Promise<string | undefined> => {
    const existing = map.get(key)
    if (existing && existing.retryAt > now()) return existing.pending
    const entry: CacheEntry = { pending: Promise.resolve(undefined), retryAt: Infinity }
    entry.pending = load().then(res => { entry.retryAt = res === undefined ? now() + 60_000 : Infinity; return res }, err => { map.delete(key); throw err })
    map.delete(key); map.set(key, entry)
    if (map.size > MAX_CACHE_ENTRIES) { const oldest = map.keys().next(); if (!oldest.done) map.delete(oldest.value) }
    return entry.pending
  }
  return async workspace => {
    const canonical = await realpath(workspace)
    return cached(workspaces, canonical, async () => {
      const root = await lessonGitRoot(canonical)
      return root === undefined ? undefined : cached(roots, root, () => identityForRoot(root))
    })
  }
}

export async function lessonGitRoot(workspace: string): Promise<string | undefined> {
  const found = await lessonGit(await realpath(workspace), ['rev-parse', '--show-toplevel'])
  return found?.code === 0 && isAbsolute(found.text) ? realpath(found.text) : undefined
}

async function identityForRoot(root: string): Promise<string | undefined> {
  const remote = await lessonGit(root, ['config', '--get', 'remote.origin.url'])
  if (!remote || (remote.code !== 0 && remote.code !== 1)) return undefined
  let norm = remote.code === 0 ? normalizeRepoRemote(remote.text) : undefined
  if (remote.code === 0 && !norm && /^(?:[a-z][a-z\d+.-]*:\/\/|[^/]+:)/iu.test(remote.text) && !remote.text.startsWith('file://')) return undefined
  if (!norm) {
    const commits = await lessonGit(root, ['rev-list', '--max-parents=0', 'HEAD'])
    const first = commits?.code === 0 ? commits.text.split(/\s+/u).filter(s => /^[0-9a-f]{40,64}$/u.test(s)).sort()[0] : undefined
    if (!first) return undefined
    norm = `root:${first}`
  }
  return `git:${createHash('sha256').update(norm).digest('hex').slice(0, 32)}`
}
