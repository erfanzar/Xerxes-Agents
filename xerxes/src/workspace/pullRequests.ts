// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { delimiter } from 'node:path'

import { sanitizedGitEnv } from '../core/git.js'
import { isRecord } from '../core/parse.js'
import { assertNotLocalOnly } from '../runtime/localOnly.js'
import { readBoundedStream } from './gitDiff.js'
import type { ScmRunOutput } from './gitScm.js'

export type PullRequestState = 'open' | 'draft' | 'merged' | 'closed'
export type PullRequestChecks = 'passed' | 'failed' | 'pending' | 'none'
export interface PullRequest {
  readonly number: number; readonly title: string; readonly url: string
  readonly state: PullRequestState; readonly checks: PullRequestChecks; readonly current: boolean
}
export interface PullRequestList { readonly pulls: readonly PullRequest[]; readonly has_more: boolean }
/** Runs the signed-in GitHub CLI. Null when it is not installed. */
export type GhRunner = (args: readonly string[], cwd: string) => Promise<ScmRunOutput | null>

const TIMEOUT_MS = 20_000, MAX_OUTPUT_BYTES = 2 * 1024 * 1024, CACHE_MS = 60_000, OPEN_LIMIT = 30
const FIELDS = 'number,title,state,url,isDraft,statusCheckRollup'
// A desktop-launched daemon often lacks the Homebrew directories on PATH.
const EXTRA_PATHS = process.platform === 'win32' ? [] : ['/opt/homebrew/bin', '/usr/local/bin']

export const defaultGhRunner: GhRunner = async (args, cwd) => {
  const gh = Bun.which('gh', { PATH: [process.env.PATH ?? '', ...EXTRA_PATHS].filter(Boolean).join(delimiter) })
  if (!gh) return null
  const proc = Bun.spawn([gh, ...args], {
    cwd, stdin: 'ignore', stdout: 'pipe', stderr: 'pipe',
    env: sanitizedGitEnv(process.env, { GH_PROMPT_DISABLED: '1', GH_NO_UPDATE_NOTIFIER: '1', NO_COLOR: '1' }),
  })
  let timedOut = false
  const timer = setTimeout(() => { timedOut = true; proc.kill() }, TIMEOUT_MS)
  timer.unref?.()
  try {
    const [stdout, stderr, code] = await Promise.all([readBoundedStream(proc.stdout, MAX_OUTPUT_BYTES), readBoundedStream(proc.stderr, MAX_OUTPUT_BYTES), proc.exited])
    return timedOut ? { code: 124, stdout: '', stderr: 'GitHub did not answer in time' } : { code, stdout, stderr }
  } finally { clearTimeout(timer) }
}

export function rollupChecks(raw: unknown): PullRequestChecks {
  if (!Array.isArray(raw) || !raw.length) return 'none'
  let pending = false
  for (const check of raw) {
    if (!isRecord(check)) continue
    // Check runs carry status + conclusion; commit statuses carry a single state.
    const isRun = typeof check.status === 'string', result = String((isRun ? check.conclusion : check.state) ?? '')
    if (/^(?:FAILURE|ERROR|CANCELLED|TIMED_OUT|ACTION_REQUIRED|STARTUP_FAILURE)$/.test(result)) return 'failed'
    if (isRun ? check.status !== 'COMPLETED' : /^(?:PENDING|EXPECTED)$/.test(result)) pending = true
  }
  return pending ? 'pending' : 'passed'
}

export function parsePullRequests(stdout: string, current: boolean): PullRequest[] {
  const rows: unknown = JSON.parse(stdout)
  if (!Array.isArray(rows)) throw new Error('GitHub returned an unexpected pull request list')
  return rows.flatMap((row): PullRequest[] => {
    if (!isRecord(row) || !Number.isSafeInteger(row.number) || typeof row.title !== 'string' || typeof row.url !== 'string' || !/^https:\/\//.test(row.url)) return []
    const state = row.state === 'MERGED' ? 'merged' : row.state === 'CLOSED' ? 'closed' : row.isDraft === true ? 'draft' : 'open'
    return [{ number: row.number as number, title: row.title.replace(/[\x00-\x1f\x7f]/g, ' ').slice(0, 300), url: row.url, state, checks: rollupChecks(row.statusCheckRollup), current }]
  })
}

async function readPullRequests(root: string, branch: string | null, run: GhRunner): Promise<PullRequestList | null> {
  assertNotLocalOnly('GitHub pull requests')
  const list = (extra: readonly string[]) => run(['pr', 'list', ...extra, '--json', FIELDS], root)
  const [own, open] = await Promise.all([
    branch ? list(['--head', branch, '--state', 'all', '--limit', '5']) : undefined,
    list(['--state', 'open', '--limit', String(OPEN_LIMIT)]),
  ])
  if (own === null || open === null) return null
  for (const out of [own, open]) {
    if (!out || out.code === 0) continue
    const detail = out.stderr.trim()
    if (/no git remotes found|none of the git remotes/i.test(detail)) return null
    throw new Error(detail.split('\n').slice(-3).join('\n') || 'Could not list pull requests')
  }
  const mine = own ? parsePullRequests(own.stdout, true) : [], others = parsePullRequests(open.stdout, false), seen = new Set(mine.map(p => p.number))
  return { pulls: [...mine, ...others.filter(p => !seen.has(p.number))], has_more: others.length >= OPEN_LIMIT }
}

const cache = new Map<string, { readonly at: number; readonly result: Promise<PullRequestList | null> }>()

/** The branch's own pull requests first, then the open ones. Null when `gh` or a GitHub remote is missing. */
export function listPullRequests(root: string, branch: string | null, run: GhRunner = defaultGhRunner, now = Date.now()): Promise<PullRequestList | null> {
  for (const [key, entry] of cache) if (now - entry.at >= CACHE_MS) cache.delete(key)
  const key = JSON.stringify([root, branch]), hit = cache.get(key)
  if (hit) return hit.result
  const entry = { at: now, result: readPullRequests(root, branch, run) }
  cache.set(key, entry)
  entry.result.catch(() => { if (cache.get(key) === entry) cache.delete(key) })
  return entry.result
}
