// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { realpath, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { runGit } from '../core/git.js'

/** What a builder can be shown of a change that no longer fits. */
export const EARLIER_PATCH = 100_000

/** One part per file of a --no-renames diff. A quoted name stays undefined, and nothing is assumed about it. */
export function patchFiles(diff: string): { readonly path?: string; readonly text: string }[] {
  return diff.split(/^(?=diff --git )/m).filter(text => text.startsWith('diff --git ')).map(text => {
    const header = text.slice('diff --git '.length, text.indexOf('\n'))
    // Both names are the same, so each takes half, and spaces inside them do not matter.
    return header.startsWith('a/') ? { path: header.slice(2, Math.floor(header.length / 2)), text } : { text }
  })
}

async function applies(cwd: string, patch: string): Promise<boolean> {
  const file = join(await realpath(tmpdir()), `xerxes-darius-${crypto.randomUUID()}.patch`)
  try {
    await Bun.write(file, patch, { mode: 0o600 })
    return (await runGit(['apply', '--whitespace=nowarn', file], { cwd, allowNonZero: true, timeoutMs: 60_000 })).exitCode === 0
  } finally { await rm(file, { force: true }) }
}

/**
 * Bring a change over to newer files. What still fits is applied file by file. The rest
 * comes back as text for the builder. Files the build may no longer touch are left out.
 */
export async function carryPatch(cwd: string, diff: string, withheld: (path: string) => boolean, signal?: AbortSignal): Promise<{ readonly complete: boolean; readonly leftover: string }> {
  const files = patchFiles(diff), kept = files.filter(file => file.path === undefined || !withheld(file.path))
  const known = kept.every(file => file.path !== undefined)
  if (!kept.length) return { complete: false, leftover: '' }
  if (known && await applies(cwd, kept.map(file => file.text).join(''))) return { complete: kept.length === files.length, leftover: '' }
  const rest: typeof kept = []
  for (const file of kept) {
    signal?.throwIfAborted()
    if (file.path === undefined || !await applies(cwd, file.text)) rest.push(file)
  }
  let leftover = ''
  const unseen: string[] = []
  for (const file of rest) {
    if (leftover.length + file.text.length <= EARLIER_PATCH - 2000) leftover += file.text
    else unseen.push(file.path ?? file.text.slice(0, 200).split('\n', 1)[0]!)
  }
  return { complete: false, leftover: unseen.length ? `${leftover}\nToo long to show here, also changed: ${unseen.join(', ')}`.slice(0, EARLIER_PATCH) : leftover }
}

const DEPENDENCIES = 'node_modules'
const zero = (text: string) => text.split('\0').filter(Boolean)

/**
 * The owner's own files in this copy. Git's index only knows the committed ones. A rule the
 * build adds to .gitignore must never turn an uncommitted file of theirs into a leftover.
 */
async function ownerFiles(cwd: string, tree: string, paths: readonly string[] = []): Promise<string[]> {
  return zero((await runGit(['--literal-pathspecs', 'ls-tree', '-r', '--name-only', '-z', tree, '--', ...paths], { cwd, timeoutMs: 30_000 })).stdout)
}

/**
 * Remove files the build made that Git ignores. They would never be part of the patch, so a
 * check that needs one would pass here and fail in the owner's project. `tree` is what the copy started from.
 */
export async function removeIgnoredFiles(cwd: string, tree: string, installed: readonly string[] = []): Promise<string[]> {
  const ignored = async (...args: string[]) => zero((await runGit(['--literal-pathspecs', 'ls-files', '--others', '--ignored', '--exclude-standard', '-z', ...args], { cwd, timeoutMs: 30_000 })).stdout)
  const found = (await ignored('--directory')).map(path => path.replace(/\/$/, ''))
  if (!found.length) return []
  const kept = new Set([...installed, ...await ownerFiles(cwd, tree)])
  const holds = new Set([...kept].flatMap(path => path.split('/').map((_part, i, parts) => parts.slice(0, i + 1).join('/'))))
  const removed: string[] = []
  for (const path of found) {
    // Look inside a folder that also holds something to keep.
    for (const target of holds.has(path) && !kept.has(path) ? await ignored('--', path) : [path]) {
      const parts = target.split('/')
      // Cargo writes its lockfile again wherever it is missing, so the owner's project gets one too.
      if (kept.has(target) || parts.includes(DEPENDENCIES) || parts.at(-1) === 'Cargo.lock') continue
      await rm(join(cwd, target), { recursive: true, force: true })
      if (parts.at(-1) !== '.DS_Store') removed.push(target)
    }
  }
  return removed
}

/** Which of these paths Git ignores, leaving out the owner's own files. */
export async function ignoredTargets(cwd: string, paths: readonly string[], tree = 'HEAD'): Promise<string[]> {
  if (!paths.length) return []
  const { exitCode, stdout } = await runGit(['-c', 'core.quotePath=false', 'check-ignore', '--', ...paths], { cwd, allowNonZero: true, timeoutMs: 10_000 })
  if (exitCode !== 0) return []
  const ignored = stdout.split('\n').filter(Boolean), own = new Set(await ownerFiles(cwd, tree, ignored))
  return ignored.filter(path => !own.has(path))
}
