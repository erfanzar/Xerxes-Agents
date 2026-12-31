// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

const PART_SIZE = 48_000
const MAX_PARTS = 44 // Even half-full parts cover the worktree's 1 MiB output limit.
const FILE_START = '\ndiff --git '

/** Exact consecutive slices of the worktree's --no-renames --binary diff, not standalone patches. */
export function factoryReviewParts(diff: string): string[] {
  if (!diff.trim()) throw new Error('Empty patch. Make a change before requesting review.')
  // Only LF starts a Git record. Hunk content has a prefix, and can itself contain CR or Unicode line separators.
  if (diff.includes('\0') || /(?:^|\n)(?:GIT binary patch|Binary files [^\n]+ differ)(?:\r?\n|$)/.test(diff)) {
    throw new Error('Remove binary changes and request a text-only review.')
  }
  const mode = /(?:^|\n)(?:(?:new file|deleted file|old|new) mode |index [0-9a-f]+\.\.[0-9a-f]+ )(120000|160000)(?:\r?\n|$)/.exec(diff)?.[1]
  if (mode === '120000') throw new Error('Remove symlink changes and review regular files only.')
  if (mode === '160000' || /(?:^|\n)Submodule /.test(diff)) throw new Error('Review submodule changes separately.')
  // The worktree decoder replaces malformed UTF-8. A literal replacement character is indistinguishable here.
  if (diff.includes('\ufffd') || !diff.isWellFormed()) throw new Error('Check the patch for invalid UTF-8 or replacement characters.')

  const parts: string[] = []
  let start = 0
  while (diff.length - start > PART_SIZE) {
    if (parts.length >= MAX_PARTS - 1) throw new Error('Too many review parts. Split the changes into smaller patches.')
    // Reserve room for a useful final part. Search only this window, even for one enormous line.
    const limit = Math.min(PART_SIZE, diff.length - start - PART_SIZE / 4)
    const window = diff.slice(start, start + limit + FILE_START.length - 1)
    let cut = window.lastIndexOf(FILE_START) + 1
    if (cut < PART_SIZE / 2) cut = window.lastIndexOf('\n', limit - 1) + 1
    if (cut < PART_SIZE / 2) {
      cut = limit
      const last = window.charCodeAt(cut - 1)
      if (last >= 0xd800 && last <= 0xdbff) cut--
    }
    parts.push(diff.slice(start, start + cut))
    start += cut
  }
  parts.push(diff.slice(start))
  return parts
}
