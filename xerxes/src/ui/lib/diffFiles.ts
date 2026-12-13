// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { DiffLine } from './gitDiff.js'

export interface DiffFileEntry { deletions: number; insertions: number; line: number; name: string }

const fileName = (text: string): string =>
  /^diff --git a\/(.+?) b\/(.+)$/.exec(text)?.[2]?.trim()
  ?? /^(?:\+\+\+|---)\s+[ab]\/(.+)$/.exec(text)?.[1]?.trim()
  ?? text.replace(/^diff --git\s+/, '').trim()

export function indexDiffFiles(lines: readonly DiffLine[]): DiffFileEntry[] {
  const files: DiffFileEntry[] = []
  lines.forEach((line, index) => {
    const cur = files.at(-1)
    if (line.kind === 'file') {
      const name = fileName(line.text)
      if (!cur || cur.name !== name) files.push({ deletions: 0, insertions: 0, line: index, name })
    } else if (cur) {
      if (line.kind === 'add') cur.insertions++
      else if (line.kind === 'del') cur.deletions++
    }
  })
  return files
}

export function fileAtRow(files: readonly DiffFileEntry[], row: number): number {
  let found = 0
  for (let i = 0; i < files.length; i++) {
    if (files[i]!.line < 0) continue
    if (files[i]!.line <= row) found = i
    else break
  }
  return found
}

export function fileIndexFollowingRow(files: readonly DiffFileEntry[], row: number, current: number): number {
  const next = fileAtRow(files, row)
  return next === current ? current : next
}
