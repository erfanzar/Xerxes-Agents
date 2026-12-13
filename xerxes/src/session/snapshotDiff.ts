// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { SnapshotManager, SnapshotRecord } from './snapshots.js'

export interface SnapshotDiff {
  readonly added: number
  readonly diffText: string
  readonly fileCount: number
  readonly removed: number
  readonly snapshot: SnapshotRecord
}

export async function diffAgainstSnapshot(manager: SnapshotManager, ref: string): Promise<SnapshotDiff> {
  const snapshot = manager.get(ref)
  if (!snapshot) throw new Error(`snapshot not found: ${ref}`)
  const diffText = await manager.diff(ref)
  return { snapshot, diffText, ...summarizeDiff(diffText) }
}

export function summarizeDiff(diffText: string): Omit<SnapshotDiff, 'diffText' | 'snapshot'> {
  let fileCount = 0, added = 0, removed = 0
  for (const line of diffText.split(/\r?\n/)) {
    if (line.startsWith('diff --git ')) fileCount += 1
    else if (line.startsWith('+') && !line.startsWith('+++')) added += 1
    else if (line.startsWith('-') && !line.startsWith('---')) removed += 1
  }
  return { fileCount, added, removed }
}
