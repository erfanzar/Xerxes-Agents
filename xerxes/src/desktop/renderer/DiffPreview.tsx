// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useMemo, type ReactElement } from 'react'
import { parseUnifiedDiff } from '../../ui/lib/gitDiff.js'
import { DiffLines } from './DiffLines.js'

export function DiffPreview({ diff, label }: { diff: string; label: string }): ReactElement {
  const parsed = useMemo(() => parseUnifiedDiff(diff), [diff])
  if (!diff.trim()) return <p>No changes in this preview.</p>
  return <>
    <pre className="change-review__source unified-diff" tabIndex={0} aria-label={label}>
      <DiffLines lines={parsed.lines} />
    </pre>
    {parsed.truncated && <p>Diff preview truncated.</p>}
  </>
}
