// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { ReactElement } from 'react'
import { parseUnifiedDiff } from '../../ui/lib/gitDiff.js'

export function DiffPreview({ diff, label }: { diff: string; label: string }): ReactElement {
  if (!diff.trim()) return <p>No changes in this preview.</p>
  const parsed = parseUnifiedDiff(diff)
  return <>
    <pre className="change-review__source unified-diff" tabIndex={0} aria-label={label}>
      {parsed.lines.map((l, i) => <span className={`studio-diff-${l.kind}`} key={i}><span className="diff-gutter" aria-hidden="true">{l.oldLine ?? ''}</span><span className="diff-gutter" aria-hidden="true">{l.newLine ?? ''}</span><span className="diff-code">{l.text}</span></span>)}
    </pre>
    {parsed.truncated && <p>Diff preview truncated.</p>}
  </>
}
