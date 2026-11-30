// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement } from 'react'

import { plural } from '../../client/format.js'
import type { WorkspaceDiffState } from '../../client/hubStore.js'
import type { WorkspaceDiffLine } from '../../client/hubTypes.js'
import { Sheet } from './Sheet.js'

interface FileGroup {
  readonly path: string
  readonly additions: number
  readonly deletions: number
  readonly lines: readonly WorkspaceDiffLine[]
}

function groupDiffFiles(lines: readonly WorkspaceDiffLine[]): readonly FileGroup[] {
  const groups: FileGroup[] = []
  let current: { path: string; additions: number; deletions: number; lines: WorkspaceDiffLine[] } | undefined
  const pushCurrent = (): void => {
    if (current) groups.push(current)
  }
  for (const line of lines) {
    if (line.kind === 'file') {
      pushCurrent()
      const clean = line.text.replace(/^diff --git a\/.+? b\//, '').replace(/^\+\+\+ b\//, '').trim() || line.text
      current = { path: clean, additions: 0, deletions: 0, lines: [] }
      continue
    }
    if (!current) {
      current = { path: 'Changes', additions: 0, deletions: 0, lines: [] }
    }
    if (line.kind === 'add') current.additions += 1
    else if (line.kind === 'del') current.deletions += 1
    current.lines.push(line)
  }
  pushCurrent()
  return groups
}

export function DiffSheet({
  diff,
  onRefresh,
  onClose,
}: {
  readonly diff: WorkspaceDiffState
  readonly onRefresh: () => void
  readonly onClose: () => void
}): ReactElement {
  const loading = diff.phase === 'loading'
  const result = diff.result

  return (
    <Sheet title="Changes" onClose={onClose} fullScreen>
      <div className="diff-toolbar">
        {result?.kind === 'ok' ? (
          <div className="diff-summary" role="status">
            <span>{plural(result.diff.files, 'file')}</span>
            <span className="diff-stat-add">+{result.diff.insertions}</span>
            <span className="diff-stat-del">-{result.diff.deletions}</span>
          </div>
        ) : (
          <span className="block-meta">Workspace git diff</span>
        )}
        <button type="button" className="btn btn-quiet" disabled={loading} onClick={onRefresh}>
          {loading ? 'Refreshing…' : 'Refresh'}
        </button>
      </div>

      {diff.unsupported === true ? (
        <p className="notice">This Hub cannot read workspace diffs yet. Update the Hub to inspect file changes here.</p>
      ) : null}

      {diff.phase === 'error' ? (
        <div role="alert" className="notice is-error">
          <p>Could not load changes: {diff.error ?? 'unknown error'}</p>
          <button type="button" className="btn" onClick={onRefresh}>Try again</button>
        </div>
      ) : null}

      {loading && result === undefined ? (
        <p role="status" aria-busy="true">Loading workspace changes…</p>
      ) : null}

      {result?.kind === 'error' ? (
        <p role="alert" className="notice is-error">{result.message}</p>
      ) : null}

      {result?.kind === 'clean' ? (
        <div className="empty-state">
          <h2>Working tree is clean</h2>
          <p className="empty">No uncommitted or untracked changes in this workspace.</p>
        </div>
      ) : null}

      {result?.kind === 'ok' ? (
        <div className="diff-files">
          {result.diff.truncated ? (
            <p className="notice">Showing the start of a large diff to keep it fast on mobile.</p>
          ) : null}
          {groupDiffFiles(result.diff.lines).map((file, index) => (
            <details key={`${file.path}:${index}`} className="diff-file" open={index < 6}>
              <summary className="diff-file-head">
                <span className="diff-file-path">{file.path}</span>
                <span className="diff-stats">
                  {file.additions > 0 ? <span className="diff-stat-add">+{file.additions}</span> : null}
                  {file.deletions > 0 ? <span className="diff-stat-del">-{file.deletions}</span> : null}
                </span>
              </summary>
              <pre className="diff-code">
                {file.lines.map((line, lineIndex) => (
                  <span key={lineIndex} className={`diff-line diff-line-${line.kind}`}>
                    {line.text}
                  </span>
                ))}
              </pre>
            </details>
          ))}
          {result.diff.untracked.length > 0 ? (
            <details className="diff-file" open>
              <summary className="diff-file-head">
                <span className="diff-file-path">Untracked files</span>
                <span className="diff-stats">
                  <span className="diff-stat-add">{result.diff.untracked.length}</span>
                </span>
              </summary>
              <ul className="diff-untracked">
                {result.diff.untracked.map(path => <li key={path}>{path}</li>)}
              </ul>
            </details>
          ) : null}
        </div>
      ) : null}
    </Sheet>
  )
}
