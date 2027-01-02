// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement } from 'react'

import { plural } from '../../client/format.js'
import type { WorkspaceDiffState } from '../../client/hubStore.js'
import type { WorkspaceDiffLine } from '../../client/hubTypes.js'
import { ErrorBanner, Sheet } from './Sheet.js'

interface FileGroup { readonly path: string; readonly additions: number; readonly deletions: number; readonly lines: readonly WorkspaceDiffLine[] }

function groupDiffFiles(lines: readonly WorkspaceDiffLine[]): readonly FileGroup[] {
  const groups: { path: string; additions: number; deletions: number; lines: WorkspaceDiffLine[] }[] = []
  let cur: (typeof groups)[number] | undefined
  for (const line of lines) {
    if (line.kind === 'file') {
      groups.push(cur = { path: line.text.replace(/^diff --git a\/.+? b\//, '').replace(/^\+\+\+ b\//, '').trim() || line.text, additions: 0, deletions: 0, lines: [] })
      continue
    }
    if (!cur) groups.push(cur = { path: 'Changes', additions: 0, deletions: 0, lines: [] })
    if (line.kind === 'add') cur.additions += 1
    else if (line.kind === 'del') cur.deletions += 1
    cur.lines.push(line)
  }
  return groups
}

export function DiffSheet({ diff, onRefresh, onClose }: { readonly diff: WorkspaceDiffState; readonly onRefresh: () => void; readonly onClose: () => void }): ReactElement {
  const loading = diff.phase === 'loading', { result } = diff
  // Nothing failed: the task simply runs in a folder that git does not track.
  const withoutGit = result?.kind === 'error' && /^not a git repository\b/i.test(result.message)
  return (
    <Sheet title="Changes" onClose={onClose} fullScreen={result?.kind === 'ok'}>
      <div className="diff-toolbar">
        {result?.kind === 'ok'
          ? <div className="diff-summary" role="status"><span>{plural(result.diff.files, 'file')}</span><span className="diff-stat-add">+{result.diff.insertions}</span><span className="diff-stat-del">-{result.diff.deletions}</span></div>
          : <span className="block-meta">Uncommitted files in this workspace</span>}
        <button type="button" className="btn btn-quiet" disabled={loading} onClick={onRefresh}>{loading ? 'Refreshing…' : 'Refresh'}</button>
      </div>
      {diff.unsupported === true ? <p className="notice">This Hub cannot read workspace diffs yet. Update the Hub to inspect file changes here.</p> : null}
      {diff.phase === 'error' ? <ErrorBanner message={`Could not load changes: ${diff.error ?? 'unknown error'}`} onRetry={onRefresh} /> : null}
      {loading && result === undefined ? <p role="status" aria-busy="true">Loading workspace changes…</p> : null}
      {withoutGit ? <div className="empty-state" role="status"><h2>No change history here</h2><p>This folder is not a git repository, so there is nothing to compare.</p></div> : null}
      {result?.kind === 'error' && !withoutGit ? <p role="alert" className="notice is-error">{result.message}</p> : null}
      {result?.kind === 'clean' ? <div className="empty-state"><h2>No changes</h2><p>Everything in this workspace is committed.</p></div> : null}
      {result?.kind === 'ok' ? (
        <div className="diff-files">
          {result.diff.truncated ? <p className="hint">This diff is large, so only the start is shown.</p> : null}
          {groupDiffFiles(result.diff.lines).map((file, i) => (
            <details key={`${file.path}:${i}`} className="diff-file" open={i === 0}>
              <summary className="diff-file-head">
                <span className="diff-file-path">{file.path}</span>
                <span className="diff-stats">{file.additions > 0 ? <span className="diff-stat-add">+{file.additions}</span> : null}{file.deletions > 0 ? <span className="diff-stat-del">-{file.deletions}</span> : null}</span>
              </summary>
              <pre className="diff-code">{file.lines.map((line, j) => <span key={j} className={`diff-line diff-line-${line.kind}`}>{line.text}</span>)}</pre>
            </details>
          ))}
          {result.diff.untracked.length > 0 ? (
            <details className="diff-file">
              <summary className="diff-file-head"><span className="diff-file-path">New files, not in git yet</span><span className="diff-stats"><span className="diff-stat-add">{result.diff.untracked.length}</span></span></summary>
              <ul className="diff-untracked">{result.diff.untracked.map(p => <li key={p}>{p}</li>)}</ul>
            </details>
          ) : null}
        </div>
      ) : null}
    </Sheet>
  )
}
