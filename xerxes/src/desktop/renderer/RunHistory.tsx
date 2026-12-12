// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { HistoryHeading, HistoryRow } from './HistoryLayout.js'
import { WorkspaceMessage } from './WorkspaceLibrary.js'
import type { ReactElement } from 'react'
import { text, type RpcRecord } from './desktopRpc.js'

export interface RunHistoryPage {
  job: RpcRecord
  runs: RpcRecord[]
  hasMore: boolean
}

function startedAt(value: unknown): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 'Start time unavailable'
  return new Date(value).toLocaleString()
}

/** Run summaries stay readable; full output is fetched only for the selected result. */
export function RunHistory({ page, result, busy, onClose, onCollapse, onMore, onInspect }: {
  page: RunHistoryPage
  result: RpcRecord | null
  busy: boolean
  onClose(): void
  onCollapse(): void
  onMore(): void
  onInspect(run: RpcRecord): void
}): ReactElement {
  return <section className="run-history" aria-label="Scheduled run history">
    <HistoryHeading title="Run history" description={text(page.job.prompt) || 'Results from this schedule.'}
      close={onClose} busy={busy} />
    {!page.runs.length && <WorkspaceMessage icon="alarmClock" title="This schedule has not run yet.">
      Results appear here after the first run. You can also run it from Schedules.
    </WorkspaceMessage>}
    {page.runs.map(run => <div className="run-history__entry" key={text(run.id)}>
      <HistoryRow kind="schedule" title={startedAt(run.startedAt)} status={text(run.state)}
        meta={text(run.error) && <span className="studio-error">{text(run.error)}</span>}>
        <button type="button" className="btn" disabled={busy} aria-expanded={result?.id === run.id}
          onClick={() => result?.id === run.id ? onCollapse() : onInspect(run)}>
          {result?.id === run.id ? 'Hide result' : 'View result'}
        </button>
      </HistoryRow>
      {result && result.id === run.id && <div className="run-history__result" aria-label="Run result">
        {typeof result.exitCode === 'number' && <p>Exit {result.exitCode}</p>}
        {text(result.error) && result.error !== run.error && <p className="studio-error" role="alert">{text(result.error)}</p>}
        {text(result.output) ? <pre className="studio-source run-history__output" tabIndex={0} role="region" aria-label="Run output">{text(result.output)}</pre> : <p>No output recorded.</p>}
        {result.outputTruncated === true && <p className="studio-muted">Only the retained output is shown; earlier output was truncated.</p>}
        <button type="button" className="btn" disabled={busy} onClick={() => onInspect(run)}>Refresh result</button>
      </div>}
    </div>)}
    {page.hasMore && <button type="button" className="btn" disabled={busy} onClick={onMore}>Load earlier runs</button>}
  </section>
}
