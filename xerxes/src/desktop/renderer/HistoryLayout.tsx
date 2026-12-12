// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactNode } from 'react'
import { T3Icon, type T3IconName } from './T3Icons.js'
import { WorkspaceGlyph, WorkspaceHeading } from './WorkspaceLibrary.js'

export function HistoryHeading({ title, description, close, refresh, busy }: {
  title: string; description: string; close(): void; refresh?(): void; busy: boolean
}) {
  const label = title === 'Deliveries' ? 'Refresh deliveries' : 'Refresh runs'
  return <WorkspaceHeading title={title} description={description}>
    {refresh && <button type="button" className="workspace-refresh" disabled={busy}
      onClick={refresh} aria-label={label} title={label}><T3Icon name="refresh" /></button>}
    <button type="button" className="btn" onClick={close}><T3Icon name="arrowLeft" />Back to schedules</button>
  </WorkspaceHeading>
}

function kindIcon(kind: string): T3IconName {
  switch (kind) {
    case 'agent': return 'bot'
    case 'terminal': return 'terminal'
    case 'monitor': return 'monitor'
    case 'delivery': return 'inbox'
    case 'schedule': return 'alarmClock'
    default: return 'activity'
  }
}

export function HistoryRow({ kind, title, status, meta, unread, children }: {
  kind: string; title: string; status: string; meta: ReactNode; unread?: boolean; children: ReactNode
}) {
  return <div className="history-row">
    <WorkspaceGlyph icon={kindIcon(kind)} />
    <div className="history-row__body">
      <div className="history-row__title">{title}{unread && <span>Unread</span>}</div>
      <div className="history-row__meta">
        <span data-state={status}>{status || 'Status unavailable'}</span>
        {meta}
      </div>
    </div>
    {children}
  </div>
}
