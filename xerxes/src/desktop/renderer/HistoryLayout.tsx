// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement, ReactNode } from 'react'
import { T3Icon, type T3IconName } from './T3Icons.js'
import { WorkspaceGlyph, WorkspaceHeading } from './WorkspaceLibrary.js'

const KIND_ICONS: Readonly<Record<string, T3IconName>> = { agent: 'bot', terminal: 'terminal', monitor: 'monitor', delivery: 'inbox', schedule: 'alarmClock' }

export function HistoryHeading({ title, description, close, refresh, busy }: { title: string; description: string; close(): void; refresh?(): void; busy: boolean }): ReactElement {
  const label = title === 'Deliveries' ? 'Refresh deliveries' : 'Refresh runs'
  return (
    <WorkspaceHeading title={title} description={description}>
      {refresh && <button type="button" className="workspace-refresh" disabled={busy} onClick={refresh} aria-label={label} title={label}><T3Icon name="refresh" /></button>}
      <button type="button" className="btn" onClick={close}><T3Icon name="arrowLeft" />Back to schedules</button>
    </WorkspaceHeading>
  )
}

export function HistoryRow({ kind, title, status, meta, unread, children }: { kind: string; title: string; status: string; meta: ReactNode; unread?: boolean; children: ReactNode }): ReactElement {
  return (
    <div className="history-row">
      <WorkspaceGlyph icon={KIND_ICONS[kind] ?? 'activity'} />
      <div className="history-row__body">
        <div className="history-row__title">{title}{unread && <span>Unread</span>}</div>
        <div className="history-row__meta"><span data-state={status}>{status || 'Status unavailable'}</span>{meta}</div>
      </div>
      {children}
    </div>
  )
}
