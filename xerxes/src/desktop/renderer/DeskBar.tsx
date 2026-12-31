// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement, ReactNode } from 'react'
import { ActionMenu } from './ActionMenu.js'
import type { DesktopPageName } from './DesktopPanels.js'
import { isMacPlatform } from './runModeView.js'
import { T3Icon } from './T3Icons.js'

export interface DeskThread { readonly id: string; readonly title: string; readonly status: string; readonly current: boolean }
export interface DeskDestination { readonly id: DesktopPageName; readonly label: string; readonly disabled?: boolean; readonly badge?: ReactNode }

const STATUS_WORDS: Readonly<Record<string, string>> = { waiting: 'needs you', working: 'working', running: 'working', failed: 'failed', error: 'failed', done: 'finished' }

export function DeskBar({ threads, hidden = { waiting: 0, failed: 0 }, page, destinations, inline, threadsOpen, online, newDisabled = false, runtimeStatus, onToggleThreads, onThread, onThreadMenu, onHome, onOpen, onSearch, onSettings, onNew }: {
  /** Threads that need attention but have no tab. */
  readonly hidden?: { readonly waiting: number; readonly failed: number }
  readonly threads: readonly DeskThread[]; readonly page: DesktopPageName | null; readonly destinations: readonly DeskDestination[]; readonly inline: boolean
  readonly threadsOpen: boolean; readonly online: boolean; readonly newDisabled?: boolean; readonly runtimeStatus?: ReactNode
  readonly onToggleThreads: () => void; readonly onThread: (thread: DeskThread) => void; readonly onThreadMenu: (thread: DeskThread, x: number, y: number) => void
  readonly onHome: () => void; readonly onOpen: (id: DesktopPageName) => void; readonly onSearch: () => void; readonly onSettings: () => void; readonly onNew: () => void
}): ReactElement {
  const mod = isMacPlatform() ? '⌘' : 'Ctrl+'
  const hiddenCount = hidden.waiting + hidden.failed
  const hiddenWords = [hidden.waiting ? `${hidden.waiting} more need${hidden.waiting === 1 ? 's' : ''} you` : '', hidden.failed ? `${hidden.failed} more failed` : ''].filter(Boolean).join(', ')
  return <header className="deskbar" data-desk-bar="true">
    <button type="button" className="deskbar__mark" title="Return to the open thread" aria-label="Xerxes, return to the open thread" onClick={onHome}>XERXES</button>
    <button type="button" className="deskbar__link deskbar__threads" aria-expanded={threadsOpen} aria-controls="session-sidebar" aria-label={hiddenCount ? `All threads, ${hiddenWords}` : 'All threads'} title={hiddenCount ? hiddenWords : 'All threads'} onClick={onToggleThreads}><T3Icon name="panelLeft" size={15} /><span className="deskbar__threads-label">All threads</span>{hiddenCount > 0 && <span className="deskbar__count" data-status={hidden.waiting ? 'waiting' : 'failed'} aria-hidden="true"><span className="deskbar__dot" />{hiddenCount}</span>}</button>
    {threads.length > 0 && <nav className="deskbar__tabs" aria-label="Threads in progress">
      {threads.map(thread => {
        const word = STATUS_WORDS[thread.status]
        return <button key={thread.id} type="button" className="deskbar__tab" data-thread-id={thread.id} data-status={word ? thread.status : undefined} aria-current={thread.current && page === null ? 'page' : undefined}
          title={word ? `${thread.title} (${word})` : thread.title} onClick={() => onThread(thread)}
          onContextMenu={e => { e.preventDefault(); onThreadMenu(thread, e.clientX, e.clientY) }}>
          {word && <span className="deskbar__dot" aria-hidden="true" />}<span className="deskbar__title">{thread.title}</span>{word && <span className="sr-only">, {word}</span>}
        </button>
      })}
    </nav>}
    <span className="deskbar__space" />
    {runtimeStatus}
    {inline ? <nav className="deskbar__nav" aria-label="Workspace destinations">
      {destinations.map(item => <button key={item.id} type="button" className="deskbar__link" data-active={item.id === page || undefined} aria-current={item.id === page ? 'page' : undefined} disabled={item.disabled} onClick={() => onOpen(item.id)}>{item.label}{item.badge}</button>)}
    </nav> : <ActionMenu className="deskbar__more" label={destinations.find(item => item.id === page)?.label ?? 'Go to'} name="Workspace destinations" active={destinations.some(item => item.id === page)}
      items={destinations.map(item => ({ id: item.id, label: item.label, current: item.id === page, badge: item.badge, ...(item.disabled ? { disabled: true } : {}), onSelect: () => onOpen(item.id) }))} />}
    <button type="button" className="t3-icon-btn" aria-label="Search threads" title="Search threads" disabled={!online} onClick={onSearch}><T3Icon name="search" size={15} /></button>
    <button type="button" className="t3-icon-btn" aria-label="Settings" title={`Settings (${mod},)`} onClick={onSettings}><T3Icon name="settingsGear" size={15} /></button>
    <button type="button" className="deskbar__new" aria-label="New thread" title={`New thread (${mod}N)`} disabled={newDisabled} onClick={onNew}><T3Icon name="plus" size={14} /><span>New</span></button>
  </header>
}
