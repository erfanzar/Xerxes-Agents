// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useMemo, useRef, useState, type ReactElement, type ReactNode } from 'react'
import { useDesktopNavigation } from './DesktopPanels.js'
import { Icon, type IconName } from './Icon.js'
import { Markdown } from './markdown.js'
import { isPlanReview, store, type Snapshot } from './store.js'
import { TodoList } from './Todos.js'
import type { DiffFile } from './types.js'

function Shell({ title, detail, extraClass, children }: { title: string; detail?: string; extraClass?: string; children: ReactNode }): ReactElement {
  return <div className={extraClass ? `workspace-shell ${extraClass}` : 'workspace-shell'}>
    <div className="workspace-return">
      <button type="button" className="workspace-return__btn" aria-label="Back to conversation" title="Back to conversation (Esc)" onClick={() => store.setTab('activity')}><span className="workspace-return__arrow" aria-hidden="true">←</span><span>Back to conversation</span></button>
      <span className="workspace-return__title">{title}</span>
      {detail && <span className="workspace-return__meta">{detail}</span>}
      <kbd className="workspace-return__hint" aria-hidden="true">Esc</kbd>
    </div>
    {children}
  </div>
}

function TabEmpty({ icon, heading, body, extra, hideMark = true }: { icon: IconName; heading: string; body: string; extra?: ReactNode; hideMark?: boolean }): ReactElement {
  return <div className="tabempty">
    <div className="tabempty__mark" {...(hideMark ? { 'aria-hidden': 'true' as const } : {})}><Icon name={icon} size={22} /></div>
    <h1>{heading}</h1>{extra}<p>{body}</p>
  </div>
}

export function ChangesTab({ snap }: { snap: Snapshot }): ReactElement {
  const navigate = useDesktopNavigation(), files = snap.changes
  const allChanges = <button type="button" className="btn" onClick={() => navigate('review')}>Review working tree, including new files</button>
  const totals = useMemo(() => ({ adds: files.reduce((s, f) => s + f.adds, 0), dels: files.reduce((s, f) => s + f.dels, 0) }), [files])
  if (files.length === 0) return <Shell title="Session edits"><TabEmpty icon="changes" heading="No recorded edits yet" extra={allChanges} body="File edits the agents make land here as reviewable diffs, with per-file additions, deletions, and hunks folded from each edit." /></Shell>
  const count = `${files.length} file${files.length === 1 ? '' : 's'}`
  return <Shell title="Session edits" detail={count}>
    <div className="changes">
      {allChanges}
      <div className="changes__bar">
        <span className="changes__stat">{count} · <span className="add">+{totals.adds}</span> <span className="del">−{totals.dels}</span></span>
        <span style={{ flex: '1 1 auto' }} />
        {snap.changesKept ? <span className="changes__stat">Kept · tracking continues</span> : <button type="button" className="btn" onClick={() => store.ackChanges()}>Keep all</button>}
        <button type="button" className="btn btn--ghost" title="Reverse this session's recorded edits across every file" onClick={() => { void store.undoChanges(null) }}>Undo all</button>
      </div>
      {files.map(file => <DiffFileCard key={file.path} file={file} focusAt={snap.changesFocus?.path === file.path ? snap.changesFocus.at : undefined} />)}
      <p className="changes__note">Built from the file edits this task made. Your working tree is the source of truth; Undo asks the runtime to restore a file.</p>
    </div>
  </Shell>
}

function DiffFileCard({ file, focusAt }: { file: DiffFile; focusAt?: number | undefined }): ReactElement {
  const [open, setOpen] = useState(true), [focused, setFocused] = useState(false), ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (focusAt === undefined) return
    setOpen(true); setFocused(true)
    ref.current?.scrollIntoView({ block: 'start', behavior: typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' })
    const timer = setTimeout(() => setFocused(false), 1_600)
    return () => clearTimeout(timer)
  }, [focusAt])
  return <div className="dfile" ref={ref} data-focused={focused || undefined}>
    <div className="dfile__head">
      <span className="dot dot--done" aria-hidden="true" />
      <button type="button" className="dfile__path" aria-expanded={open} onClick={() => setOpen(v => !v)} title="Toggle hunks">{file.path}{file.isNew ? <span className="chipbtn dfile__new">New</span> : null}</button>
      <span className="dfile__stat"><span className="add">+{file.adds}</span> <span className="del">−{file.dels}</span></span>
      <button type="button" className="chipbtn" title="Reverse this session's recorded edits to this file" onClick={() => { void store.undoChanges(file.path) }}>undo</button>
    </div>
    {open && file.hunks.map((line, i) => <div key={i} className={`dline dline--${line.kind}`}>
      <span className="no">{line.kind === 'hunk' ? '…' : line.kind === 'del' ? '-' : line.kind === 'add' ? '+' : ' '}</span><span className="tx">{line.text || ' '}</span>
    </div>)}
  </div>
}

export function PlanTab({ snap }: { snap: Snapshot }): ReactElement {
  const plan = snap.plan, items = plan?.items ?? [], done = items.filter(i => i.done).length
  const todos = snap.todos ?? [], doneTodos = todos.filter(i => i.status === 'completed').length
  const detail = todos.length > 0 ? `${doneTodos}/${todos.length} done` : items.length > 0 ? `${done}/${items.length} done` : undefined
  if (!plan) {
    return snap.todos != null
      ? <Shell title="Plan & to-dos" {...(detail ? { detail } : {})}><div className="plan plan--tab"><TodoList items={snap.todos} /></div></Shell>
      : <Shell title="Plan & to-dos"><TabEmpty icon="pause" hideMark={false} heading={snap.planMode ? 'Planning in progress' : 'No plan yet'} body={snap.planMode ? 'Plan mode is on. The agent explores and proposes a checklist here before editing files. Steer it from the composer.' : 'Turn on Plan mode in the composer (Shift+Tab or ⌘K → Plan mode), and the checklist the agent proposes appears here for review.'} /></Shell>
  }
  return <Shell title="Plan & to-dos" {...(detail ? { detail } : {})}>
    <div className="plan plan--tab">
      {snap.todos != null && <TodoList items={snap.todos} />}
      <div className="plan__head"><span className="plan__title">Working plan</span><span className="plan__meta">{snap.planMode ? <><Icon name="pause" size={11} /> Plan mode</> : 'Approved · executing'} · turn {plan.turn}{items.length ? ` · ${done}/${items.length} done` : ''}</span></div>
      {items.length > 0 && <div className="pl-list">{items.map((item, i) => <div key={i} className={`pl-item${item.done ? ' done' : ''}`}><span className="pl-box" /><span className="pl-txt">{item.text}</span></div>)}</div>}
      <div className="plan__doc"><Markdown text={plan.markdown} /></div>
      {snap.question && isPlanReview(snap.question) && <div className="plan__actions"><span className="appr-policy">A plan review is waiting in Activity.</span><button type="button" className="btn btn--solid" onClick={() => store.setTab('activity')}>Review in Activity</button></div>}
    </div>
  </Shell>
}

export function LogTab({ snap }: { snap: Snapshot }): ReactElement {
  const ref = useRef<HTMLDivElement>(null), pinned = useRef(true), entries = snap.log
  useEffect(() => { const el = ref.current; if (el && pinned.current) el.scrollTop = el.scrollHeight })
  if (entries.length === 0) return <Shell title="Event log" extraClass="workspace-shell--log"><TabEmpty icon="listBullets" heading="Event log" body="A diagnostic trace of what the runtime reported, newest last, one line per event. It fills while a task runs and keeps the most recent 400." /></Shell>
  return <Shell title="Event log" detail={`${entries.length}`} extraClass="workspace-shell--log">
    <div className="loglist" ref={ref} onScroll={() => { const el = ref.current; if (el) pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40 }}>
      {entries.map(e => <div key={e.id} className="logrow"><span className="logrow__turn">t{e.turn}</span><span className="logrow__type">{e.type}</span><span className="logrow__sum">{e.summary}</span></div>)}
    </div>
  </Shell>
}
