// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactElement, type ReactNode, type RefObject } from 'react'

import type { SelectedSession } from '../../client/hubStore.js'
import { toolPhrase, type TaskActivity } from '../../client/taskTypes.js'
import { useServices } from '../context.js'
import { createTranscriptScroll } from '../transcriptScroll.js'
import { BlockList } from './BlockList.js'
import { WorkingGrid } from './TaskRow.js'

type TranscriptScroll = ReturnType<typeof createTranscriptScroll>
export interface FollowScroll { readonly away: boolean; readonly toBottom: () => void; readonly beforePrepend: () => void }

export function useFollowScroll(list: RefObject<HTMLElement | null>, ready: boolean, deps: readonly unknown[], onMove?: (nearTop: boolean) => void): FollowScroll {
  const follow = useRef<TranscriptScroll | undefined>(undefined)
  const [away, setAway] = useState(false)
  const moveHandler = useRef(onMove)
  moveHandler.current = onMove

  useLayoutEffect(() => {
    follow.current = createTranscriptScroll({
      y: () => window.scrollY, height: () => document.documentElement.scrollHeight, viewport: () => window.innerHeight,
      top: () => list.current?.getBoundingClientRect().top ?? Infinity,
      blocks: () => Array.from(list.current?.querySelectorAll<HTMLElement>('[data-block-id]') ?? [])
        .filter(el => el.getClientRects().length > 0).map(el => ({ id: el.dataset.blockId!, top: el.getBoundingClientRect().top })),
      scrollTo: y => window.scrollTo(0, y),
    })
    const onScroll = (): void => {
      const cur = follow.current
      if (!cur) return
      const nearTop = cur.moved()
      setAway(!cur.pinned())
      moveHandler.current?.(nearTop)
    }
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => { window.removeEventListener('scroll', onScroll); follow.current = undefined }
  }, [list])

  useLayoutEffect(() => {
    if (!ready) return
    follow.current?.changed()
    setAway(!(follow.current?.pinned() ?? true))
    // eslint-disable-next-line react-hooks/exhaustive-deps -- caller lists content deps
  }, [ready, ...deps])

  // The keyboard changes how much is visible. Someone reading the newest lines keeps seeing them.
  useEffect(() => {
    const viewport = window.visualViewport
    if (!ready || !viewport) return undefined
    let frame: number | undefined
    const resized = (): void => {
      if (!(follow.current?.pinned() ?? false)) return
      if (frame !== undefined) cancelAnimationFrame(frame)
      frame = requestAnimationFrame(() => { frame = undefined; follow.current?.toBottom() })
    }
    viewport.addEventListener('resize', resized)
    return () => { viewport.removeEventListener('resize', resized); if (frame !== undefined) cancelAnimationFrame(frame) }
  }, [ready])

  const toBottom = useCallback(() => { follow.current?.toBottom(); setAway(false) }, [])
  const beforePrepend = useCallback(() => { follow.current?.beforePrepend() }, [])
  return { away, toBottom, beforePrepend }
}

export function JumpToLatest({ visible, waiting = 0, onJump }: { visible: boolean; waiting?: number; onJump: () => void }): ReactElement | null {
  return visible ? <button type="button" className="jump-latest" onClick={onJump}>{waiting > 0 ? `${waiting} waiting for you · Jump to latest` : 'Jump to latest'} <span aria-hidden="true">↓</span></button> : null
}

const workingPhrase = (a: TaskActivity): string =>
  a.kind === 'thinking' ? 'Thinking…' : a.kind === 'tool' ? `${toolPhrase(a.name)}…` : a.kind === 'agents' ? (a.waiting > 1 ? `Waiting on ${a.waiting} agents…` : 'Waiting on agent…') : 'Working…'

function LiveWorkingRow({ label }: { readonly label: string }): ReactElement {
  return (
    <div className="live-working" role="status" aria-live="polite">
      <WorkingGrid />
      <span className="shine">{label}</span>
    </div>
  )
}

export function TaskTranscript({ selected, working = false, children }: { selected: SelectedSession; working?: boolean; children?: ReactNode }): ReactElement {
  const { controller, store } = useServices()
  const root = useRef<HTMLDivElement>(null), loading = useRef(false), prepend = useRef<() => void>(() => {})

  const loadOlder = useCallback(async (automatic = false): Promise<void> => {
    const cur = store.getSnapshot().selected
    if (loading.current || !cur || cur.workspaceId !== selected.workspaceId || cur.sessionId !== selected.sessionId || cur.phase !== 'ready' || !cur.hasOlder || cur.loadingOlder || (automatic && cur.olderError !== undefined)) return
    loading.current = true; prepend.current()
    try { await controller.loadOlder() } finally { loading.current = false }
  }, [controller, store, selected.workspaceId, selected.sessionId])

  const follow = useFollowScroll(root, selected.phase === 'ready', [selected.older, selected.tail.blocks, selected.tail.pending, selected.tail.todos, working], nearTop => { if (nearTop) void loadOlder(true) })
  prepend.current = follow.beforePrepend

  const blocks = [...selected.older, ...selected.tail.blocks], showWorking = working && selected.tail.pending.length === 0
  return (
    <div ref={root} className="task-transcript" aria-label="Task conversation" aria-busy={selected.phase === 'loading'}>
      {selected.hasOlder && selected.phase === 'ready' ? (
        <div className="older">
          {selected.olderError === undefined ? null : <p role="alert" className="field-error">{selected.olderError}</p>}
          <button type="button" className="btn btn-quiet" disabled={selected.loadingOlder} onClick={() => { void loadOlder() }}>{selected.loadingOlder ? 'Loading…' : 'Load earlier messages'}</button>
        </div>
      ) : null}
      {selected.phase === 'ready' && blocks.length === 0 && !showWorking ? <p className="empty">Nothing recorded for this task yet.</p> : null}
      <BlockList blocks={blocks} prefix="task" />
      {showWorking ? <LiveWorkingRow label={workingPhrase(selected.tail.activity)} /> : null}
      {children}
      <JumpToLatest visible={follow.away} waiting={selected.tail.pending.length} onJump={follow.toBottom} />
    </div>
  )
}
