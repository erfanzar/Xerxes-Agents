// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useState, type ReactElement } from 'react'

import { relativeTime } from '../../client/format.js'
import { SNOOZE_CHOICES, type NeedChange, type NeedItem, type NeedKind } from '../../client/needs.js'
import { Glyph, NeedsTile, type GlyphName } from './Glyph.js'
import { Sheet } from './Sheet.js'

const LOOK: Readonly<Record<NeedKind, { readonly glyph: GlyphName; readonly heading: string }>> = {
  question: { glyph: 'question', heading: 'Waiting for your answer' }, approval: { glyph: 'shield', heading: 'Waiting for your approval' },
  card: { glyph: 'shield', heading: 'Waiting for your approval' }, expired: { glyph: 'shield', heading: 'Expired request' },
  failed: { glyph: 'cross', heading: 'Task stopped' }, blocked: { glyph: 'flag', heading: 'Goal blocked' },
  job: { glyph: 'flag', heading: 'Job needs a decision' }, schedule: { glyph: 'auto', heading: 'Schedule paused' }, report: { glyph: 'bell', heading: 'Report' },
}

export function NeedRow({ need, now, onPick }: { readonly need: NeedItem; readonly now: number; readonly onPick: () => void }): ReactElement {
  const { glyph, heading } = LOOK[need.kind]
  return (
    <button type="button" className="row" aria-haspopup="dialog" onClick={onPick}>
      {need.kind === 'failed' ? <span className="mark mark-bad"><Glyph name={glyph} /></span> : <NeedsTile name={glyph} />}
      <span className="row-text"><span className="row-title">{need.title}</span><span className="row-sub">{need.kind === 'expired' ? 'Expired before you answered' : need.detail ?? heading}</span></span>
      <span className="row-end"><time dateTime={need.since}>{relativeTime(need.since, now)}</time></span><Glyph name="chev" size={17} />
    </button>
  )
}

export interface NeedSheetProps {
  readonly need: NeedItem; readonly busy: boolean; readonly live: boolean; readonly error?: string | undefined
  /** Where this can be handled on the phone. Without it, `note` says where to go instead. */
  readonly open?: { readonly label: string; readonly go: () => void } | undefined
  readonly note?: string | undefined
  /** Resolves to whether the change went through. */
  readonly onChange: (change: NeedChange) => Promise<boolean>
  readonly onClose: () => void
}

/** Everything that can be done with one item. It never approves anything. */
export function NeedSheet({ need, busy, live, error, open, note, onChange, onClose }: NeedSheetProps): ReactElement {
  // An error left over from another item says nothing about this one.
  const [tried, setTried] = useState(false)
  const change = async (next: NeedChange): Promise<void> => { setTried(true); if (await onChange(next)) onClose() }
  const row = (glyph: GlyphName, label: string, onClick: () => void, disabled = busy || !live): ReactElement => (
    <button key={label} type="button" className="row" disabled={disabled} onClick={onClick}>
      <span className="mark mark-dim"><Glyph name={glyph} /></span><span className="row-text"><span className="row-title">{label}</span></span>
    </button>
  )
  return (
    <Sheet title={LOOK[need.kind].heading} onClose={onClose}>
      <p className="request-about">{need.title}</p>
      {need.detail === undefined ? null : <p className="hint">{need.detail}</p>}
      {need.kind === 'expired' ? <p className="hint">It expired before you answered, so nothing ran.</p> : null}
      {need.recommended === undefined ? null : <p className="hint">Recommended answer: {need.recommended}</p>}
      {note === undefined ? null : <p className="hint">{note}</p>}
      {live ? null : <p className="hint">Changes need a live connection.</p>}
      {tried && error !== undefined ? <p role="alert" className="field-error">{error}</p> : null}
      {open === undefined ? null : row('chat', open.label, () => { onClose(); open.go() }, false)}
      {need.canAskAgain ? row('auto', 'Ask again', () => { void change({ id: need.id, action: 'ask_again' }) }) : null}
      {SNOOZE_CHOICES.map(c => row('bell', c.label, () => { void change({ id: need.id, action: 'snooze', minutes: c.minutes }) }))}
      {need.canDismiss ? row('cross', 'Dismiss', () => { void change({ id: need.id, action: 'dismiss' }) }) : null}
    </Sheet>
  )
}
