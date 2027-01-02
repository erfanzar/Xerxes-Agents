// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useState, type ReactElement } from 'react'

import {
  AUTOPILOT_ALL_NOTE, AUTOPILOT_EXPIRY_LAPSED_NOTE, AUTOPILOT_INSTRUCTION_PLACEHOLDER, AUTOPILOT_READ_ONLY_NOTE,
  autopilotExpiresAt, autopilotExpiryOptions, autopilotStateText, autopilotStatus, defaultAutopilotExpiry, effectiveExpiryChoice,
  isExpiryLapsed, type AutopilotExpiryChoice, type AutopilotStatus,
} from '../../client/autopilot.js'
import { AUTOPILOT_INSTRUCTION_LIMIT } from '../../client/hubController.js'
import { AUTOPILOT_ALL_ID, type AutopilotRow } from '../../client/hubTypes.js'
import { useHubState, useNow, useServices } from '../context.js'
import { placeLabel, untilText } from '../viewModel.js'
import { Glyph } from './Glyph.js'
import { ErrorBanner, SelectField, Sheet } from './Sheet.js'

const MODES: readonly { readonly value: AutopilotStatus; readonly title: string; readonly note: string }[] = [
  { value: 'off', title: 'Off', note: 'Voice requests and background work wait for your Confirm' },
  { value: 'observe', title: 'Watch only', note: 'Proposes actions and records answers' },
  { value: 'auto', title: 'Auto', note: 'Starts, steers and stops tasks, runs commands and edits files without asking' },
]

const STILL_NEEDS_YOU: readonly string[] = [
  'Permission requests. Only people decide them, apart from some plans that are ready to start.',
  'Risky actions. They always wait for your Confirm.',
  'Conversations with other people, and work that involves another workspace, Antigravity or a swarm.',
  'Setting or replacing a goal from a schedule, an event or a job review.',
  'Background work that was retried or that Xerxes could not verify.',
]

/** Scope, mode and end time are all on screen before anything is switched on. */
export function AutopilotEditor({ row, label, onClose }: { readonly row: AutopilotRow; readonly label: string; readonly onClose: () => void }): ReactElement {
  const { connection, autopilot } = useHubState()
  const { controller } = useServices()
  const [instruction, setInstruction] = useState(row.instruction)
  const [status, setStatus] = useState<AutopilotStatus>(() => autopilotStatus(row))
  const [expiry, setExpiry] = useState<AutopilotExpiryChoice>(() => defaultAutopilotExpiry(row, Date.now()))
  const [failed, setFailed] = useState(false)
  const live = connection.state === 'live', saving = autopilot.savingId === row.workspaceId, nowMs = Date.now()
  const choice = effectiveExpiryChoice(expiry, row, nowMs)
  const save = async (): Promise<void> => {
    if (!live || saving) return
    setFailed(false)
    const expiresAt = autopilotExpiresAt(choice, Date.now())
    if (await controller.setAutopilot({ workspaceId: row.workspaceId, enabled: status !== 'off', instruction, ...(status === 'off' ? {} : { mode: status }), ...(expiresAt === undefined ? {} : { expiresAt }) })) onClose()
    else setFailed(true)
  }
  return (
    <Sheet title={label} onClose={onClose}>
      <form onSubmit={e => { e.preventDefault(); void save() }}>
        {row.workspaceId === AUTOPILOT_ALL_ID ? <p className="hint">{AUTOPILOT_ALL_NOTE}</p> : null}
        <div role="group" aria-label="Mode" className="option-group">
          {MODES.map(({ value, title, note }) => {
            const held = value === 'off' && row.viaAll === true
            return (
              <button key={value} type="button" className="option" aria-pressed={status === value} disabled={held} onClick={() => setStatus(value)}>
                <span>{title}<span className="option-note">{held ? 'Turn off All workspaces first' : note}</span></span><Glyph name="check" size={20} />
              </button>
            )
          })}
        </div>
        <SelectField label="Ends" value={choice} disabled={status === 'off'} onChange={v => setExpiry(v as AutopilotExpiryChoice)}>
          {autopilotExpiryOptions(row, nowMs).map(o => <option key={o.value} value={o.value}>{o.label}</option>)}
        </SelectField>
        {isExpiryLapsed(row.expiresAt, nowMs) ? <p role="status" className="hint">{AUTOPILOT_EXPIRY_LAPSED_NOTE}</p> : null}
        <label className="field"><span>Standing instruction</span><textarea rows={3} maxLength={AUTOPILOT_INSTRUCTION_LIMIT} value={instruction} placeholder={AUTOPILOT_INSTRUCTION_PLACEHOLDER} onChange={e => setInstruction(e.target.value)} /></label>
        {row.enabledBy === null || row.viaAll === true ? null : <p className="hint">{`Turned on by ${row.enabledBy.name}.`}</p>}
        {failed ? <p role="alert" className="field-error">{autopilot.saveError ?? 'That was not saved. Try again.'}</p> : null}
        {live ? null : <p className="hint">Saving needs a live connection.</p>}
        <div className="actions"><button type="submit" className="btn btn-primary" disabled={!live || saving}>{saving ? 'Saving…' : 'Save'}</button></div>
      </form>
    </Sheet>
  )
}

export function AutopilotBody(): ReactElement {
  const state = useHubState(), now = useNow(), { autopilot } = state
  const { controller } = useServices()
  const [picked, setPicked] = useState<string | undefined>(undefined)
  const rows = [...(autopilot.all === undefined ? [] : [autopilot.all]), ...autopilot.rows]
  const open = autopilot.canEdit ? rows.find(r => r.workspaceId === picked) : undefined
  const labelOf = (row: AutopilotRow): string => row.workspaceId === AUTOPILOT_ALL_ID ? 'All workspaces' : placeLabel(state, row.workspaceId, row.label)
  const metaOf = (row: AutopilotRow): string =>
    [autopilotStateText(row), row.active && row.expiresAt !== null && row.viaAll !== true ? untilText(row.expiresAt, now) : undefined].filter(Boolean).join(' · ')
  return (
    <>
      <p className="page-note">Xerxes can act for you in the workspaces you choose.</p>
      {autopilot.phase === 'loading' && rows.length === 0 ? <p role="status" aria-busy="true">Reading Autopilot settings…</p> : null}
      {autopilot.phase === 'error' ? <ErrorBanner message={`Could not read Autopilot: ${autopilot.error ?? 'unknown error'}`} onRetry={() => { void controller.loadAutopilot() }} /> : null}
      {autopilot.phase === 'ready' || rows.length > 0 ? (
        <>
          {autopilot.canEdit ? null : <p role="status" className="page-note">{AUTOPILOT_READ_ONLY_NOTE}</p>}
          {rows.length === 0 ? null : (
            <ul className="card card-rows rows" aria-label="Workspaces">
              {rows.map(row => {
                const text = <><span className="row-title">{labelOf(row)}</span><span className="row-sub">{metaOf(row)}</span></>
                return (
                  <li key={row.workspaceId}>
                    {autopilot.canEdit ? (
                      <button type="button" className="row" aria-haspopup="dialog" onClick={() => setPicked(row.workspaceId)}><span className="row-text">{text}</span><Glyph name="chev" size={17} /></button>
                    ) : (
                      <div className="row"><div className="row-text">
                        {text}
                        {row.enabledBy === null || row.viaAll === true ? null : <span className="row-sub">{`Turned on by ${row.enabledBy.name}.`}</span>}
                        {row.instruction === '' ? null : <span className="ap-instruction">{row.instruction}</span>}
                      </div></div>
                    )}
                  </li>
                )
              })}
            </ul>
          )}
          {autopilot.rows.length === 0 ? <p role="status" className="page-note">No workspace is linked to this Hub yet.</p> : null}
        </>
      ) : null}
      <details className="fold">
        <summary>What still needs you</summary>
        <ul className="plain-list">{STILL_NEEDS_YOU.map(text => <li key={text}>{text}</li>)}</ul>
      </details>
      {open === undefined ? null : <AutopilotEditor key={open.workspaceId} row={open} label={labelOf(open)} onClose={() => setPicked(undefined)} />}
    </>
  )
}
