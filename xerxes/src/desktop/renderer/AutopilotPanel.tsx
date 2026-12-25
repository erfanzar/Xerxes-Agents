// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useState, type ReactElement } from 'react'
import {
  AUTOPILOT_ALL_NOTE, AUTOPILOT_EXPIRY_LAPSED_NOTE, AUTOPILOT_EXPLANATION, AUTOPILOT_STILL_ASKS, AUTOPILOT_INSTRUCTION_PLACEHOLDER, AUTOPILOT_READ_ONLY_NOTE, AUTOPILOT_STATUS_OPTIONS,
  autopilotExpiresAt, autopilotExpiryOptions, autopilotStateText, autopilotStatus, autopilotStatusInput, autopilotStatusLabel, autopilotToggleInput, defaultAutopilotExpiry, effectiveExpiryChoice,
  isExpiryLapsed, type AutopilotExpiryChoice, type AutopilotStatus,
} from '../../client/autopilot.js'
import { AUTOPILOT_INSTRUCTION_LIMIT, type AutopilotInput } from '../../client/hubController.js'
import type { AutopilotState } from '../../client/hubStore.js'
import type { AutopilotRow } from '../../client/hubTypes.js'
import { ActionFeedback } from './ActionFeedback.js'
import { ChipChoice } from './XChoice.js'

export interface AutopilotPanelProps { readonly autopilot: AutopilotState; readonly live: boolean; readonly onSave: (input: AutopilotInput) => Promise<boolean>; readonly onRetry: () => void }
export const AutopilotToggle = ({ row, label, disabled, onSave }: { readonly row: AutopilotRow; readonly label: string; readonly disabled: boolean; readonly onSave: (i: AutopilotInput) => Promise<boolean> }): ReactElement => (
  <button type="button" className={`switch${row.active ? ' is-on' : ''}`} role="switch" aria-checked={row.active} aria-label={`${row.active ? 'Turn off' : 'Turn on'} Autopilot for ${label}`} title={row.active ? 'Turn off' : `Turn on: ${autopilotStatusLabel(row.mode)}`} disabled={disabled} onClick={() => { void onSave(autopilotToggleInput(row, Date.now())) }} />
)
/** Shows the live state, not the saved mode: "Auto" is selected only while Autopilot runs in Auto. */
export const StatusSeg = ({ value, disabled, offDisabled, label, onChange }: { readonly value: AutopilotStatus; readonly disabled: boolean; readonly offDisabled?: boolean; readonly label: string; readonly onChange: (s: AutopilotStatus) => void }): ReactElement => (
  <div className="seg xap__seg" role="radiogroup" aria-label={label}>
    {AUTOPILOT_STATUS_OPTIONS.map(o => <button key={o.value} type="button" role="radio" aria-checked={value === o.value} title={offDisabled && o.value === 'off' ? 'Turn off All workspaces first' : o.label} className={value === o.value ? 'is-on' : undefined} disabled={disabled || (offDisabled === true && o.value === 'off')} onClick={() => { if (value !== o.value) onChange(o.value) }}>{o.short}</button>)}
  </div>
)
const rowMeta = (r: AutopilotRow): string => [
  autopilotStateText(r),
  r.active && r.expiresAt !== null && r.viaAll !== true && Number.isFinite(Date.parse(r.expiresAt)) ? `until ${new Date(r.expiresAt).toLocaleString()}` : undefined,
  r.enabledBy === null || r.viaAll === true ? undefined : `Turned on by ${r.enabledBy.name}.`,
].filter((p): p is string => p !== undefined).join(' · ')

export function AutopilotEditor({ row, live, saving, onSave, onDone }: { readonly row: AutopilotRow; readonly live: boolean; readonly saving: boolean; readonly onSave: (i: AutopilotInput) => Promise<boolean>; readonly onDone: () => void }): ReactElement {
  const [instruction, setInstruction] = useState(row.instruction), [status, setStatus] = useState<AutopilotStatus>(() => autopilotStatus(row))
  const [expiry, setExpiry] = useState<AutopilotExpiryChoice>(() => defaultAutopilotExpiry(row, Date.now()))
  const id = `autopilot-${row.workspaceId}`, tooLong = instruction.length > AUTOPILOT_INSTRUCTION_LIMIT, nowMs = Date.now(), choice = effectiveExpiryChoice(expiry, row, nowMs)
  return (
    <form className="xap__editor" aria-label={`Autopilot settings for ${row.label}`} onSubmit={async e => {
      e.preventDefault(); if (tooLong) return
      const exp = autopilotExpiresAt(choice, Date.now())
      if (await onSave({ workspaceId: row.workspaceId, enabled: status !== 'off', instruction, ...(status === 'off' ? {} : { mode: status }), ...(exp === undefined ? {} : { expiresAt: exp }) })) onDone()
    }}>
      <div className="xap__grid">
        <span className="xap__label">Mode</span><StatusSeg value={status} disabled={!live || saving} offDisabled={row.viaAll === true} label={`Mode for ${row.label}`} onChange={setStatus} />
        <span className="xap__label">Stop</span><ChipChoice label={`When Autopilot stops for ${row.label}`} value={choice} options={autopilotExpiryOptions(row, nowMs)} disabled={!live || saving} onChange={setExpiry} />
        <label className="xap__label" htmlFor={`${id}-instruction`}>Instruction</label>
        <textarea id={`${id}-instruction`} rows={3} maxLength={AUTOPILOT_INSTRUCTION_LIMIT} value={instruction} disabled={!live || saving} aria-invalid={tooLong ? true : undefined} {...(tooLong ? { 'aria-describedby': `${id}-err` } : {})} placeholder={AUTOPILOT_INSTRUCTION_PLACEHOLDER} onChange={e => setInstruction(e.target.value)} />
      </div>
      {tooLong && <p id={`${id}-err`} role="alert" className="studio-error">Instruction must be {AUTOPILOT_INSTRUCTION_LIMIT} characters or fewer.</p>}
      {isExpiryLapsed(row.expiresAt, nowMs) && <p role="status" className="xap__meta">{AUTOPILOT_EXPIRY_LAPSED_NOTE}</p>}
      <div className="xap__actions"><span className="xap__meta">{instruction.length}/{AUTOPILOT_INSTRUCTION_LIMIT}</span><span className="xap__flex" /><button type="button" className="btn" disabled={saving} onClick={onDone}>Cancel</button><button type="submit" className="btn btn--solid" disabled={!live || saving || tooLong}>{saving ? 'Saving…' : 'Save'}</button></div>
    </form>
  )
}

export function AutopilotPanel({ autopilot, live, onSave, onRetry }: AutopilotPanelProps): ReactElement {
  const [editing, setEditing] = useState<string | undefined>(), [saveTarget, setSaveTarget] = useState<string>(), all = autopilot.all
  const save = (i: AutopilotInput): Promise<boolean> => { setSaveTarget(i.workspaceId); return onSave(i) }
  const hasTarget = saveTarget !== undefined && (all?.workspaceId === saveTarget || autopilot.rows.some(r => r.workspaceId === saveTarget))
  return (
    <section className="xap" aria-label="Autopilot">
      <p className="modal__sub">Auto runs ordinary actions for you. Watch only suggests them. Risky actions still ask first in both.</p>
      <details className="xap__more"><summary>What Auto can do, and what still asks</summary><p>{AUTOPILOT_EXPLANATION}</p><p>{AUTOPILOT_STILL_ASKS}</p></details>
      {!hasTarget && <ActionFeedback error={autopilot.saveError} />}
      {autopilot.phase === 'loading' && !autopilot.rows.length && <p role="status" aria-busy="true" className="xap__meta">Reading Autopilot settings…</p>}
      {autopilot.phase === 'error' && <div role="alert" className="notice is-error"><p>Could not read Autopilot: {autopilot.error ?? 'unknown error'}</p><button type="button" className="btn" onClick={onRetry}>Try again</button></div>}
      {(autopilot.phase === 'ready' || autopilot.rows.length > 0) && <>
        {!autopilot.canEdit && <p role="status" className="xap__meta">{AUTOPILOT_READ_ONLY_NOTE}</p>}
        {all !== undefined && (
          <div className={`xap__all${all.active ? ' is-on' : ''}`} role="group" aria-label="Autopilot for All workspaces">
            <div className="xap__line">
              <span className={`xap__dot${all.active ? ' is-on' : ''}`} aria-hidden="true" />
              <div className="xap__text"><strong>All workspaces</strong><span className="xap__meta">{AUTOPILOT_ALL_NOTE}</span></div>
              {autopilot.canEdit ? <AutopilotToggle row={all} label="All workspaces" disabled={!live || autopilot.savingId === all.workspaceId} onSave={save} /> : <span className="xap__state">{autopilotStateText(all)}</span>}
            </div>
            {autopilot.canEdit && <div className="xap__allmode"><span className="xap__label">Mode</span><StatusSeg value={autopilotStatus(all)} disabled={!live || autopilot.savingId === all.workspaceId} label="Mode for All workspaces" onChange={next => { void save(autopilotStatusInput(all, next, Date.now())) }} /></div>}
            <ActionFeedback busy={autopilot.savingId === all.workspaceId} error={saveTarget === all.workspaceId ? autopilot.saveError : undefined} />
          </div>
        )}
        <h3 className="cap xap__cap">Workspaces</h3>
        {!autopilot.rows.length ? <p role="status" className="notice">No workspace is linked to this Hub yet.</p> : (
          <ul className="xap__list" aria-label="Workspaces">{autopilot.rows.map(r => {
            const ed = editing === r.workspaceId, sav = autopilot.savingId === r.workspaceId
            return (
              <li key={r.workspaceId} className={`xap__row${r.active ? ' is-on' : ''}${ed ? ' is-editing' : ''}`} aria-label={`Autopilot for ${r.label}`}>
                <div className="xap__line">
                  <span className={`xap__dot${r.active ? ' is-on' : ''}`} aria-hidden="true" />
                  <div className="xap__text"><strong>{r.label}</strong><span className="xap__meta">{rowMeta(r)}</span>{r.instruction !== '' && !ed && <span className="xap__instruction">{r.instruction}</span>}</div>
                  {autopilot.canEdit && <><button type="button" className="btn xap__edit" aria-label={`Edit Autopilot for ${r.label}`} aria-expanded={ed} onClick={() => setEditing(ed ? undefined : r.workspaceId)}>Edit</button><AutopilotToggle row={r} label={r.label} disabled={!live || sav || r.viaAll === true} onSave={save} /></>}
                </div>
                <ActionFeedback busy={sav} error={saveTarget === r.workspaceId ? autopilot.saveError : undefined} />
                {autopilot.canEdit && ed && <AutopilotEditor row={r} live={live} saving={sav} onSave={save} onDone={() => setEditing(undefined)} />}
              </li>
            )
          })}</ul>
        )}
      </>}
    </section>
  )
}
