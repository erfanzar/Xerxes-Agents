// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState, type ReactElement } from 'react'

import {
  AUTOPILOT_ALL_NOTE, AUTOPILOT_EXPIRY_LAPSED_NOTE, AUTOPILOT_EXPLANATION, AUTOPILOT_STILL_ASKS, AUTOPILOT_INSTRUCTION_PLACEHOLDER, AUTOPILOT_READ_ONLY_NOTE, AUTOPILOT_STATUS_OPTIONS,
  autopilotExpiresAt, autopilotExpiryOptions, autopilotStateText, autopilotStatus, autopilotToggleInput, defaultAutopilotExpiry, effectiveExpiryChoice,
  isExpiryLapsed, type AutopilotExpiryChoice, type AutopilotStatus,
} from '../../client/autopilot.js'
import { AUTOPILOT_INSTRUCTION_LIMIT } from '../../client/hubController.js'
import type { AutopilotRow } from '../../client/hubTypes.js'
import { useHubState, useServices } from '../context.js'
import { ErrorBanner, SelectField, Sheet } from './Sheet.js'

function Settings({ row }: { row: AutopilotRow }): ReactElement {
  const { connection, autopilot } = useHubState()
  const { controller } = useServices()
  const [instruction, setInstruction] = useState(row.instruction)
  const [status, setStatus] = useState<AutopilotStatus>(() => autopilotStatus(row))
  const [expiry, setExpiry] = useState<AutopilotExpiryChoice>(() => defaultAutopilotExpiry(row, Date.now()))
  const live = connection.state === 'live', saving = autopilot.savingId === row.workspaceId, tooLong = instruction.length > AUTOPILOT_INSTRUCTION_LIMIT, nowMs = Date.now()
  const choice = effectiveExpiryChoice(expiry, row, nowMs)
  const save = async (): Promise<void> => {
    if (tooLong || !live || saving) return
    const expiresAt = autopilotExpiresAt(choice, Date.now())
    if (await controller.setAutopilot({ workspaceId: row.workspaceId, enabled: status !== 'off', instruction, ...(status === 'off' ? {} : { mode: status }), ...(expiresAt === undefined ? {} : { expiresAt }) }))
      setExpiry(defaultAutopilotExpiry({ expiresAt: expiresAt === undefined ? row.expiresAt : expiresAt }, Date.now()))
  }
  return (
    <details className="ap-settings">
      <summary>Settings</summary>
      <form className="model-form" onSubmit={e => { e.preventDefault(); void save() }}>
        <SelectField label="Mode" value={status} onChange={v => setStatus(v === 'auto' || v === 'observe' ? v : 'off')}>
          {AUTOPILOT_STATUS_OPTIONS.map(o => <option key={o.value} value={o.value} disabled={o.value === 'off' && row.viaAll === true}>{o.label}</option>)}
        </SelectField>
        <SelectField label="Stop" value={choice} onChange={v => setExpiry(v as AutopilotExpiryChoice)}>
          {autopilotExpiryOptions(row, nowMs).map(o => <option key={o.value} value={o.value}>{o.label}</option>)}
        </SelectField>
        <label className="field"><span>Standing instruction</span><textarea rows={2} maxLength={AUTOPILOT_INSTRUCTION_LIMIT} value={instruction} placeholder={AUTOPILOT_INSTRUCTION_PLACEHOLDER} onChange={e => setInstruction(e.target.value)} /></label>
        {isExpiryLapsed(row.expiresAt, nowMs) ? <p role="status" className="block-meta">{AUTOPILOT_EXPIRY_LAPSED_NOTE}</p> : null}
        <div className="composer-row">
          <span className="block-meta">{instruction.length}/{AUTOPILOT_INSTRUCTION_LIMIT}</span>
          <button type="submit" className="btn btn-primary" disabled={!live || saving || tooLong}>{saving ? 'Saving…' : 'Save'}</button>
        </div>
      </form>
    </details>
  )
}

function Line({ row, label, note }: { row: AutopilotRow; label: string; note?: string }): ReactElement {
  const { autopilot, connection } = useHubState()
  const { controller } = useServices()
  const live = connection.state === 'live', saving = autopilot.savingId === row.workspaceId
  const meta = [
    autopilotStateText(row),
    row.active && row.expiresAt !== null && row.viaAll !== true ? `until ${new Date(row.expiresAt).toLocaleString()}` : undefined,
    row.enabledBy === null || row.viaAll === true ? undefined : `Turned on by ${row.enabledBy.name}.`,
  ].filter(Boolean).join(' · ')
  return (
    <li className={`ap-line${row.active ? ' is-on' : ''}`} aria-label={`Autopilot for ${label}`}>
      <div className="ap-head">
        <div className="ap-text">
          <strong>{label}</strong><span className="block-meta">{meta}</span>
          {note === undefined ? null : <span className="block-meta">{note}</span>}
          {row.instruction === '' ? null : <span className="ap-instruction">{row.instruction}</span>}
        </div>
        {autopilot.canEdit ? <button type="button" className={`ap-switch${row.active ? ' is-on' : ''}`} role="switch" aria-checked={row.active} aria-label={`${row.active ? 'Turn off' : 'Turn on'} Autopilot for ${label}`} disabled={!live || saving || row.viaAll === true} onClick={() => { void controller.setAutopilot(autopilotToggleInput(row, Date.now())) }} /> : null}
      </div>
      {autopilot.canEdit ? <Settings row={row} /> : null}
    </li>
  )
}

export function AutopilotBody(): ReactElement {
  const { autopilot } = useHubState()
  const { controller } = useServices()
  return (
    <>
      <p className="summary">{AUTOPILOT_EXPLANATION}</p>
      <p className="summary">{AUTOPILOT_STILL_ASKS}</p>
      {autopilot.phase === 'loading' && autopilot.rows.length === 0 ? <p role="status" aria-busy="true">Reading Autopilot settings…</p> : null}
      {autopilot.phase === 'error' ? <ErrorBanner message={`Could not read Autopilot: ${autopilot.error ?? 'unknown error'}`} onRetry={() => { void controller.loadAutopilot() }} /> : null}
      {autopilot.phase === 'ready' || autopilot.rows.length > 0 ? (
        <>
          {autopilot.canEdit ? null : <p role="status" className="block-meta">{AUTOPILOT_READ_ONLY_NOTE}</p>}
          <ul className="ap-rows" aria-label="Workspaces">
            {autopilot.all === undefined ? null : <Line key="*" row={autopilot.all} label="All workspaces" note={AUTOPILOT_ALL_NOTE} />}
            {autopilot.rows.map(row => <Line key={row.workspaceId} row={row} label={row.label} />)}
          </ul>
          {autopilot.rows.length === 0 ? <p role="status" className="notice">No workspace is linked to this Hub yet.</p> : null}
        </>
      ) : null}
      {autopilot.saveError === undefined ? null : <p role="alert" className="field-error">{autopilot.saveError}</p>}
    </>
  )
}

export function AutopilotSheet({ onClose }: { onClose: () => void }): ReactElement {
  const { controller } = useServices()
  useEffect(() => { void controller.loadAutopilot() }, [controller])
  return <Sheet title="Autopilot" onClose={onClose} tall><AutopilotBody /></Sheet>
}
