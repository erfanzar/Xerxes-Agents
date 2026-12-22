// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useState, type ReactElement, type ReactNode } from 'react'
import type { SupervisorConfigInput, SupervisorOptionsInput } from '../../client/hubController.js'
import type { MachinesState, SupervisorConfigState } from '../../client/hubStore.js'
import { XerxesLogoMark } from './BrandMark.js'
import { healthText } from './HubPhonePanel.js'
import { localMachineLabel } from './runModeView.js'
import { ChipChoice, ListChoice } from './XChoice.js'

export interface ModelChooserProps {
  readonly machines: MachinesState; readonly config: SupervisorConfigState
  readonly onOptions: (input: SupervisorOptionsInput) => void; readonly onSave: (input: SupervisorConfigInput) => Promise<boolean>
  readonly onOpen?: () => void; readonly onClose?: () => void; readonly embedded?: boolean
}

function effortLabelOf(effort: string, label?: string): string {
  if (label?.trim()) return label.trim()
  const k = effort.trim().toLowerCase()
  return k === 'xhigh' ? 'Extra high' : k === 'none' || k === 'off' ? 'Off' : k ? `${k[0]!.toUpperCase()}${k.slice(1)}` : effort
}

function Step({ num, labelId, label, locked, done, hint, children }: {
  readonly num: number; readonly labelId: string; readonly label: string
  readonly locked?: boolean; readonly done?: boolean; readonly hint?: string; readonly children: ReactNode
}): ReactElement {
  return (
    <div className="xfield modelchooser__step" data-locked={locked ? '' : undefined} data-done={done ? '' : undefined}>
      <div className="modelchooser__step-head">
        <span className="modelchooser__step-num" aria-hidden="true">{num}</span>
        <span id={labelId} className="xfield__label">{label}</span>
        {locked && hint ? <span className="modelchooser__step-hint">{hint}</span> : null}
      </div>
      {locked ? null : children}
    </div>
  )
}

export function ModelChooser({ machines, config, onOptions, onSave, onOpen, onClose, embedded }: ModelChooserProps): ReactElement {
  const only = machines.list.length === 1 ? machines.list[0]!.id : ''
  const machineLabelId = useId(), profileLabelId = useId(), modelLabelId = useId(), effortLabelId = useId()
  const [machineId, setMachineId] = useState(config.config?.machineId ?? only)
  const [profile, setProfile] = useState(config.config?.profile ?? '')
  const [model, setModel] = useState(config.config?.model ?? '')
  const [effort, setEffort] = useState(config.config?.effort ?? '')
  const editable = config.canEdit, opts = config.options.options
  const forMachine = opts?.machineId === machineId ? opts : undefined
  const forProfile = forMachine?.profile !== undefined && forMachine.profile === profile ? forMachine : undefined
  const forModel = forProfile?.model !== undefined && forProfile.model === model ? forProfile : undefined

  useEffect(() => { onOpen?.() }, [])
  useEffect(() => { if (machineId === '' && only !== '') setMachineId(only) }, [machineId, only])
  useEffect(() => { if (machineId !== '') onOptions({ machineId, ...(profile ? { profile } : {}), ...(model ? { model } : {}) }) }, [machineId])
  useEffect(() => { if (forMachine?.profile !== undefined && profile === '') setProfile(forMachine.profile) }, [forMachine, profile])
  useEffect(() => { if (forProfile?.model !== undefined && model === '') setModel(forProfile.model) }, [forProfile, model])

  const loading = config.options.phase === 'loading', ready = machineId !== '' && profile !== '' && model !== ''
  const rank = (m: (typeof machines.list)[number]): number => (m.id === machineId ? 0 : m.modelsSupported && m.health === 'online' ? 1 : m.modelsSupported ? 2 : 3)
  const sortedMachines = [...machines.list].sort((a, b) => rank(a) - rank(b))
  const unconfigured = config.status === 'unconfigured' ? <p className="studio-muted">Superagent has no model yet. Choose a machine, provider profile and model.</p> : null
  const optEmpty = (kind: string): string => (loading ? 'Asking the machine…' : config.options.phase === 'error' ? `Could not load ${kind} from this machine.` : kind === 'profiles' ? 'This machine has no provider profile.' : 'This profile lists no models.')

  return (
    <form className={`modelchooser${embedded === true ? ' modelchooser--embedded' : ''}`} aria-label="Superagent model" aria-busy={loading}
      onSubmit={e => { e.preventDefault(); if (ready && editable) void onSave({ machineId, profile, model, effort: effort || null }).then(ok => { if (ok) onClose?.() }) }}>
      {embedded === true ? unconfigured : (
        <div className="modelchooser__head">
          <div className="modelchooser__title-row">
            <XerxesLogoMark size={20} className="modelchooser__logo" decorative /><strong>Superagent model</strong>
            {onClose ? <button type="button" className="btn" onClick={onClose}>Close</button> : null}
          </div>
          {unconfigured}
        </div>
      )}
      {!editable && <p role="status" className="studio-muted">Only the Hub owner can change this model. This is what Superagent uses now.</p>}
      {machines.error && <p role="alert" className="action-card__error">{machines.error}</p>}
      {machines.phase === 'ready' && machines.list.length === 0 && <p role="status" className="notice">No machine is linked to this Hub yet. Use “Link {localMachineLabel()}” in Settings → Hub &amp; phone.</p>}
      <Step num={1} labelId={machineLabelId} label="Machine" done={machineId !== ''}>
        <ListChoice label="Machine" ariaLabelledBy={machineLabelId} value={machineId} disabled={!editable} empty="No machine is linked yet."
          onChange={id => { setMachineId(id); setProfile(''); setModel(''); setEffort('') }}
          options={sortedMachines.map(m => ({ value: m.id, label: m.label, hint: m.health === 'online' ? (m.modelsSupported ? '' : 'No models') : healthText(m.health), disabled: !m.modelsSupported && m.id !== machineId }))} />
      </Step>
      <Step num={2} labelId={profileLabelId} label="Provider profile" locked={machineId === ''} done={profile !== ''} hint="Choose a machine first">
        <ListChoice label="Provider profile" ariaLabelledBy={profileLabelId} value={profile} disabled={!editable || machineId === ''}
          onChange={p => { setProfile(p); setModel(''); setEffort(''); if (p) onOptions({ machineId, profile: p }) }}
          options={(forMachine?.profiles ?? []).map(i => ({ value: i.name, label: i.label, hint: i.provider }))} empty={optEmpty('profiles')} />
      </Step>
      <Step num={3} labelId={modelLabelId} label="Model" locked={profile === ''} done={model !== ''} hint="Choose a profile first">
        <ListChoice label="Model" ariaLabelledBy={modelLabelId} value={model} disabled={!editable || profile === ''}
          onChange={id => { setModel(id); setEffort(''); if (id) onOptions({ machineId, profile, model: id }) }}
          options={(forProfile?.models ?? []).map(i => ({ value: i.id, label: i.label || i.id, hint: !i.label || i.label === i.id ? '' : i.id }))} empty={optEmpty('models')} />
      </Step>
      <Step num={4} labelId={effortLabelId} label="Thinking effort" locked={model === ''} hint="Choose a model first">
        <ChipChoice label="Thinking effort" ariaLabelledBy={effortLabelId} value={effort} disabled={!editable} onChange={setEffort}
          options={[{ value: '', label: forModel?.defaultEffort ? `Default (${forModel.defaultEffort})` : 'Default' },
            ...(forModel?.efforts ?? []).map(i => ({ value: i.effort, label: effortLabelOf(i.effort, i.label), ...(i.description ? { hint: i.description } : {}) }))]} />
      </Step>
      {loading && <p role="status" className="studio-muted">Asking the machine what it offers…</p>}
      {config.options.phase === 'error' && <p role="alert" className="action-card__error">{config.options.error ?? 'Could not load the choices.'}</p>}
      {config.saveError && <p role="alert" className="action-card__error">{config.saveError}</p>}
      <div className="hubphone__row modelchooser__foot">
        <button type="submit" className="btn btn--solid" disabled={!editable || !ready || config.saving}>{config.saving ? 'Saving…' : 'Save'}</button>
      </div>
    </form>
  )
}
