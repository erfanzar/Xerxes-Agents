// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useState, type ReactElement } from 'react'

import type { SupervisorConfigInput, SupervisorOptionsInput } from '../../client/hubController.js'
import type { MachinesState, SupervisorConfigState } from '../../client/hubStore.js'
import { XerxesLogoMark } from './BrandMark.js'
import { healthText } from './HubPhonePanel.js'
import { localMachineLabel } from './runModeView.js'
import { ChipChoice, ListChoice } from './XChoice.js'

/**
 * Which model XERXES the supervisor runs on: machine, then provider profile,
 * then model, then thinking effort. Each list is filled by the Hub from the
 * chosen machine's own provider profiles; no key or base URL is ever shown.
 * Only the Hub owner can save; everyone else sees the current choice.
 */

export interface ModelChooserProps {
  readonly machines: MachinesState
  readonly config: SupervisorConfigState
  readonly onOptions: (input: SupervisorOptionsInput) => void
  readonly onSave: (input: SupervisorConfigInput) => Promise<boolean>
  /** Called once when the chooser appears, to refresh machines and the saved choice. */
  readonly onOpen?: () => void
  /** Absent while XERXES has no model yet: there is nothing to go back to. */
  readonly onClose?: () => void
  /** Inside the XERXES controls dialog: the dialog has the title and Close. */
  readonly embedded?: boolean
}

function effortLabelOf(effort: string, label?: string): string {
  if (label && label.trim()) return label.trim()
  const key = effort.trim().toLowerCase()
  if (key === 'xhigh') return 'Extra high'
  if (key === 'none' || key === 'off') return 'Off'
  return key ? `${key[0]!.toUpperCase()}${key.slice(1)}` : effort
}

export function ModelChooser({ machines, config, onOptions, onSave, onOpen, onClose, embedded }: ModelChooserProps): ReactElement {
  const only = machines.list.length === 1 ? machines.list[0]!.id : ''
  const machineLabelId = useId()
  const profileLabelId = useId()
  const modelLabelId = useId()
  const effortLabelId = useId()
  const [machineId, setMachineId] = useState(config.config?.machineId ?? only)
  const [profile, setProfile] = useState(config.config?.profile ?? '')
  const [model, setModel] = useState(config.config?.model ?? '')
  const [effort, setEffort] = useState(config.config?.effort ?? '')
  const editable = config.canEdit

  useEffect(() => { onOpen?.() }, [])
  // A single machine needs no choosing; it may arrive after the chooser opens.
  useEffect(() => { if (machineId === '' && only !== '') setMachineId(only) }, [machineId, only])
  useEffect(() => {
    if (machineId === '') return
    onOptions({ machineId, ...(profile === '' ? {} : { profile }), ...(model === '' ? {} : { model }) })
  }, [machineId])

  const options = config.options.options
  const forMachine = options !== undefined && options.machineId === machineId ? options : undefined
  const forProfile = forMachine !== undefined && forMachine.profile !== undefined && forMachine.profile === profile ? forMachine : undefined
  const forModel = forProfile !== undefined && forProfile.model !== undefined && forProfile.model === model ? forProfile : undefined
  useEffect(() => {
    if (forMachine?.profile !== undefined && profile === '') setProfile(forMachine.profile)
  }, [forMachine, profile])
  useEffect(() => {
    if (forProfile?.model !== undefined && model === '') setModel(forProfile.model)
  }, [forProfile, model])

  const loading = config.options.phase === 'loading'
  const ready = machineId !== '' && profile !== '' && model !== ''

  const chooseMachine = (id: string): void => {
    setMachineId(id)
    setProfile('')
    setModel('')
    setEffort('')
  }
  const chooseProfile = (name: string): void => {
    setProfile(name)
    setModel('')
    setEffort('')
    if (name !== '') onOptions({ machineId, profile: name })
  }
  const chooseModel = (id: string): void => {
    setModel(id)
    setEffort('')
    if (id !== '') onOptions({ machineId, profile, model: id })
  }
  const save = async (): Promise<void> => {
    if (!ready || !editable) return
    if (await onSave({ machineId, profile, model, effort: effort === '' ? null : effort })) onClose?.()
  }

  const sortedMachines = [...machines.list].sort((a, b) => {
    const rank = (m: (typeof machines.list)[number]): number => {
      if (m.id === machineId) return 0
      if (m.modelsSupported && m.health === 'online') return 1
      if (m.modelsSupported) return 2
      return 3
    }
    return rank(a) - rank(b)
  })

  const machineHint = (machine: (typeof machines.list)[number]): string => {
    if (machine.health === 'online') return machine.modelsSupported ? '' : 'No models'
    return healthText(machine.health)
  }

  return (
    <form className={`modelchooser${embedded === true ? ' modelchooser--embedded' : ''}`} aria-label="XERXES model" aria-busy={loading} onSubmit={event => { event.preventDefault(); void save() }}>
      {embedded === true ? null : (
        <div className="modelchooser__head">
          <div className="modelchooser__title-row">
            <XerxesLogoMark size={20} className="modelchooser__logo" decorative />
            <strong>XERXES model</strong>
            {onClose ? <button type="button" className="btn" onClick={onClose}>Close</button> : null}
          </div>
          {config.status === 'unconfigured' ? <p className="studio-muted">XERXES has no model yet. Choose a machine, provider profile, and model.</p> : null}
        </div>
      )}
      {embedded === true && config.status === 'unconfigured' ? <p className="studio-muted">XERXES has no model yet. Choose a machine, provider profile, and model.</p> : null}
      {!editable ? <p role="status" className="studio-muted">Only the Hub owner can change XERXES&apos;s model. This is what it uses now.</p> : null}
      {machines.error ? <p role="alert" className="action-card__error">{machines.error}</p> : null}
      {machines.phase === 'ready' && machines.list.length === 0 ? <p role="status" className="notice">No machine is linked to this Hub yet. Use “Link {localMachineLabel()}” in Settings → Hub &amp; phone.</p> : null}

      <div className="xfield modelchooser__step" data-done={machineId !== '' ? '' : undefined}>
        <div className="modelchooser__step-head">
          <span className="modelchooser__step-num" aria-hidden="true">1</span>
          <span id={machineLabelId} className="xfield__label">Machine</span>
        </div>
        <ListChoice
          label="Machine"
          ariaLabelledBy={machineLabelId}
          value={machineId}
          options={sortedMachines.map(machine => ({
            value: machine.id,
            label: machine.label,
            hint: machineHint(machine),
            disabled: !machine.modelsSupported && machine.id !== machineId,
          }))}
          disabled={!editable}
          empty="No machine is linked yet."
          onChange={chooseMachine}
        />
      </div>

      <div className="xfield modelchooser__step" data-locked={machineId === '' ? '' : undefined} data-done={profile !== '' ? '' : undefined}>
        <div className="modelchooser__step-head">
          <span className="modelchooser__step-num" aria-hidden="true">2</span>
          <span id={profileLabelId} className="xfield__label">Provider profile</span>
          {machineId === '' ? <span className="modelchooser__step-hint">Choose a machine first</span> : null}
        </div>
        {machineId === '' ? null : (
          <ListChoice
            label="Provider profile"
            ariaLabelledBy={profileLabelId}
            value={profile}
            options={(forMachine?.profiles ?? []).map(item => ({ value: item.name, label: item.label, hint: item.provider }))}
            disabled={!editable || machineId === ''}
            empty={loading ? 'Asking the machine…' : config.options.phase === 'error' ? 'Could not load profiles from this machine.' : 'This machine has no provider profile.'}
            onChange={chooseProfile}
          />
        )}
      </div>

      <div className="xfield modelchooser__step" data-locked={profile === '' ? '' : undefined} data-done={model !== '' ? '' : undefined}>
        <div className="modelchooser__step-head">
          <span className="modelchooser__step-num" aria-hidden="true">3</span>
          <span id={modelLabelId} className="xfield__label">Model</span>
          {profile === '' ? <span className="modelchooser__step-hint">Choose a profile first</span> : null}
        </div>
        {profile === '' ? null : (
          <ListChoice
            label="Model"
            ariaLabelledBy={modelLabelId}
            value={model}
            options={(forProfile?.models ?? []).map(item => ({ value: item.id, label: item.label === '' ? item.id : item.label, hint: item.label === '' || item.label === item.id ? '' : item.id }))}
            disabled={!editable || profile === ''}
            empty={loading ? 'Asking the machine…' : config.options.phase === 'error' ? 'Could not load models from this machine.' : 'This profile lists no models.'}
            onChange={chooseModel}
          />
        )}
      </div>

      <div className="xfield modelchooser__step" data-locked={model === '' ? '' : undefined}>
        <div className="modelchooser__step-head">
          <span className="modelchooser__step-num" aria-hidden="true">4</span>
          <span id={effortLabelId} className="xfield__label">Thinking effort</span>
          {model === '' ? <span className="modelchooser__step-hint">Choose a model first</span> : null}
        </div>
        {model === '' ? null : (
          <ChipChoice
            label="Thinking effort"
            ariaLabelledBy={effortLabelId}
            value={effort}
            options={[
              { value: '', label: forModel?.defaultEffort ? `Default (${forModel.defaultEffort})` : 'Default' },
              ...(forModel?.efforts ?? []).map(item => ({ value: item.effort, label: effortLabelOf(item.effort, item.label), ...(item.description ? { hint: item.description } : {}) })),
            ]}
            disabled={!editable}
            onChange={setEffort}
          />
        )}
      </div>

      {loading ? <p role="status" className="studio-muted">Asking the machine what it offers…</p> : null}
      {config.options.phase === 'error' ? <p role="alert" className="action-card__error">{config.options.error ?? 'Could not load the choices.'}</p> : null}
      {config.saveError ? <p role="alert" className="action-card__error">{config.saveError}</p> : null}
      <div className="hubphone__row modelchooser__foot">
        <button type="submit" className="btn btn--solid" disabled={!editable || !ready || config.saving}>{config.saving ? 'Saving…' : 'Save'}</button>
      </div>
    </form>
  )
}
