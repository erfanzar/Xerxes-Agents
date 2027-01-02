// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState, type ReactElement } from 'react'

import type { SupervisorChoice, SupervisorConfigStatus } from '../../client/hubTypes.js'
import { useHubState, useServices } from '../context.js'
import { healthLabel } from '../viewModel.js'
import { ErrorBanner, SelectField } from './Sheet.js'

export const READ_ONLY_NOTE = "Only the Hub owner can change Xerxes's model."
export const NO_MACHINE_NOTE = "No linked machine can run Xerxes's model yet. In the Xerxes desktop app, open Settings → Hub & phone and link a machine."

const STATUS_NOTE: Readonly<Partial<Record<SupervisorConfigStatus, string>>> = {
  machine_offline: "The machine that runs Xerxes's model is offline. Pick another machine or wait for it to come back.",
  invalid: "The saved model choice no longer works. Choose again.",
}

function ReadOnlyChoice({ config, status, message }: { config: SupervisorChoice | undefined; status: string; message: string | undefined }): ReactElement {
  if (config === undefined) return <p>Xerxes has no model yet. The Hub owner chooses one from this screen.</p>
  const note = message ?? STATUS_NOTE[status as SupervisorConfigStatus]
  return (
    <>
      <dl className="model-summary">
        <div><dt>Machine</dt><dd>{config.machineLabel}</dd></div>
        <div><dt>Provider profile</dt><dd>{config.profile}</dd></div>
        <div><dt>Model</dt><dd>{config.model}</dd></div>
        <div><dt>Thinking effort</dt><dd>{config.effort ?? 'Default'}</dd></div>
      </dl>
      {note === undefined ? null : <p role="status" className="block-meta">{note}</p>}
      <p className="block-meta">{READ_ONLY_NOTE}</p>
    </>
  )
}

function ModelEditor({ onSaved }: { onSaved: (() => void) | undefined }): ReactElement {
  const { machines, supervisorConfig: sc, connection } = useHubState()
  const { controller } = useServices()
  const live = connection.state === 'live', candidates = machines.list.filter(m => m.modelsSupported)
  const { config: current, options: { options: loaded } } = sc
  const [machineId, setMachineId] = useState(() => current?.machineId ?? loaded?.machineId ?? '')
  const [profile, setProfile] = useState(() => current?.profile ?? loaded?.profile ?? '')
  const [model, setModel] = useState(() => current?.model ?? loaded?.model ?? '')
  const [effort, setEffort] = useState(() => current?.effort ?? '')

  useEffect(() => { if (live && machines.phase === 'idle') void controller.machinesList() }, [controller, live, machines.phase])
  useEffect(() => {
    if (machineId !== '') return
    const first = candidates.find(m => m.health === 'online') ?? candidates[0]
    if (first !== undefined) setMachineId(first.id)
  }, [machineId, candidates])

  const offered = loaded?.machineId === machineId ? loaded : undefined
  useEffect(() => {
    if (!live || machineId === '' || offered !== undefined || sc.options.phase === 'loading' || sc.options.phase === 'error') return
    void controller.supervisorConfigOptions({ machineId, ...(profile === '' ? {} : { profile }), ...(model === '' ? {} : { model }) })
    // eslint-disable-next-line react-hooks/exhaustive-deps -- profile/model only seed the first question
  }, [controller, live, machineId, offered, sc.options.phase])

  const profiles = offered?.profiles ?? [], efforts = offered?.efforts ?? [], loading = sc.options.phase === 'loading'
  const profileValue = profiles.some(i => i.name === profile) ? profile : offered?.profile ?? ''
  const modelValue = (offered?.models.some(i => i.id === model) ?? false) ? model : offered?.model ?? ''
  const effortValue = efforts.some(i => i.effort === effort) ? effort : ''

  const pick = (next: { machine?: string; profile?: string; model?: string }): void => {
    const nextMachine = next.machine ?? machineId, nextProfile = next.profile ?? profileValue
    setEffort('')
    if (next.machine !== undefined) { setMachineId(next.machine); setProfile(''); setModel('') }
    else if (next.profile !== undefined) { setProfile(next.profile); setModel('') }
    else if (next.model !== undefined) setModel(next.model)
    if (nextMachine !== '') void controller.supervisorConfigOptions({ machineId: nextMachine, ...(next.machine !== undefined || nextProfile === '' ? {} : { profile: nextProfile }), ...(next.model === undefined ? {} : { model: next.model }) })
  }

  const canSave = live && !sc.saving && !loading && machineId !== '' && profileValue !== '' && modelValue !== ''
  const save = async (): Promise<void> => {
    if (canSave && await controller.supervisorConfigSet({ machineId, profile: profileValue, model: modelValue, effort: effortValue === '' ? null : effortValue })) onSaved?.()
  }

  if (machines.phase === 'error' && candidates.length === 0) return <ErrorBanner message={`Could not load the machines: ${machines.error ?? 'unknown error'}`} disabled={!live} onRetry={() => { void controller.machinesList() }} />
  if (machines.phase === 'ready' && candidates.length === 0 && current === undefined) return <p>{NO_MACHINE_NOTE}</p>

  const note = sc.message ?? STATUS_NOTE[sc.status as SupervisorConfigStatus]
  return (
    <form className="model-form" aria-label="Xerxes model" aria-busy={loading} onSubmit={e => { e.preventDefault(); void save() }}>
      {note === undefined || sc.status === 'unconfigured' ? null : <p role="status" className="block-meta">{note}</p>}
      <SelectField label="Machine" value={machineId} onChange={v => pick({ machine: v })}>
        {machineId === '' ? <option value="">Choose a machine</option> : null}
        {machineId !== '' && !candidates.some(m => m.id === machineId) ? <option value={machineId}>{current?.machineLabel ?? machineId}</option> : null}
        {candidates.map(m => <option key={m.id} value={m.id}>{m.label}{m.health === 'online' ? '' : ` (${healthLabel(m.health)})`}</option>)}
      </SelectField>
      <SelectField label="Provider profile" value={profileValue} disabled={offered === undefined} onChange={v => pick({ profile: v })}>
        {profileValue === '' ? <option value="">{loading ? 'Loading…' : 'Choose a provider profile'}</option> : null}
        {profiles.map(i => <option key={i.name} value={i.name}>{i.label}{i.provider !== '' && i.provider !== i.label ? ` · ${i.provider}` : ''}</option>)}
      </SelectField>
      <SelectField label="Model" value={modelValue} disabled={offered === undefined || profileValue === ''} onChange={v => pick({ model: v })}>
        {modelValue === '' ? <option value="">{loading ? 'Loading…' : 'Choose a model'}</option> : null}
        {offered?.models.map(i => <option key={i.id} value={i.id}>{i.label}</option>)}
      </SelectField>
      <SelectField label="Thinking effort" value={effortValue} disabled={offered === undefined || modelValue === ''} onChange={setEffort} note={efforts.find(i => i.effort === effortValue)?.description}>
        <option value="">{offered?.defaultEffort ? `Default (${offered.defaultEffort})` : 'Default'}</option>
        {efforts.map(i => <option key={i.effort} value={i.effort}>{i.effort}</option>)}
      </SelectField>
      {sc.options.phase === 'error' ? <ErrorBanner message={`Could not load the choices: ${sc.options.error ?? 'unknown error'}`} onRetry={() => { if (machineId !== '') void controller.supervisorConfigOptions({ machineId }) }} /> : null}
      {sc.saveError === undefined ? null : <p role="alert" className="field-error">{sc.saveError}</p>}
      {live ? null : <p className="block-meta">Saving needs a live connection.</p>}
      {live && !loading && sc.options.phase !== 'error' && (machineId === '' || profileValue === '' || modelValue === '') ? <p className="hint">Choose a machine, a provider and a model to save.</p> : null}
      <div className="actions"><button type="submit" className="btn btn-primary" disabled={!canSave}>{sc.saving ? 'Saving…' : 'Save'}</button></div>
    </form>
  )
}

export function ModelChooser({ onSaved }: { onSaved?: () => void }): ReactElement {
  const { controller } = useServices()
  const { supervisorConfig: sc } = useHubState()
  if (sc.phase === 'error' && sc.status === 'unknown') return <ErrorBanner message={`Could not read Xerxes's model: ${sc.error ?? 'unknown error'}`} onRetry={() => { void controller.supervisorConfigGet() }} />
  if (sc.status === 'unknown' && sc.phase !== 'ready') return <p role="status" aria-busy="true">Loading…</p>
  return sc.canEdit ? <ModelEditor onSaved={onSaved} /> : <ReadOnlyChoice config={sc.config} status={sc.status} message={sc.message} />
}
