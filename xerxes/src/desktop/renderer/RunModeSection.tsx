// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useEffect, useState, type ReactElement } from 'react'
import { Icon, type IconName } from './Icon.js'
import { SelectField } from './SelectField.js'
import { gigabytes, localMachineLabel, memoryGigabytes, runModeChoices } from './runModeView.js'
import { store, type Snapshot } from './store.js'
import type { RunModeName } from './types.js'

const MODE_ICONS: Record<RunModeName, IconName> = { private: 'shield', hybrid: 'spark', cloud: 'cloud' }
type CloudOpt = { value: string; label: string; detail?: string }

const CloudPanel = (p: { heading: string; subtitle: string; id: string; field: string; listLabel: string; value: string; placeholder: string; busy: boolean; options: readonly CloudOpt[]; onSelect: (n: string) => void; note?: string }): ReactElement =>
  <div className="localpanel">
    <div className="localpanel__head"><Icon name="cloud" size={15} /><strong>{p.heading}</strong><span className="row__s">{p.subtitle}</span></div>
    {p.options.length === 0 ? <p className="row__s">Add a provider below: an API key or a sign-in.</p> : <div className="field"><span id={p.id} className="tiercard__label">{p.field}</span><SelectField ariaLabelledBy={p.id} listLabel={p.listLabel} value={p.value} placeholder={p.placeholder} disabled={p.busy} options={p.options} onChange={p.onSelect} /></div>}
    {p.note && <p className="row__s">{p.note}</p>}
  </div>

export function RunModeSection({ snap }: { snap: Snapshot }): ReactElement | null {
  const [pending, setPending] = useState<RunModeName | null>(null), [lead, setLead] = useState(''), view = snap.runMode
  useEffect(() => { if (pending !== null && view?.mode === pending) setPending(null) }, [pending, view?.mode])
  if (!view && !snap.runModeError) return null
  const shown = pending ?? view?.mode ?? null, busy = snap.runModeSaving || snap.turnActive, machine = localMachineLabel()
  const cloudOptions: CloudOpt[] = snap.providers.filter(p => p.local === false).map(p => ({ value: p.name, label: p.label, ...(p.model ? { detail: p.model } : {}) }))
  const local = snap.localSetup ?? { status: null, job: null, error: '', loading: false }, { status, job } = local, settingUp = job?.state === 'running'
  const choose = async (mode: RunModeName): Promise<void> => {
    if (mode === view?.mode && !view.restartPending) { setPending(null); return }
    const r = await store.setRunMode(mode)
    setPending(r.ok ? null : r.code === 'needs_local_setup' || r.code === 'needs_cloud_profile' ? mode : null)
    if (r.code === 'needs_local_setup') void store.loadLocalSetup()
  }
  const applyCloud = (mode: 'hybrid' | 'cloud', name: string): void => {
    if (!name) return
    if (mode === 'hybrid') setLead(name)
    void store.setRunMode(mode, { workerProfile: name }).then(r => { if (r.ok) setPending(null) })
  }
  const facts = status ? [
    ['Model', status.model.label ?? status.model.id ?? 'None fits'],
    ['Engine', status.engine.found ? `${status.engine.label}${status.engine.version ? ` ${status.engine.version}` : ''}` : 'Not installed'],
    ['Window', status.server.contextLength ? `${status.server.contextLength.toLocaleString()} tokens` : status.server.running ? 'Unknown' : 'Sized when it starts'],
    ['Memory', status.memoryBytes ? memoryGigabytes(status.memoryBytes) : 'Unknown'],
  ] as const : null

  return <section className="runmode" aria-label="How Xerxes runs new tasks">
    <h3 className="row__t">How Xerxes runs new tasks</h3>
    <div className="modecards" role="radiogroup" aria-label="Mode">{runModeChoices(machine).map(c => (
      <button key={c.mode} type="button" role="radio" aria-checked={shown === c.mode} className={`modecard${shown === c.mode ? ' is-current' : ''}`} disabled={busy} onClick={() => void choose(c.mode)}>
        <span className="modecard__head"><Icon name={MODE_ICONS[c.mode]} size={15} /><span className="modecard__name">{c.label}</span>{c.mode === 'hybrid' && !view?.mode && <span className="provcard__badge provcard__badge--quiet">Recommended</span>}{view?.mode === c.mode && <span className="provcard__badge provcard__badge--accent">In use</span>}</span>
        <span className="modecard__summary">{c.summary}</span><span className="modecard__boundary">{c.boundary}</span>
      </button>
    ))}</div>
    {view?.mode === null && !pending && <p className="row__s">{view.worker ? 'Your current settings match none of these modes. Choose one to apply it.' : 'Nothing runs until you choose a mode.'}</p>}
    {view && view.lockedBy.length > 0 && <p className="row__s">{view.lockedBy.join(' and ')} {view.lockedBy.length === 1 ? 'is' : 'are'} set in the environment and override{view.lockedBy.length === 1 ? 's' : ''} this choice.</p>}
    {view?.restartPending && snap.runtimeUpdate === undefined && <div className="runmode__notice" role="status"><span>Saved. The runtime applies it after a restart.</span><button type="button" className="btn" disabled={snap.turnActive} onClick={() => void store.restartDaemon(false, false, 'mode')}>Restart now</button></div>}
    {snap.runModeError && <p role="alert" className="studio-error">{snap.runModeError}</p>}
    {(shown === 'private' || shown === 'hybrid') && <div className="localpanel">
      <div className="localpanel__head"><Icon name="laptop" size={15} /><strong>On {machine}</strong><span className="row__s">{shown === 'hybrid' ? 'does the file work' : 'does the work'}</span>{status?.server.running ? <span className="provcard__badge provcard__badge--accent">Running</span> : status ? <span className="provcard__badge provcard__badge--quiet">Stopped</span> : null}</div>
      {status === null && !local.error && <p className="row__s" role="status">Checking {machine}…</p>}
      {local.error && <p role="alert" className="studio-error">{local.error}</p>}
      {facts && <dl className="localpanel__facts">{facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>}
      {settingUp && <div className="localpanel__progress" role="status"><div className="progressbar" role="progressbar" aria-label="Local model setup progress" aria-valuemin={0} aria-valuemax={100} {...(job.percent !== null ? { 'aria-valuenow': job.percent } : {})}><span style={{ width: `${job.percent ?? 0}%` }} /></div><span className="row__s">{job.step}</span><button type="button" className="btn" onClick={() => store.cancelLocalSetup()}>Cancel setup</button></div>}
      {job?.state === 'failed' && <p role="alert" className="studio-error">{job.error ?? 'Setup failed.'}</p>}
      {job?.state === 'cancelled' && <p role="status" className="row__s">Setup cancelled. A partial download is kept and resumes next time.</p>}
      {status?.blocker && !settingUp && <div className="runmode__notice"><span>{status.blocker}</span><button type="button" className="btn" onClick={() => void store.loadLocalSetup()}>Check again</button></div>}
      {status && !status.blocker && !settingUp && !(status.server.running && view?.mode === shown) && <div className="localpanel__actions"><button type="button" className="btn btn--solid" disabled={busy} onClick={() => void store.startLocalSetup(shown, shown === 'hybrid' ? lead : undefined)}>{status.model.downloaded ? `Start local model and use ${shown === 'private' ? 'Private' : 'Hybrid'}` : `Download${status.model.bytes ? ` ${gigabytes(status.model.bytes)}` : ''} and set up local model`}</button>{!status.model.downloaded && <span className="row__s">Downloaded from Hugging Face and verified by SHA-256. Runs locally on {machine}.</span>}</div>}
    </div>}
    {shown === 'hybrid' && <CloudPanel heading="Cloud lead" subtitle="plans, splits the work and checks it; cannot read your files" id="runmode-hybrid-lead" field="Lead" listLabel="Cloud lead provider" value={view?.mode === 'hybrid' ? view.worker?.profile ?? '' : lead} placeholder="Choose the cloud model that leads" busy={busy} options={cloudOptions} onSelect={n => applyCloud('hybrid', n)} note="Light and balanced agents run on the local model and answer directly; smart agents run on the lead. Change this under Agent intelligence." />}
    {shown === 'cloud' && <CloudPanel heading="Cloud provider" subtitle="does the work" id="runmode-cloud-provider" field="Provider" listLabel="Cloud provider" value={view?.mode === 'cloud' ? view.worker?.profile ?? '' : ''} placeholder="Choose a provider" busy={busy} options={cloudOptions} onSelect={n => applyCloud('cloud', n)} />}
  </section>
}
