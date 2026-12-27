// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState, type ReactElement } from 'react'

import { useShowsAgentChoices } from './agentChoices.js'
import { Icon, type IconName } from './Icon.js'
import { SelectField } from './SelectField.js'
import { setupProblem } from './modeChoice.js'
import { gigabytes, localMachineLabel, memoryGigabytes, runModeChoices } from './runModeView.js'
import { store, type Snapshot } from './store.js'
import { modelChipName } from './T3ModelPicker.js'
import type { HybridLeadName, RunModeName } from './types.js'

const MODE_ICONS: Record<RunModeName, IconName> = { private: 'shield', hybrid: 'spark', cloud: 'cloud' }

/**
 * How new tasks run: Local (a local model on this computer, nothing leaves),
 * Hybrid or Cloud. Hybrid has a lead: a cloud model (the default), which works
 * while the local model handles the private folders here, or the local model,
 * which asks a cloud advisor only through the escalation card. Below the
 * choice, what the chosen mode needs: the local model set up on this
 * computer, and the cloud model that advises, leads or does the work. The
 * provider profiles stay listed beneath.
 */
export function RunModeSection({ snap, advancedOnly = false }: { snap: Snapshot; /** Only who leads Hybrid and its privacy, for a screen that has its own mode and model choice. */ advancedOnly?: boolean }): ReactElement | null {
  /** A mode the person picked that still needs a step (setup, or a cloud provider) before it applies. */
  const [pending, setPending] = useState<RunModeName | null>(null)
  /** Hybrid's cloud model picked before the local model was set up; setup applies it with the mode. */
  const [cloudPick, setCloudPick] = useState('')
  /** Who leads Hybrid while it is not yet in use; once it is, the runtime's answer is shown. */
  const [leadPick, setLeadPick] = useState<HybridLeadName>('cloud')
  const view = snap.runMode, agents = useShowsAgentChoices() || !advancedOnly
  // Once the mode it waited for is in use (setup finished, a provider chosen), nothing is pending.
  useEffect(() => { if (pending !== null && view?.mode === pending) setPending(null) }, [pending, view?.mode])
  // Hybrid's cloud model as the runtime has it: the advisor when the local model leads, else the lead.
  const hybridInUse = view?.mode === 'hybrid'
  const cloudInUse = hybridInUse ? (view.lead === 'local' ? view.advisor?.profile : view.worker?.profile) ?? '' : cloudPick
  // Its catalog names the model ("Opus 5.5" for Claude Code's default), even while it is not the main profile.
  useEffect(() => { if (cloudInUse) store.loadProviderModels(cloudInUse) }, [cloudInUse])
  // A runtime without run modes (or a snapshot from before them) shows nothing here.
  if ((!view && !snap.runModeError) || (advancedOnly && view?.mode !== 'hybrid')) return null
  const shown = pending ?? view?.mode ?? null
  const busy = snap.runModeSaving || snap.turnActive
  const cloudProfiles = snap.providers.filter(provider => provider.local === false)
  const local = snap.localSetup ?? { status: null, job: null, then: null, last: null, error: '', loading: false }
  const job = local.job
  const settingUp = job?.state === 'running'
  const machine = localMachineLabel()
  const choices = runModeChoices(machine)
  const lead: HybridLeadName = hybridInUse ? view.lead ?? 'cloud' : leadPick
  const localModelName = local.status?.model.label ?? local.status?.model.id ?? 'The local model'
  const cloudProfile = cloudProfiles.find(profile => profile.name === cloudInUse)
  const cloudModelId = (hybridInUse ? (view.lead === 'local' ? view.advisor?.model : view.worker?.model) : undefined) || cloudProfile?.model || ''
  const cloudModelName = cloudModelId ? modelChipName(cloudModelId, snap.providerModels[cloudInUse] ?? snap.models) : ''
  const cloudLine = cloudProfile ? [cloudModelName, cloudProfile.label].filter(Boolean).filter((part, index, all) => all.indexOf(part) === index).join(' · ') : 'Choose a cloud model below'
  const privacy = view?.privacy ?? { askScope: 'request', cloudResults: 'summary', allFiles: false, askSensitive: true }, allFiles = privacy.allFiles
  const choosePrivacy = (next: Partial<NonNullable<typeof view>['privacy']>): void => {
    if (hybridInUse) void store.setRunMode('hybrid', { lead, privacy: next })
  }

  const choose = async (mode: RunModeName): Promise<void> => {
    if (mode === view?.mode && !view.restartPending) { setPending(null); return }
    const result = await store.setRunMode(mode, mode === 'hybrid' ? { lead } : {})
    setPending(result.ok ? null : result.code === 'needs_local_setup' || result.code === 'needs_cloud_profile' ? mode : null)
    if (result.code === 'needs_local_setup') void store.loadLocalSetup()
  }

  const chooseLead = (next: HybridLeadName): void => {
    setLeadPick(next)
    // In use: switch now, keeping the same cloud model. Not yet: it applies with the mode.
    if (hybridInUse && next !== view.lead) void store.setRunMode('hybrid', { lead: next })
  }

  return (
    <section className="runmode" aria-label="How Xerxes runs new tasks">
      {!advancedOnly && <h3 className="row__t">How Xerxes runs new tasks</h3>}
      {!advancedOnly && <div className="modecards" role="radiogroup" aria-label="Mode">
        {choices.map(choice => {
          const current = view?.mode === choice.mode
          return (
            <button
              key={choice.mode}
              type="button"
              role="radio"
              aria-checked={shown === choice.mode}
              className={`modecard${shown === choice.mode ? ' is-current' : ''}`}
              disabled={busy}
              onClick={() => void choose(choice.mode)}
            >
              <span className="modecard__head">
                <Icon name={MODE_ICONS[choice.mode]} size={15} />
                <span className="modecard__name">{choice.label}</span>
                {choice.mode === 'cloud' && !view?.mode && <span className="provcard__badge provcard__badge--quiet">Recommended</span>}
                {current && <span className="provcard__badge provcard__badge--accent">In use</span>}
              </span>
              <span className="modecard__summary">{choice.summary}</span>
              <span className="modecard__boundary">{choice.boundary}</span>
            </button>
          )
        })}
      </div>}
      {!advancedOnly && view?.mode === null && !pending && <p className="row__s">{view.worker ? 'Your current settings match none of these modes. Choose one to apply it.' : 'Nothing runs until you choose a mode.'}</p>}
      {view && view.lockedBy.length > 0 && (
        <p className="row__s">{view.lockedBy.join(' and ')} {view.lockedBy.length === 1 ? 'is' : 'are'} set in the environment and override{view.lockedBy.length === 1 ? 's' : ''} this choice.</p>
      )}
      {view?.restartPending && snap.runtimeUpdate === undefined && (
        <div className="runmode__notice" role="status">
          <span>Saved. Xerxes switches when no work is running.</span>
          <button type="button" className="btn" disabled={snap.turnActive} onClick={() => void store.restartDaemon(false, false, 'mode')}>Switch now</button>
        </div>
      )}
      {snap.runModeError && <p role="alert" className="studio-error">{snap.runModeError}</p>}

      {shown === 'hybrid' && (
        <div className="runmode__lead">
          <h4 id="runmode-hybrid-who-leads" className="tiercard__label">Who leads</h4>
          <div className="modecards modecards--two" role="radiogroup" aria-labelledby="runmode-hybrid-who-leads">
            <button type="button" role="radio" aria-checked={lead === 'local'} className={`modecard${lead === 'local' ? ' is-current' : ''}`} disabled={busy} onClick={() => chooseLead('local')}>
              <span className="modecard__head">
                <Icon name="laptop" size={15} />
                <span className="modecard__name">Local model leads</span>
              </span>
              <span className="modecard__summary">{localModelName}, on {machine}</span>
              <span className="modecard__boundary">Asks the cloud model only when it is stuck, and only with your OK.</span>
            </button>
            <button type="button" role="radio" aria-checked={lead === 'cloud'} className={`modecard${lead === 'cloud' ? ' is-current' : ''}`} disabled={busy} onClick={() => chooseLead('cloud')}>
              <span className="modecard__head">
                <Icon name="cloud" size={15} />
                <span className="modecard__name">Cloud model leads</span>
                <span className="provcard__badge provcard__badge--quiet">Default</span>
              </span>
              <span className="modecard__summary">{cloudLine}</span>
              <span className="modecard__boundary">{allFiles ? 'Plans and checks; never reads your files. The local model does the file work.' : 'Does the work. The local model handles what you keep private.'}</span>
            </button>
          </div>
        </div>
      )}

      {!advancedOnly && (shown === 'private' || shown === 'hybrid') && (
        <div className="localpanel">
          <div className="localpanel__head">
            <Icon name="laptop" size={15} />
            <strong>Local model</strong>
            <span className="row__s">{`on ${machine}, ${shown === 'hybrid' && lead === 'cloud' ? allFiles ? 'does the file work' : 'handles what you keep private' : shown === 'hybrid' ? 'leads and does the work' : 'does the work'}`}</span>
            {local.status?.server.running
              ? <span className="provcard__badge provcard__badge--accent">Running</span>
              : local.status ? <span className="provcard__badge provcard__badge--quiet">Stopped</span> : null}
          </div>
          {local.status === null && !local.error && <p className="row__s" role="status">Checking {machine}…</p>}
          {local.error && <p role="alert" className="studio-error">{local.error}</p>}
          {local.status && (
            <dl className="localpanel__facts">
              <div><dt>Model</dt><dd>{local.status.model.label ?? local.status.model.id ?? 'None fits'}</dd></div>
              <div><dt>Engine</dt><dd>{local.status.engine.found ? `${local.status.engine.label}${local.status.engine.version ? ` ${local.status.engine.version}` : ''}` : 'Not installed'}</dd></div>
              <div><dt>Window</dt><dd>{local.status.server.contextLength ? `${local.status.server.contextLength.toLocaleString()} tokens` : local.status.server.running ? 'Unknown' : 'Sized when it starts'}</dd></div>
              <div><dt>Memory</dt><dd>{local.status.memoryBytes ? memoryGigabytes(local.status.memoryBytes) : 'Unknown'}</dd></div>
            </dl>
          )}
          {settingUp && (
            <div className="localpanel__progress" role="status">
              <div className="progressbar" role="progressbar" aria-label="Local model setup progress" aria-valuemin={0} aria-valuemax={100} {...(job.percent !== null ? { 'aria-valuenow': job.percent } : {})}><span style={{ width: `${job.percent ?? 0}%` }} /></div>
              <span className="row__s">{job.step}</span>
              <button type="button" className="btn" onClick={() => store.cancelLocalSetup()}>Cancel setup</button>
            </div>
          )}
          {job?.state === 'failed' && <p role="alert" className="studio-error">{setupProblem(job).text}</p>}
          {job?.state === 'cancelled' && <p role="status" className="row__s">Setup cancelled. A partial download is kept and resumes next time.</p>}
          {local.status?.blocker && !settingUp && (
            <div className="runmode__notice">
              <span>{local.status.blocker}</span>
              <button type="button" className="btn" onClick={() => void store.loadLocalSetup()}>Check again</button>
            </div>
          )}
          {local.status && !local.status.blocker && !settingUp && !(local.status.server.running && view?.mode === shown) && (
            <div className="localpanel__actions">
              <button type="button" className="btn btn--solid" disabled={busy} onClick={() => void (shown === 'hybrid' ? store.startLocalSetup('hybrid', cloudPick || undefined, lead) : store.startLocalSetup(shown))}>
                {local.status.model.downloaded
                  ? `Start local model and use ${shown === 'private' ? 'Local' : 'Hybrid'}`
                  : `Download${local.status.model.bytes ? ` ${gigabytes(local.status.model.bytes)}` : ''} and set up local model`}
              </button>
              {!local.status.model.downloaded && <span className="row__s">Downloaded from Hugging Face and verified by SHA-256. Runs locally on {machine}.</span>}
            </div>
          )}
        </div>
      )}

      {!advancedOnly && shown === 'hybrid' && (
        <div className="localpanel">
          <div className="localpanel__head">
            <Icon name="cloud" size={15} />
            <strong>{lead === 'local' ? 'Cloud advisor' : 'Cloud lead'}</strong>
            <span className="row__s">{lead === 'local'
              ? 'answers when the local model asks and you allow it; sees only what the card shows'
              : allFiles ? 'plans, splits the work and checks it; cannot read your files' : 'does the work; cannot open the folders you keep private'}</span>
          </div>
          {cloudProfiles.length === 0
            ? <p className="row__s">Add a provider below: an API key or a sign-in.</p>
            : (
              <div className="field">
                <span id="runmode-hybrid-cloud" className="tiercard__label">{lead === 'local' ? 'Advisor' : 'Lead'}</span>
                <SelectField
                  ariaLabelledBy="runmode-hybrid-cloud"
                  listLabel={lead === 'local' ? 'Cloud advisor provider' : 'Cloud lead provider'}
                  value={cloudInUse}
                  placeholder={lead === 'local' ? 'Choose the cloud model that advises' : 'Choose the cloud model that leads'}
                  disabled={busy}
                  options={cloudProfiles.map(profile => ({
                    value: profile.name,
                    label: profile.label,
                    ...(profile.model ? { detail: profile.model } : {}),
                  }))}
                  onChange={name => {
                    if (!name) return
                    setCloudPick(name)
                    void store.setRunMode('hybrid', { workerProfile: name, lead }).then(result => { if (result.ok) setPending(null) })
                  }}
                />
              </div>
            )}
          <p className="row__s">{lead === 'local'
            ? 'Every agent runs on the local model. Change this under Agent intelligence.'
            : !allFiles ? 'Light agents run on the local model, for what you keep private; the others run on the cloud model. Change this under Agent intelligence.'
            : 'Light and balanced agents run on the local model and answer directly; smart agents run on the lead. Change this under Agent intelligence.'}</p>
        </div>
      )}

      {shown === 'hybrid' && (
        <div className="localpanel runmode__privacy">
          <div className="localpanel__head">
            <Icon name="shield" size={15} />
            <strong>Privacy</strong>
            <span className="row__s">{lead === 'local' ? `your files stay on ${machine}` : allFiles ? 'the cloud lead never reads your files' : 'the cloud model cannot open the folders you keep private'}</span>
          </div>
          {lead === 'local' ? (
            <div className="field">
              <span id="runmode-privacy-ask" className="tiercard__label">Before asking the cloud</span>
              <div className="seg" role="radiogroup" aria-labelledby="runmode-privacy-ask">
                <button type="button" role="radio" aria-checked={privacy.askScope === 'request'} className={privacy.askScope === 'request' ? 'is-on' : ''} disabled={busy || !hybridInUse} onClick={() => choosePrivacy({ askScope: 'request' })}>Ask every time</button>
                <button type="button" role="radio" aria-checked={privacy.askScope === 'task'} className={privacy.askScope === 'task' ? 'is-on' : ''} disabled={busy || !hybridInUse} onClick={() => choosePrivacy({ askScope: 'task' })}>Ask once per task</button>
              </div>
              <p className="row__s">A card shows what would be sent before anything leaves. Once per task, your first yes covers the rest of that task.</p>
            </div>
          ) : (
            <div className="field">
              <span id="runmode-privacy-results" className="tiercard__label">{allFiles ? 'What the lead gets from the local model' : 'What the cloud model learns about what you keep private'}</span>
              <div className="seg" role="radiogroup" aria-labelledby="runmode-privacy-results">
                <button type="button" role="radio" aria-checked={privacy.cloudResults === 'summary'} className={privacy.cloudResults === 'summary' ? 'is-on' : ''} disabled={busy || !hybridInUse} onClick={() => choosePrivacy({ cloudResults: 'summary' })}>Short summaries</button>
                <button type="button" role="radio" aria-checked={privacy.cloudResults === 'withhold'} className={privacy.cloudResults === 'withhold' ? 'is-on' : ''} disabled={busy || !hybridInUse} onClick={() => choosePrivacy({ cloudResults: 'withhold' })}>Only that it finished</button>
              </div>
              <p className="row__s">{privacy.cloudResults === 'summary'
                ? 'The files stay here. The local model’s short answers go to it, facts from the files included: about 3 KB each at most. Every reply shows what was sent.'
                : 'It learns only that the local work finished, so it cannot check the result itself.'}</p>
            </div>
          )}
          {agents && <p className="row__s">External agents (Claude Code, Codex, Antigravity) run outside Xerxes and send your files to their own provider, so Hybrid does not start them.</p>}
        </div>
      )}

      {!advancedOnly && shown === 'cloud' && (
        <div className="localpanel">
          <div className="localpanel__head"><Icon name="cloud" size={15} /><strong>Cloud provider</strong><span className="row__s">does the work</span></div>
          {cloudProfiles.length === 0
            ? <p className="row__s">Add a provider below: an API key or a sign-in.</p>
            : (
              <div className="field">
                <span id="runmode-cloud-provider" className="tiercard__label">Provider</span>
                <SelectField
                  ariaLabelledBy="runmode-cloud-provider"
                  listLabel="Cloud provider"
                  value={view?.mode === 'cloud' ? view.worker?.profile ?? '' : ''}
                  placeholder="Choose a provider"
                  disabled={busy}
                  options={cloudProfiles.map(profile => ({
                    value: profile.name,
                    label: profile.label,
                    ...(profile.model ? { detail: profile.model } : {}),
                  }))}
                  onChange={name => {
                    if (name) void store.setRunMode('cloud', { workerProfile: name }).then(result => { if (result.ok) setPending(null) })
                  }}
                />
              </div>
            )}
        </div>
      )}
    </section>
  )
}
