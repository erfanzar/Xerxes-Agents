// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Settings, Models: the same mode and model choice as the message box, then
 * the sources connected here. Everything finer (who leads Hybrid, privacy,
 * account limits, provider profiles, other agents) is under Advanced.
 */

import { useState, type ReactElement, type ReactNode } from 'react'

import { setShowsAgentChoices, useShowsAgentChoices } from './agentChoices.js'
import { ALL_SOURCES, sourceName, type SourceModels } from './modelSources.js'
import { MANAGED_LOCAL, runOnCloudModel, runOnOwnServer } from './modeChoice.js'
import { PickModel, useConnectedSources, type ChooserStep } from './PickModel.js'
import { SettingsFold } from './panelPrimitives.js'
import { RunModeSection } from './RunModeSection.js'
import { localMachineLabel } from './runModeView.js'
import { MenuBody } from './SimpleModelMenu.js'
import { canRemoveProviderProfile, store, type Snapshot } from './store.js'

export function ModelsSettings({ snap, profiles }: { readonly snap: Snapshot; readonly profiles: ReactNode }): ReactElement {
  const [connecting, setConnecting] = useState<ChooserStep | null>(null), [removing, setRemoving] = useState('')
  // In Local nothing goes out just because Settings is open: the sources are named, and asked for their models only on request.
  const isLocal = snap.runMode?.mode === 'private', connected = useConnectedSources(snap.connection === 'online', snap.storageScope ?? '', !isLocal || connecting !== null), agents = useShowsAgentChoices()
  // Someone's own server on this computer is a source too; the built-in local model is not, it belongs to the modes above.
  const ownServers = snap.providers.filter(p => p.local && p.name !== MANAGED_LOCAL).map(p => ({ name: p.name, label: p.label, provider: p.provider, active: false, local: true, models: [] }))
  const listed: readonly SourceModels[] = [...connected.sources.filter(s => !s.local), ...ownServers]
  const inUse = new Set([snap.runMode?.worker?.profile, snap.runMode?.advisor?.profile]), target = snap.runMode?.mode === 'hybrid' ? 'hybrid' as const : 'cloud' as const
  const replaceKey = (source: SourceModels): (() => void) | null => {
    const option = ALL_SOURCES.find(o => o.kind === 'key' && o.provider === source.provider)
    return option ? () => setConnecting({ at: 'connect', option }) : null
  }
  return (
    <div className="models-settings">
      <h2 className="modal__title">Models</h2>
      <section className="models-settings__card" aria-label="Mode and model"><MenuBody snap={snap} close={() => undefined} connected={connected} inSettings /></section>

      <h3 className="row__t settings-section">Connected sources</h3>
      {snap.providerError && <div role="alert" className="studio-error studio-error--row"><span>Xerxes could not read your saved sources. {snap.providerError}</span><button type="button" className="btn" onClick={() => { void store.loadProviders(); connected.reload() }}>Try again</button></div>}
      <div className="rowlist">
        {listed.map(source => {
          const row = snap.providers.find(p => p.name === source.name), key = replaceKey(source), removable = row && canRemoveProviderProfile(row) && !row.signsIn
          return (
            <div key={source.name} className="row models-settings__source">
              <div><div className="row__t">{sourceName(source)}</div><div className="row__s">{source.local ? `On ${localMachineLabel()}${inUse.has(source.name) ? ', in use' : ''}` : isLocal ? 'Not used while Xerxes is set to Local' : source.warning ? 'Xerxes could not get its models. Check your connection, or replace the key.' : inUse.has(source.name) ? 'In use' : source.provider === 'claude-code' || source.provider === 'openai-codex' ? 'Signed in' : 'Connected'}</div></div>
              <div className="models-settings__actions">
                {removing === source.name ? <>
                  <button type="button" className="btn btn--danger" disabled={snap.turnActive} onClick={() => { setRemoving(''); store.deleteProvider(source.name); connected.reload() }}>Remove</button>
                  <button type="button" className="btn" onClick={() => setRemoving('')}>Keep</button>
                </> : <>
                  {key && <button type="button" className="btn" disabled={snap.turnActive} onClick={key}>Replace key</button>}
                  {removable && !inUse.has(source.name) && <button type="button" className="btn" disabled={snap.turnActive} onClick={() => setRemoving(source.name)}>Remove</button>}
                </>}
              </div>
            </div>
          )
        })}
        {!listed.length && !snap.providerError && <div className="row"><div className="row__s" role="status">{connected.loading ? 'Checking your accounts…' : 'None yet. Connect an account, an API key or your own endpoint to use cloud models.'}</div></div>}
      </div>
      {connecting ? <section className="models-settings__card"><PickModel key={JSON.stringify(connecting)} featured={snap.featuredModels} sources={connected.sources} loading={connected.loading} providers={snap.providers} providerTypes={snap.providerTypes} busy={snap.runModeSaving}
        initialStep={connecting} onBack={() => { setConnecting(null); connected.reload() }} onConnected={() => { void store.loadProviders(); connected.reload() }}
        {...(isLocal ? { pickNote: 'Choosing a cloud model here switches Xerxes from Local to Cloud. A server on this computer keeps it in Local.' } : {})}
        onPick={pick => { void (snap.providers.find(p => p.name === pick.profile)?.local ? runOnOwnServer(pick) : runOnCloudModel(pick, target)).then(result => { if (result.ok) { setConnecting(null); connected.reload() } }) }} /></section>
        : <div className="settings-actions"><button type="button" className="btn" onClick={() => setConnecting({ at: 'sources' })}>Connect a source</button></div>}

      <SettingsFold title="Advanced" note="Who leads Hybrid, what may leave this computer, and agent controls">
        <RunModeSection snap={snap} advancedOnly />
        <label className="models-settings__toggle"><input type="checkbox" checked={agents} onChange={e => setShowsAgentChoices(e.currentTarget.checked)} />
          <span><strong>Show agent controls</strong><small>Run a chat with another agent, such as Claude Code, Codex or Antigravity, and change how Xerxes plans and splits up work. Also shows accounts and provider profiles.</small></span></label>
        {agents && profiles}
      </SettingsFold>
    </div>
  )
}
