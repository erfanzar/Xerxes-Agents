// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * The message box's model menu: Local, Hybrid or Cloud, the cloud model with
 * the source it runs through, and how much it thinks. Other agents and the
 * harness settings live behind "Show agent controls" in Settings.
 */

import { memo, useEffect, useRef, useState, type KeyboardEvent, type ReactElement } from 'react'

import { menuDestination } from '../../client/menuNavigation.js'
import { isExternalAcpBinding } from './AcpRuntimePicker.js'
import { useShowsAgentChoices } from './agentChoices.js'
import { Icon } from './Icon.js'
import { chatModelMismatch, chatModelName, cloudModel, localAvailability, localName, MODE_LABELS, modeTexts, ownLocalModel, ownServers, setupLine, runOnCloudModel, runOnLocalModel, runOnOwnServer } from './modeChoice.js'
import { waitingModeNote } from './LocalSetupStrip.js'
import { PickerLayer } from './Overlays.js'
import { readStorage, writeStorage } from './panelPrimitives.js'
import { KeepPrivateSwitch, openPrivateFolders } from './PrivateFolders.js'
import { CUSTOM, modelName, sourceIdentity, sourceName, wantedModel } from './modelSources.js'
import { useDismissHandlers, useFixedPlacement } from './pickerPrimitives.js'
import { PickModel, useConnectedSources, type ModelPick } from './PickModel.js'
import { localMachineLabel } from './runModeView.js'
import { store, type Snapshot } from './store.js'
import { reasoningLevelLabel } from './T3ModelPicker.js'
import type { RunModeName } from './types.js'
import { isVscodeHost } from './host.js'

const MODES: readonly RunModeName[] = ['private', 'hybrid', 'cloud']
const LEAD_NOTE_KEY = 'xerxes.desktop.hybridLeadNote.v1'

const fields = [
  'runMode', 'runModeError', 'runModeSaving', 'localSetup', 'providers', 'providerModels', 'providerTypes', 'models', 'model', 'modelLocal', 'featuredModels', 'turnActive', 'connection',
  'pickerOpen', 'modelMenuOpen', 'reasoningLevels', 'reasoningEffort', 'reasoningDefault', 'sessionKey', 'currentId', 'storageScope', 'cwd', 'pickerTab',
] as const satisfies readonly (keyof Snapshot)[]
type MenuSnapshot = Pick<Snapshot, typeof fields[number]>

/** Whether this chat gets the simple menu: a runtime with modes, on this computer, and no other agent in charge of the chat. */
export function usesSimpleMenu(snap: Pick<Snapshot, 'runMode' | 'runModeKnown' | 'acpBinding' | 'savedAcpBinding' | 'storageScope'>, showsAgents: boolean, vscode = isVscodeHost()): boolean {
  const bound = isExternalAcpBinding(snap.acpBinding) || Boolean(snap.savedAcpBinding && snap.savedAcpBinding.transport !== 'native')
  return !showsAgents && !vscode && !bound && (snap.runMode !== null || snap.runModeKnown === false) && !snap.storageScope?.startsWith('ssh:')
}
export const useSimpleMenu = (snap: Parameters<typeof usesSimpleMenu>[0]): boolean => usesSimpleMenu(snap, useShowsAgentChoices())

export const SimpleModelMenu = memo(function SimpleModelMenu({ snap, defaultOpen = false }: { readonly snap: MenuSnapshot; readonly defaultOpen?: boolean }): ReactElement {
  const [open, setOpen] = useState(defaultOpen), trigger = useRef<HTMLButtonElement>(null), popup = useRef<HTMLDivElement>(null)
  // The command palette and other screens open the menu through the store.
  const asked = snap.pickerOpen || snap.modelMenuOpen, askedBefore = useRef(asked)
  useEffect(() => { if (asked && !askedBefore.current) setOpen(true); askedBefore.current = asked }, [asked])
  const close = (): void => { setOpen(false); if (snap.pickerOpen) store.closePicker(); if (snap.modelMenuOpen) store.closeModelMenu(); trigger.current?.focus() }
  useDismissHandlers(open, [trigger, popup], close, { onEscape: close })
  useFixedPlacement(open, trigger, popup, (t, p) => {
    const r = t.getBoundingClientRect(), { width, height } = p.getBoundingClientRect()
    p.style.left = `${Math.max(12, Math.min(r.right - width, window.innerWidth - width - 12))}px`
    p.style.top = `${Math.max(12, Math.min(r.top - height - 8, window.innerHeight - height - 12))}px`
  }, undefined, [snap.currentId, snap.runMode, snap.runModeSaving])
  const online = snap.connection === 'online'
  useEffect(() => { if (online) { store.loadReasoningLevels({ silent: true }); if (!store.getSnapshot().featuredModels.length) void store.loadFeaturedModels() } }, [online, snap.currentId, snap.model])
  useEffect(() => { if (open && online) { void store.loadProviders(); void store.loadRunMode(); void store.loadLocalSetup(); void store.loadFeaturedModels(); popup.current?.querySelector<HTMLElement>('[role="radio"][aria-checked="true"]')?.focus() } }, [open, online])

  const mode = snap.runMode?.mode ?? null, job = snap.localSetup.job, downloading = job?.state === 'running' && mode === null
  // A chat kept on the local model is a local one, whatever new chats use.
  const label = chatModelMismatch(snap) === 'local-chat' ? MODE_LABELS.private : mode ? MODE_LABELS[mode] : downloading ? 'Local' : ''
  const name = snap.runModeSaving ? 'Switching…' : downloading ? `Downloading${job.percent === null ? '…' : ` ${job.percent}%`}` : chatModelName(snap)
  const effort = snap.reasoningEffort || snap.reasoningDefault
  return (
    <div className="chipanchor mm-anchor composer__runtime">
      <button ref={trigger} type="button" className={`cchip mm-trigger${open ? ' is-open' : ''}${snap.model || downloading ? '' : ' is-empty'}`} data-artemis-guide="model" data-model-menu="true"
        aria-haspopup="dialog" aria-expanded={open} aria-label={`Model: ${name}${label ? `, ${label}` : ''}`} title={label ? `${label} · ${name}` : name} onClick={() => { if (open) close(); else setOpen(true) }}>
        {label && <span className="mm-trigger__mode">{label}</span>}
        <span className="mm-trigger__name">{name}</span>
        {effort && snap.reasoningLevels.length > 0 && !downloading && <span className="mm-trigger__effort">{thinkingLabel(effort)}</span>}
        <Icon name="caretDown" size={10} />
      </button>
      <PickerLayer>{open && <div ref={popup} className="mm-pop" role="dialog" aria-label="Mode and model"><MenuBody snap={snap} close={close} /></div>}</PickerLayer>
    </div>
  )
}, (a, b) => a.defaultOpen === b.defaultOpen && fields.every(k => a.snap[k] === b.snap[k]))

/** "On" alone beside a model's name says nothing. */
const thinkingLabel = (effort: string): string => { const label = reasoningLevelLabel(effort); return label === 'On' || label === 'Off' ? `Thinking ${label.toLowerCase()}` : label }

export function MenuBody({ snap, close, connected, inSettings = false }: {
  readonly snap: MenuSnapshot; readonly close: () => void
  /** The connected sources, when the screen around the menu already loads them. */
  readonly connected?: ReturnType<typeof useConnectedSources>; readonly inSettings?: boolean
}): ReactElement {
  /** A mode clicked that still needs something: a cloud model to run, or the local model's download. */
  const [pending, setPending] = useState<RunModeName | null>(() => snap.pickerTab !== snap.runMode?.mode ? snap.pickerTab : null), [thinking, setThinking] = useState(false), [changing, setChanging] = useState<'model' | 'source' | null>(null), [ownServer, setOwnServer] = useState(false), [leadNote, setLeadNote] = useState(() => readStorage(LEAD_NOTE_KEY) !== 'done')
  const mode = snap.runMode?.mode ?? null, shown = pending ?? mode ?? (snap.localSetup.job?.state === 'running' ? snap.localSetup.then?.mode ?? null : null), busy = snap.runModeSaving || snap.turnActive
  const local = localAvailability(snap), machine = localMachineLabel(), cloud = cloudModel(snap), job = snap.localSetup.job, running = job?.state === 'running'
  const name = localName(snap), allFiles = snap.runMode?.privacy.allFiles === true, text = modeTexts(machine, allFiles, snap.runMode?.privacy.askSensitive !== false).find(t => t.mode === shown), ledLocally = snap.runMode?.mode === 'hybrid' && snap.runMode.lead === 'local'
  const own = ownLocalModel(snap.runMode), builtInUsed = mode === 'private' && !own, loaded = useConnectedSources(!connected && snap.connection === 'online' && shown !== 'private', JSON.stringify([snap.storageScope, snap.currentId])), { sources, signedOut, loading, error } = connected ?? loaded
  const cloudSource = cloud && sources.find(s => s.name === cloud.profile), needsSignIn = cloud !== null && shown !== 'private' && signedOut.some(s => s.name === cloud.profile)
  const cloudProvider = cloud ? snap.providers.find(p => p.name === cloud.profile)?.provider ?? '' : '', identity = cloudSource ? sourceIdentity(cloudSource) : ''
  useEffect(() => { if (pending !== null && pending === mode) setPending(null) }, [pending, mode])

  const choose = (next: RunModeName): void => {
    if (next === shown || busy) return
    if (next === mode) { setPending(null); return }
    if (next !== 'cloud' && (local.blocked || !local.ready)) { setPending(next); return }
    if (next === 'private') { void runOnLocalModel(); return }
    // The cloud model already in use carries over; without one, the list below asks for it.
    if (!cloud) { setPending(next); return }
    void runOnCloudModel(cloud, next)
  }
  const picked = (pick: ModelPick): void => {
    const target = shown === 'hybrid' ? 'hybrid' : 'cloud'
    void runOnCloudModel(pick, target).then(result => { if (result.ok) { setPending(null); setChanging(null); close() } })
  }
  const onKey = (event: KeyboardEvent<HTMLDivElement>): void => {
    const options = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>('[role="radio"]:not(:disabled)'))
    const next = menuDestination(event.key === 'ArrowLeft' ? 'ArrowUp' : event.key === 'ArrowRight' ? 'ArrowDown' : event.key, options.indexOf(event.target as HTMLButtonElement), options.length)
    if (next !== undefined) { event.preventDefault(); options[next]?.focus() }
  }
  const waitsFor = running ? snap.localSetup.then?.mode ?? null : null
  const needsDownload = (shown === 'private' || shown === 'hybrid') && !local.ready && !local.blocked && !running
  const effort = snap.reasoningEffort || snap.reasoningDefault
  // Settings shows the choice; the whole list opens on request.
  const folded = inSettings && changing === null && pending === null && cloud !== null && shown !== 'private' && shown !== null
  const changeModel = folded && <button type="button" className="btn" disabled={busy} onClick={() => setChanging('model')}>Change model</button>
  return (
    <>
      <div className="mm-modes" role="radiogroup" aria-label="Where Xerxes runs" onKeyDown={onKey}>
        {MODES.map(m => <button key={m} type="button" role="radio" aria-checked={shown === m} tabIndex={shown === m || (shown === null && m === 'cloud') ? 0 : -1} className={shown === m ? 'is-on' : ''} disabled={busy || (m === 'hybrid' && local.blocked !== null && mode !== m)} onClick={() => choose(m)}>{MODE_LABELS[m]}</button>)}
      </div>
      {text && <p className="mm-note">{ledLocally && shown === 'hybrid' ? `The model on ${machine} leads. It asks the cloud model for help when it needs it.` : text.summary}{shown === 'hybrid' && !ledLocally ? ` ${text.privacy}` : ''}</p>}
      {local.blocked && <p className="mm-note">{shown === 'private' ? 'The built-in model is not available here.' : 'Hybrid and the built-in local model are not available here.'} {local.blocked}</p>}
      {pending === null && !inSettings && <KeepPrivateSwitch snap={snap} onManage={() => { close(); openPrivateFolders() }} />}
      {snap.turnActive && <p className="mm-note" role="status">You can change this when the current reply is finished.</p>}
      {snap.runModeError && <p className="chooser__error" role="alert">{snap.runModeError}</p>}
      {waitingModeNote(snap.runMode) && <p className="mm-note" role="status">{waitingModeNote(snap.runMode)}</p>}
      {running && shown !== 'cloud' && shown !== null && (waitsFor === shown
        ? <div className="mm-setup"><p className="mm-note" role="status">{setupLine(snap, snap.localSetup.then, name)}</p><button type="button" className="btn btn--ghost" onClick={() => store.cancelLocalSetup()}>{mode === 'cloud' ? 'Stay on Cloud' : 'Cancel'}</button></div>
        : <div className="mm-setup"><p className="mm-note" role="status">{name} is still downloading{job?.percent == null ? '' : ` (${job.percent}%)`}.{shown === 'hybrid' && !cloud ? ' Choose the cloud model that leads; Hybrid starts when the download is done.' : ''}</p>
          {(shown === 'private' || cloud) && <button type="button" className="btn btn--solid" disabled={busy} onClick={() => { void (shown === 'private' ? runOnLocalModel() : runOnCloudModel(cloud!, 'hybrid')).then(result => { if (result.ok) { setPending(null); close() } }) }}>Use {MODE_LABELS[shown]} when it is ready</button>}</div>)}

      {shown === 'private' && !running && !ownServer && (
        <>
          {(local.blocked === null || builtInUsed) && <div className="mm-slot"><span>{name}<small>on {machine}</small></span>{builtInUsed ? <small>In use</small> : <button type="button" className={`btn${local.ready ? '' : ' btn--solid'}`} disabled={busy || local.checking} onClick={() => { void runOnLocalModel().then(result => { if (result.ok) { setPending(null); close() } }) }}>{local.checking ? 'Checking…' : local.ready ? 'Use' : `Download${local.size ? ` ${local.size}` : ''}`}</button>}</div>}
          {ownServers(snap).map(server => (
            <div key={server.name} className="mm-slot"><span>{modelName(own?.profile === server.name ? own.model : server.model)}<small>{sourceName(server)} on {machine}</small></span>{own?.profile === server.name ? <small>In use</small>
              : <button type="button" className="btn" disabled={busy} onClick={() => { void runOnOwnServer({ profile: server.name, model: server.model }).then(result => { if (result.ok) { setPending(null); close() } }) }}>Use</button>}</div>
          ))}
        </>
      )}
      {shown === 'private' && !running && (ownServer
        ? <PickModel initialStep={{ at: 'connect', option: CUSTOM }} onBack={() => setOwnServer(false)} featured={snap.featuredModels} sources={sources} loading={false} providers={snap.providers} providerTypes={[]} busy={busy} onPick={pick => { void runOnOwnServer(pick).then(result => { if (result.ok) { setOwnServer(false); close() } }) }} />
        : <button type="button" className="chooser__link" onClick={() => setOwnServer(true)}>Use your own local server, such as Ollama or LM Studio</button>)}
      {shown === 'hybrid' && (
        <>
          {ledLocally && leadNote && <div className="mm-setup"><p className="mm-note">A cloud model can now do the work in Hybrid, which is much faster. It asks before it opens a file that looks sensitive, and never opens folders you keep private.</p>
            <button type="button" className="btn" disabled={busy || !cloud} onClick={() => { writeStorage(LEAD_NOTE_KEY, 'done'); setLeadNote(false); void store.setRunMode('hybrid', { lead: 'cloud' }) }}>Switch</button>
            <button type="button" className="btn btn--ghost" onClick={() => { writeStorage(LEAD_NOTE_KEY, 'done'); setLeadNote(false) }}>Keep as is</button></div>}
          {/* One line for both models: the list below already marks the cloud one. */}
          <div className="mm-slot"><span>{ledLocally ? `${name} leads` : !cloud ? 'Choose the cloud model' : allFiles ? `${cloud.name} leads` : `${cloud.name} does the work`}
            <small>{ledLocally ? cloud ? `${cloud.name} helps when asked` : 'Choose a cloud model below' : allFiles ? `${name} does the file work` : `${name} handles what you keep private`}</small></span>
            {pending === 'hybrid' && cloud && !running && <button type="button" className="btn btn--solid" disabled={busy || local.checking} onClick={() => picked(cloud)}>{needsDownload && local.size ? `Download ${local.size} and start` : 'Use Hybrid'}</button>}{changeModel}</div>
        </>
      )}
      {shown === 'cloud' && inSettings && cloud && !pending && <div className="mm-slot"><span>{cloud.name}<small>does the work</small></span>{changeModel}</div>}
      {folded && !needsSignIn && <div className="mm-slot"><span>How {cloud.name} connects<small>{[cloud.source, identity].filter(Boolean).join(' · ')}</small></span>
        <button type="button" className="btn" disabled={busy} onClick={() => setChanging('source')}>Change</button></div>}
      {needsSignIn && changing !== 'source' && <div className="mm-setup" role="alert"><p className="chooser__error">You are not signed in to your {cloud.source}, or that sign-in has ended. {cloud.name} cannot answer until you connect it again.</p>
        <button type="button" className="btn btn--solid" disabled={busy} onClick={() => setChanging('source')}>Fix connection</button></div>}
      {shown !== 'private' && !folded && <PickModel key={`${shown ?? 'none'} ${changing ?? ''}`} featured={snap.featuredModels} sources={sources} signedOut={signedOut} loading={loading}
        {...(changing === 'source' && cloud ? { initialStep: { at: 'sources' as const, wanted: wantedModel(cloud, cloudProvider, snap.featuredModels) } } : {})} {...(changing !== null ? { onBack: () => setChanging(null) } : {})} providers={snap.providers} providerTypes={snap.providerTypes} busy={busy}
        inUse={mode === shown || mode === 'cloud' ? cloud?.key ?? '' : ''} inUseProfile={cloud?.profile ?? ''} onPick={picked} />}
      {error && shown !== 'private' && <p className="chooser__error" role="alert">{error}</p>}
      {snap.reasoningLevels.length > 0 && !pending && !inSettings && (
        <div className="mm-think"><button type="button" className="mm-think__fold" id="mm-think" aria-expanded={thinking} onClick={() => setThinking(open => !open)}><span>Thinking</span><small>{snap.reasoningLevels.some(l => l.effort === effort) ? reasoningLevelLabel(effort) : 'Set by the model'}</small><Icon name="chevron" size={12} /></button>{thinking && <div role="radiogroup" aria-labelledby="mm-think" onKeyDown={onKey}>
          {snap.reasoningLevels.map(level => <button key={level.effort} type="button" role="radio" aria-checked={level.effort === effort} tabIndex={level.effort === effort ? 0 : -1} className={level.effort === effort ? 'is-on' : ''} {...(level.description ? { title: level.description } : {})} onClick={() => store.pickReasoning(level.effort)}>{reasoningLevelLabel(level.effort)}</button>)}
        </div>}</div>
      )}
      <div className="mm-foot"><span>Mode applies to all chats. {chatModelMismatch(snap) === 'local-chat' ? `This chat stays on ${machine}; new ones use the model you pick.` : 'Model applies to this chat and new ones.'}</span>{!inSettings && <button type="button" className="chooser__link" onClick={() => { close(); store.openSettings('models') }}>Settings</button>}</div>
    </>
  )
}
