// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * What stands above the message box about the model: a change of mode that is
 * waiting, the local model's download and what answers meanwhile, a message
 * waiting for either, and a chat whose own model the mode in use cannot run.
 */

import { useState, type ReactElement } from 'react'

import { chatLocalSource, chatModelMismatch, chatModelName, cloudModel, downloadProgress, localAvailability, localName, MODE_LABELS, modeTexts, runOnCloudModel, runOnLocalModel, setupLine, setupProblem, useLocalSource } from './modeChoice.js'
import { localMachineLabel } from './runModeView.js'
import { readStorage, writeStorage } from './storage.js'
import { store, type Snapshot } from './store.js'
import type { HeldMessage } from './types.js'

const FASTER_HYBRID_KEY = 'xerxes.desktop.fasterHybrid.v1'

type StripSnapshot = Pick<Snapshot, 'runMode' | 'localSetup' | 'providers' | 'providerModels' | 'models' | 'featuredModels' | 'model' | 'modelLocal' | 'unfinishedLocal' | 'runModeSaving' | 'turnActive' | 'runtimeUpdate' | 'runtimeUpdateMessage'>

export function LocalSetupStrip({ snap, held, onEditHeld }: {
  readonly snap: StripSnapshot
  /** The message waiting in this chat. */
  readonly held: HeldMessage | null
  readonly onEditHeld?: (held: NonNullable<ReturnType<typeof store.takeHeldMessage>>) => void
}): ReactElement | null {
  const [dismissed, setDismissed] = useState(''), [asked, setAsked] = useState(() => readStorage(FASTER_HYBRID_KEY) === 'done')
  const { job, then, last } = snap.localSetup, view = snap.runMode, mode = view?.mode ?? null, waiting = view?.restartPending === true && mode !== null, machine = localMachineLabel()
  if (snap.runModeSaving) return <div className="modestrip" role="status"><div className="modestrip__row"><span className="modestrip__text">Switching…</span></div></div>
  const running = job?.state === 'running', failed = job?.state === 'failed' && dismissed !== job.id && mode !== 'private'
  const local = localAvailability(snap), unfinished = !running && !failed && !waiting && local.blocked === null && !local.checking && snap.unfinishedLocal?.mode !== mode ? snap.unfinishedLocal : null
  const mismatch = running || waiting ? null : chatModelMismatch(snap), cloud = cloudModel(snap)
  // The same model can be here and in the cloud; then the source tells the two apart.
  const cloudName = !cloud ? '' : cloud.name === chatModelName(snap) ? `${cloud.name} (${cloud.source})` : cloud.name
  // Hybrid from before private folders keeps every file from the cloud model, which is slow. Opening files to it is the person's choice, asked once.
  const offerFaster = !asked && !running && !waiting && !held && mode === 'hybrid' && view?.lead === 'cloud' && view.privacy.allFiles && view.privateFolders !== null
  if (!running && !failed && !held && !mismatch && !waiting && !unfinished && !offerFaster) return null
  const answer = (faster: boolean): void => { writeStorage(FASTER_HYBRID_KEY, 'done'); setAsked(true); if (faster) void store.setRunMode('hybrid', { privacy: { allFiles: false } }) }
  const problem = failed ? setupProblem(job) : null, progress = downloadProgress(snap)
  const edit = (): void => { const taken = store.takeHeldMessage(); if (taken) onEditHeld?.(taken) }
  const resume = (): void => {
    if (!unfinished) return
    void (unfinished.mode === 'hybrid' && unfinished.profile && unfinished.model ? runOnCloudModel({ profile: unfinished.profile, model: unfinished.model }, 'hybrid') : unfinished.mode === 'private' ? runOnLocalModel() : store.startLocalSetup('hybrid', unfinished.profile ?? undefined, unfinished.lead ?? undefined, unfinished.model ?? undefined))
  }
  const picturesLost = held !== null && held.images > 0 && !store.heldPicturesHere(held)
  return (
    <div className="modestrip" data-state={failed ? 'failed' : running ? 'running' : undefined}>
      {waiting && (
        <div className="modestrip__row" role="status">
          <span className="modestrip__text">{snap.runtimeUpdate === 'failed' ? snap.runtimeUpdateMessage : `Switching to ${MODE_LABELS[mode]} when the other work in Xerxes is finished. ${held ? 'Your message is sent then.' : 'A message you send now waits until then.'}`}</span>
          {snap.runtimeUpdate === 'failed'
            ? <button type="button" className="btn" onClick={() => void store.restartDaemon(false, false, 'mode')}>Try again</button>
            : <button type="button" className="btn" onClick={() => void store.switchModeNow()}>Stop that work and switch now</button>}
        </div>
      )}
      {running && (
        <div className="modestrip__row">
          <span className="modestrip__text" role="status">{setupLine(snap, then)}{progress && <small className="modestrip__progress">{progress}</small>}</span>
          <button type="button" className="btn btn--ghost" onClick={() => store.cancelLocalSetup()}>{then && mode === 'cloud' ? 'Stay on Cloud' : 'Cancel'}</button>
          <span className="modestrip__bar" role="progressbar" aria-label="Local model download" aria-valuemin={0} aria-valuemax={100} {...(job.percent === null ? {} : { 'aria-valuenow': job.percent })}><span style={{ width: `${job.percent ?? 3}%` }} /></span>
        </div>
      )}
      {failed && (
        <div className="modestrip__row" role="alert">
          <span className="modestrip__text">{localName(snap)} is not ready. {problem!.text}</span>
          <button type="button" className="btn" onClick={() => void store.startLocalSetup(last?.mode, last?.profile ?? undefined, last?.lead ?? undefined, last?.model ?? undefined)}>Try again</button>
          <button type="button" className="btn btn--ghost" onClick={() => { setDismissed(job.id); store.keepUnfinished(null) }}>Dismiss</button>
          {problem!.detail && <details className="modestrip__detail"><summary>Details</summary><pre>{problem!.detail}</pre></details>}
        </div>
      )}
      {unfinished && (
        <div className="modestrip__row" role="status">
          <span className="modestrip__text">{local.ready ? `You chose ${MODE_LABELS[unfinished.mode]}. ${localName(snap)} is now on ${machine}.` : `You chose ${MODE_LABELS[unfinished.mode]}, but ${localName(snap)} is not ready on ${machine} yet.`}</span>
          <button type="button" className="btn" disabled={snap.turnActive} onClick={resume}>{local.ready ? `Use ${MODE_LABELS[unfinished.mode]}` : local.size ? `Continue the ${local.size} download` : 'Continue'}</button>
          <button type="button" className="btn btn--ghost" onClick={() => store.keepUnfinished(null)}>Not now</button>
        </div>
      )}
      {mismatch === 'cloud-chat' && (
        <div className="modestrip__row" role="status">
          <span className="modestrip__text">This chat uses {chatModelName(snap)}, which runs in the cloud. Xerxes is set to Local, so nothing is sent there.</span>
          <button type="button" className="btn" disabled={snap.turnActive} onClick={() => { if (view?.worker) void useLocalSource(view.worker) }}>Continue on {machine}</button>
          <button type="button" className="btn btn--ghost" disabled={snap.turnActive} onClick={() => store.openPicker('cloud')}>Use a cloud model</button>
        </div>
      )}
      {mismatch === 'local-chat' && mode !== null && (
        <div className="modestrip__row" role="status">
          <span className="modestrip__text">This chat stays on {machine}, with {chatModelName(snap)}. New chats use {MODE_LABELS[mode]}.{cloud ? ` Sending it shares everything in it with ${cloudName}.` : ''}</span>
          {cloud && <button type="button" className="btn btn--ghost" disabled={snap.turnActive} title={`The whole chat goes to ${cloud.source}, with anything the local model read in it.`}
            onClick={() => void store.setRunMode(mode, { workerProfile: cloud.profile, ...(cloud.model ? { workerModel: cloud.model } : {}), moveChat: true })}>Send this chat to {cloudName}</button>}
          <button type="button" className="btn btn--ghost" disabled={snap.turnActive} onClick={() => { const source = chatLocalSource(snap); if (source) void useLocalSource({ profile: source.name, model: source.model }) }}>Use Local for new chats too</button>
        </div>
      )}
      {offerFaster && (
        <div className="modestrip__row" role="status">
          <span className="modestrip__text">Hybrid can be much faster now: {cloud?.name ?? 'the cloud model'} does the work itself. It asks before it opens a file that looks sensitive, and never opens folders you keep private. At the moment it opens none of them.</span>
          <button type="button" className="btn" disabled={snap.turnActive} onClick={() => answer(true)}>Use the faster Hybrid</button>
          <button type="button" className="btn btn--ghost" onClick={() => answer(false)}>Keep every file private</button>
        </div>
      )}
      {held && (
        <div className="modestrip__row">
          <span className="modestrip__text modestrip__held">Waiting to send: “{held.text.length > 120 ? `${held.text.slice(0, 119)}…` : held.text}”{picturesLost ? ' Its pictures were not kept when Xerxes closed. Choose Edit to add them again.' : ''}</span>
          {mode !== null && !waiting && <button type="button" className="btn" onClick={() => void store.sendHeldMessage()}>{picturesLost ? 'Send without them' : 'Send now'}</button>}
          <button type="button" className="btn btn--ghost" onClick={edit}>Edit</button>
        </div>
      )}
    </div>
  )
}

/** What the mode still at work means for files and the internet, while another one waits to start. */
export const waitingModeNote = (view: Snapshot['runMode']): string => {
  if (!view?.restartPending || view.mode === null) return ''
  const now = modeTexts(undefined, view.privacy.allFiles).find(t => t.mode === view.runningMode)
  return `Xerxes switches to ${MODE_LABELS[view.mode]} when the other work in it is finished.${now ? ` Until then that work runs under ${now.title}: ${now.privacy}` : ''}`
}
