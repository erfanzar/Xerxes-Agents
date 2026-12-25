// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * First launch, from an empty app to the message box in two choices: where
 * Xerxes runs (Cloud, Hybrid or Local), then a cloud model and how to connect
 * to it. Local needs no second choice: its model downloads while the first
 * message is being written. Shown until a mode is chosen; Settings can reopen it.
 */

import { useEffect, useId, useRef, useState, type KeyboardEvent, type ReactElement } from 'react'

import { menuDestination } from '../../client/menuNavigation.js'
import { XerxesLogoMark } from './BrandMark.js'
import { connectionFailureKind } from './connectionFailure.js'
import { useDialogFocus } from './dialogFocus.js'
import { Icon, type IconName } from './Icon.js'
import { localAvailability, localName, modeTexts, runOnCloudModel, runOnLocalModel, thisMachine } from './modeChoice.js'
import { readStorage, writeStorage } from './panelPrimitives.js'
import { PickModel, useConnectedSources, type ModelPick } from './PickModel.js'
import { store, type Snapshot } from './store.js'
import type { RunModeName } from './types.js'

export const WELCOME_KEY = 'xerxes.desktop.setup.v1'
const ICONS: Readonly<Record<RunModeName, IconName>> = { cloud: 'cloud', hybrid: 'spark', private: 'laptop' }

type WelcomeState = Pick<Snapshot, 'connection' | 'noWorkspace' | 'storageScope' | 'runMode' | 'runModeKnown' | 'localSetup' | 'model' | 'settingsOpen' | 'cwd'>

/** `starting` covers the app before it can ask anything; `choose` asks; null leaves the app alone. */
export function welcomeStage(snap: WelcomeState, seen: boolean, reopened: boolean): 'starting' | 'choose' | null {
  if (snap.storageScope?.startsWith('ssh:') || snap.noWorkspace) return null
  if (reopened) return snap.settingsOpen ? null : 'choose'
  if (seen) return null
  if (snap.connection !== 'online' || !snap.runModeKnown) return snap.cwd && snap.runMode ? null : 'starting'
  // Set up before this screen existed, or a runtime without modes: nothing to ask.
  if (!snap.runMode || snap.runMode.mode !== null || snap.runMode.worker) return null
  if (snap.localSetup.job?.state === 'running' && snap.localSetup.then) return null
  return 'choose'
}

export function Welcome({ snap }: { readonly snap: Snapshot }): ReactElement | null {
  const [seen, setSeen] = useState(() => readStorage(WELCOME_KEY) === 'done'), [reopened, setReopened] = useState(false)
  const stage = welcomeStage(snap, seen, reopened), chosen = snap.runMode?.mode ?? null
  const finish = (): void => { writeStorage(WELCOME_KEY, 'done'); setSeen(true); setReopened(false); requestAnimationFrame(() => document.querySelector<HTMLElement>('.composer__input')?.focus()) }
  useEffect(() => {
    const reopen = (): void => setReopened(true)
    window.addEventListener('xerxes:setup', reopen)
    return () => window.removeEventListener('xerxes:setup', reopen)
  }, [])
  // Someone who already runs in a mode never sees this, on this launch or the next.
  useEffect(() => { if (!seen && chosen !== null) { writeStorage(WELCOME_KEY, 'done'); setSeen(true) } }, [seen, chosen])
  useEffect(() => { if (stage === 'choose') { void store.loadLocalSetup(); void store.loadFeaturedModels(); void store.loadProviders() } }, [stage])
  if (stage === null) return null
  return stage === 'starting' ? <Starting error={snap.connection === 'offline' ? snap.error : null} /> : <WelcomeSteps snap={snap} finish={finish} closable={reopened || seen} />
}

function Starting({ error }: { readonly error: string | null }): ReactElement {
  const stuck = error !== null && connectionFailureKind(error) !== 'transport'
  return (
    <div className="hello" role="dialog" aria-modal="true" aria-label="Starting Xerxes">
      <div className="hello__center">
        <XerxesLogoMark size={48} alt="" />
        <p role="status">{stuck ? 'Xerxes could not start.' : 'Starting Xerxes…'}</p>
        {error && <><p className="hello__detail">{error}</p><button type="button" className="btn" onClick={() => void store.retryConnection()}>Try again</button></>}
      </div>
    </div>
  )
}

export function WelcomeSteps({ snap, finish, closable, initialMode }: { readonly snap: Snapshot; readonly finish: () => void; readonly closable: boolean; readonly initialMode?: 'cloud' | 'hybrid' }): ReactElement {
  const [mode, setMode] = useState<'cloud' | 'hybrid' | null>(initialMode ?? null), [working, setWorking] = useState(false), titleId = useId(), dialog = useRef<HTMLDivElement>(null)
  const local = localAvailability(snap), name = localName(snap), busy = working || snap.runModeSaving
  const { sources, loading } = useConnectedSources(mode !== null && snap.connection === 'online', '')
  useDialogFocus(dialog, true)
  const run = async (work: () => Promise<{ readonly ok: boolean }>): Promise<void> => {
    if (busy) return
    setWorking(true)
    const result = await work().finally(() => setWorking(false))
    if (result.ok) finish()
  }
  const picked = (pick: ModelPick): void => { if (mode) void run(() => runOnCloudModel(pick, mode)) }
  const onKey = (event: KeyboardEvent<HTMLDivElement>): void => {
    const cards = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>('.hello__card:not(:disabled)'))
    const next = menuDestination(event.key === 'ArrowLeft' ? 'ArrowUp' : event.key === 'ArrowRight' ? 'ArrowDown' : event.key, cards.indexOf(event.target as HTMLButtonElement), cards.length)
    if (next !== undefined) { event.preventDefault(); cards[next]?.focus() }
  }
  const error = snap.runModeError || (snap.localSetup.status ? snap.localSetup.error : '')
  /** What each choice needs before the first answer, said up front. */
  const needs = (choice: RunModeName): string => {
    if (choice === 'cloud') return 'Ready in about a minute'
    if (local.checking) return `Checking ${thisMachine().toLowerCase().replace('mac', 'Mac')}…`
    if (local.blocked) return local.blocked
    if (choice === 'hybrid') return local.ready ? `${name} is already here` : `Downloads ${name}${local.size ? ` (${local.size})` : ''} in the background. Cloud does the work until it is ready.`
    return local.ready ? `${name} is already here` : `Downloads ${name}${local.size ? ` (${local.size})` : ''} first`
  }
  return (
    <div ref={dialog} className="hello" role="dialog" aria-modal="true" aria-labelledby={titleId} tabIndex={-1}>
      <div className={`hello__body${mode ? ' hello__body--narrow' : ''}`}>
        {mode === null ? (
          <>
            <XerxesLogoMark size={44} alt="" />
            <h1 id={titleId}>Where should Xerxes run?</h1>
            <p className="hello__lead">You can change this at any time.</p>
            <div className="hello__cards" role="group" aria-label="Where Xerxes runs" onKeyDown={onKey}>
              {modeTexts().map(choice => {
                const off = choice.mode !== 'cloud' && (local.blocked !== null || local.checking)
                return (
                  <button key={choice.mode} type="button" className="hello__card" disabled={off || busy} data-mode={choice.mode}
                    onClick={() => { if (choice.mode === 'private') void run(runOnLocalModel); else setMode(choice.mode) }}>
                    <span className="hello__card-head"><Icon name={ICONS[choice.mode]} size={18} /><strong>{choice.title}</strong>{choice.mode === 'cloud' && <em>Fastest to start</em>}</span>
                    <span>{choice.summary}</span>
                    <span className="hello__privacy">{choice.privacy}</span>
                    <span className="hello__needs" data-blocked={choice.mode !== 'cloud' && local.blocked ? 'true' : undefined}>{needs(choice.mode)}</span>
                  </button>
                )
              })}
            </div>
          </>
        ) : (
          <>
            <h1 id={titleId} className="hello__sr">{mode === 'cloud' ? 'Choose the cloud model' : 'Choose the cloud model that leads'}</h1>
            {mode === 'hybrid' && <p className="hello__lead">This model leads. {name} on {thisMachine().replace(/^This/, 'this')} reads your files for it.</p>}
            <PickModel featured={snap.featuredModels} sources={sources} loading={loading} providers={snap.providers} providerTypes={snap.providerTypes} alwaysAskSource busy={busy} onBack={() => setMode(null)} onPick={picked} />
          </>
        )}
        {busy && <p className="hello__status" role="status">Setting up…</p>}
        {!busy && error && <p className="chooser__error" role="alert">{error}</p>}
        <button type="button" className="hello__skip" onClick={finish}>{closable ? 'Close' : 'Skip for now'}</button>
      </div>
    </div>
  )
}
