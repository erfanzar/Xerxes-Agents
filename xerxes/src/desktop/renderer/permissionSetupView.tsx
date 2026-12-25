// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState, type ReactElement } from 'react'
import type { SetupAction, SetupBridge, SetupState } from '../permissionSetup.js'
import { Icon, type IconName } from './Icon.js'

type StepId = 'accessibility' | 'screen'
/** `pane` is the name macOS shows in System Settings. */
export const SETUP_STEPS: readonly { readonly id: StepId; readonly icon: IconName; readonly title: string; readonly why: string; readonly pane: string }[] = [
  { id: 'accessibility', icon: 'agent', title: 'Accessibility', why: 'Click, type and read controls in your apps', pane: 'Accessibility' },
  { id: 'screen', icon: 'eye', title: 'Screen Recording', why: 'See the app an agent is working in', pane: 'Screen & System Audio Recording' },
]

export function PermissionSetupView({ state, busy, onAction }: { state: SetupState; busy: boolean; onAction: (action: SetupAction) => void }): ReactElement {
  const current = state.unreadable ? undefined : SETUP_STEPS.find(step => !state[step.id])
  const waiting = state.waiting && current !== undefined, done = !state.unreadable && !current
  return <main data-phase={state.unreadable ? 'unknown' : done ? 'done' : waiting ? 'waiting' : 'ready'}>
    <header>
      <img src="./logo-128.png" alt="" width={20} height={20} />
      <span>Xerxes</span>
      <button type="button" className="close" aria-label="Close" onClick={() => onAction('close')}><Icon name="close" size={14} /></button>
    </header>
    <div className="content">
    <h1>{done ? 'All set' : 'Set up screen control'}</h1>
    <p className="lede">{done
      ? 'Cua Driver has both macOS permissions for Desktop, VS Code and the terminal. You can close System Settings.'
      : 'Cua Driver needs permission to see and control apps. You decide when to enable Screen control in Xerxes.'}</p>
    <ol>{SETUP_STEPS.map(step => {
      const on = !state.unreadable && state[step.id], active = step === current
      return <li key={step.id} data-state={on ? 'on' : active ? 'current' : 'next'} aria-current={active ? 'step' : undefined}>
        <span className="mark" aria-hidden="true"><Icon name={on ? 'check' : step.icon} size={16} /></span>
        <span className="step"><b>{step.title}</b><small>{step.why}</small></span>
        <span className="state">{state.unreadable ? 'Unknown' : on ? 'On' : 'Off'}</span>
      </li>
    })}</ol>
    <section aria-live="polite">
      {state.problem ? <p role="alert">{state.problem}</p> : state.unreadable ? <>
        <p>Couldn’t check Cua Driver’s permissions</p>
        <p className="hint">Re-check to see which switches are on. If the driver is still installing, wait a moment.</p>
      </> : !current ? <>
        <p>Agents can use your apps while <b>Screen control</b> is on in Xerxes</p>
        <p className="hint">Check Superagent › Controls › Safety. If you don’t see Superagent, turn on Show agent controls in Settings › Models › Advanced. Setup doesn’t change your Screen control setting.</p>
      </> : <>
        {waiting ? <p>In <b>{current.pane}</b>, turn on</p> : <p>You will look for this switch in <b>{current.pane}</b></p>}
        <div className="sample"><span>Cua Driver</span><i aria-hidden="true" /></div>
        <p className="hint">Not listed? Click + and choose Cua Driver in Applications.</p>
      </>}
    </section>
    </div>
    <footer>{!done
      ? <>
        <button type="button" onClick={() => onAction('close')}>Not now</button>
        <button type="button" className={waiting ? 'outline' : 'primary'} disabled={busy} onClick={() => onAction('start')}>{state.unreadable ? (busy ? 'Checking…' : 'Re-check') : busy ? 'Opening…' : waiting ? 'Open System Settings again' : 'Open System Settings'}</button>
      </>
      : <button type="button" className="primary" onClick={() => onAction('close')}>Done</button>}</footer>
  </main>
}

export function PermissionSetup({ bridge }: { bridge: SetupBridge }): ReactElement | null {
  const [state, setState] = useState<SetupState | undefined>(undefined), [busy, setBusy] = useState(false)
  const run = async (action: SetupAction): Promise<void> => {
    setBusy(true)
    try { setState(await bridge.run(action)) }
    catch (error) {
      const problem = (error instanceof Error ? error.message : String(error)).slice(0, 300)
      setState(last => ({ accessibility: false, screen: false, waiting: false, unreadable: true, ...last, problem }))
    } finally { setBusy(false) }
  }
  useEffect(() => { const stop = bridge.onState(setState); void run('state'); return stop }, [bridge])
  useEffect(() => {
    const close = (event: KeyboardEvent): void => { if (event.key === 'Escape') void run('close') }
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [bridge])
  return state ? <PermissionSetupView state={state} busy={busy} onAction={action => { void run(action) }} /> : null
}
