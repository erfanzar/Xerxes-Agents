// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement } from 'react'
import { AUTOPILOT_THREAD_NOTE } from '../../client/autopilot.js'
import type { AutopilotThreadState } from '../../client/hubStore.js'
import { isOpenCard } from '../../client/supervisorRecords.js'
import { liveSteps } from '../../client/supervisorSteps.js'
import { ActionConfirmationCard } from './ActionConfirmationCard.js'
import { Icon } from './Icon.js'
import { LiveSteps, ThreadMessages } from './SupervisorThread.js'

export interface AutopilotThreadViewProps {
  readonly thread: AutopilotThreadState; readonly live: boolean; readonly now: number
  readonly onRespond: (confirmationId: string, decision: 'confirm' | 'cancel') => void
}

export function AutopilotThreadView({ thread, live, now, onRespond }: AutopilotThreadViewProps): ReactElement {
  const running = liveSteps(thread.steps, thread.messages), working = thread.working === true || running.length > 0
  const empty = !working && thread.phase === 'ready' && thread.messages.length === 0 && thread.confirmations.length === 0
  const openCards = thread.confirmations.filter(isOpenCard), records = thread.confirmations.filter(c => !isOpenCard(c))
  return (
    <section className="autopilot-thread" aria-label="Autopilot activity">
      <p className="xthread-note"><Icon name="eye" size={13} />{AUTOPILOT_THREAD_NOTE}</p>
      {(thread.phase === 'loading' || thread.phase === 'idle') && <p role="status" aria-busy="true" className="xempty xempty--wait">Opening Activity…</p>}
      {thread.phase === 'error' && <p role="alert" className="xevent" data-tone="error">Could not open Activity: {thread.error ?? 'unknown error'}</p>}
      {empty && <div className="xempty" role="status"><h3>No Autopilot activity yet</h3><p>Autopilot&apos;s wake-ups and the actions waiting for you will show up here.</p></div>}
      <ThreadMessages messages={thread.messages} now={now} label="Autopilot conversation" records={records} {...(thread.steps ? { steps: thread.steps } : {})} />
      {openCards.length > 0 && (
        <ul className="supervisor__cards" aria-label="Autopilot actions">
          {openCards.map(item => <li key={item.id}><ActionConfirmationCard item={item} canAct={live} onRespond={d => onRespond(item.id, d)} /></li>)}
        </ul>
      )}
      {working && <LiveSteps steps={running} after={thread.messages.findLast(m => m.role === 'user')?.at ?? ''} idle="Autopilot is working…" />}
    </section>
  )
}
