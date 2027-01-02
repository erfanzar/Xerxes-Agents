// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useSyncExternalStore, type ReactElement } from 'react'

import { autopilotPendingCount, type HubState } from '../../client/hubStore.js'
import { VoiceOrb } from '../../client/VoiceOrb.js'
import { useCallService, useHubState } from '../context.js'
import { voiceOrbInput, voiceStateLine } from '../voice/call/presentation.js'
import { isCallActive } from '../voice/call/service.js'
import { AppLink } from './AppLink.js'
import { Glyph } from './Glyph.js'

/** Actions Xerxes proposed that only run once a person confirms them. */
export const proposalsWaiting = (state: HubState): number =>
  state.supervisor.confirmations.filter(c => c.state === 'pending' && c.auto !== true).length + autopilotPendingCount(state)

function askNote(state: HubState): string | undefined {
  const waiting = proposalsWaiting(state)
  if (waiting > 0) return `${waiting} ${waiting === 1 ? 'action' : 'actions'} to confirm`
  return state.supervisor.working === true ? 'Working on your last message' : undefined
}

/** Xerxes, one tap away: type on the left, talk on the right. A running call stays here while you browse. */
export function AskBar(): ReactElement | null {
  const call = useCallService()
  const voice = useSyncExternalStore(call.subscribe, call.getSnapshot, call.getSnapshot)
  const hub = useHubState()
  if (hub.supervisor.phase === 'unsupported') return null
  const active = isCallActive(voice.call), line = voiceStateLine(voice), note = askNote(hub)
  return (
    <div className="ask-bar">
      {active ? (
        <>
          <button type="button" className="ask-open" aria-label={`Return to voice mode — ${line}`} onClick={() => call.open()}>
            <span className="ask-title">Voice is on</span><span className="ask-note" role="status">{line}</span>
          </button>
          <button type="button" className="icon-btn" aria-label="End voice call" onClick={() => call.end()}><Glyph name="close" /></button>
        </>
      ) : (
        <AppLink route={{ name: 'xerxes' }} className="ask-open">
          {note === undefined ? <span className="ask-hint">Ask Xerxes</span> : <><span className="ask-title">Ask Xerxes</span><span className="ask-note">{note}</span></>}
        </AppLink>
      )}
      <button type="button" className="ask-orb" aria-haspopup="dialog" aria-label={active ? 'Return to voice' : 'Talk to Xerxes'} onClick={() => call.open()}>
        {active ? <VoiceOrb {...voiceOrbInput(voice)} contained /> : <Glyph name="wave" />}
      </button>
    </div>
  )
}
