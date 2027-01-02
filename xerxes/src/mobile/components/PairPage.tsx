// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useReducer, useRef, useState, type ReactElement } from 'react'

import type { PairEnv } from '../context.js'
import { browserPairStorage, initialPairState, reducePair, startPairingSession, type PairState } from '../pairing.js'
import { ErrorBanner } from './Sheet.js'
import { PairScanner } from './SignedOut.js'

/** States that only a new pairing code can fix. */
const NEEDS_CODE: ReadonlySet<PairState['phase']> = new Set(['missing', 'invalid', 'rejected', 'timeout'])

export function PairView({ state, onRetry }: { state: PairState; onRetry: () => void }): ReactElement {
  const comparison = 'comparison' in state ? state.comparison : undefined
  return (
    <main className="pair" aria-labelledby="pair-title">
      <h1 id="pair-title" className="page-title">Pair this phone</h1>
      {state.phase === 'missing' ? (
        <p>This page needs a pairing link. On the desktop, open the Hub, choose Pair a phone and scan the code it shows.</p>
      ) : null}
      {state.phase === 'invalid' ? <p role="alert" className="field-error">That pairing link is incomplete. Create a new pairing code on the desktop and scan it again.</p> : null}
      {state.phase === 'rejected' ? <p role="alert" className="field-error">{state.message}</p> : null}
      {state.phase === 'unavailable' ? <ErrorBanner message={state.message} onRetry={onRetry} /> : null}
      {state.phase === 'submitting' ? <p role="status" aria-busy="true">Contacting the Hub…</p> : null}
      {state.phase === 'waiting' ? <p role="status">Waiting for confirmation on the desktop. Check that the desktop shows the same code, then confirm it there.</p> : null}
      {state.phase === 'timeout' ? <p role="alert" className="field-error">The desktop did not confirm in time. Create a new pairing code and scan it again.</p> : null}
      {state.phase === 'paired' ? <p role="status">Paired. Opening Xerxes…</p> : null}
      {NEEDS_CODE.has(state.phase) ? <PairScanner /> : null}
      {state.phase === 'missing' ? <p><a className="btn btn-quiet" href="/">Open Xerxes</a></p> : null}
      {comparison === undefined ? null : (
        <div className="comparison">
          <p>Comparison code</p>
          <p className="comparison-code" aria-label={`Comparison code ${comparison.split('').join(' ')}`}>{comparison}</p>
        </div>
      )}
    </main>
  )
}

export function PairPage({ env }: { env: PairEnv }): ReactElement {
  const [state, dispatch] = useReducer(reducePair, env.read, initialPairState)
  const [attempt, setAttempt] = useState(0)
  const consumed = useRef(env.read.kind === 'resume')

  useEffect(() => startPairingSession({
    read: env.read, consumed, http: env.http, deviceLabel: env.deviceLabel, storage: browserPairStorage(),
    dispatch, onPaired: env.onPaired, pollMs: env.pollMs, maxWaitMs: env.maxWaitMs,
    // eslint-disable-next-line react-hooks/exhaustive-deps -- one consume per attempt; env is fixed
  }), [attempt])

  return <PairView state={state} onRetry={() => { dispatch({ type: 'retry' }); setAttempt(c => c + 1) }} />
}
