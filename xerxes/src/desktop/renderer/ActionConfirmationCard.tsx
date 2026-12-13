// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement } from 'react'
import { autoCardNote } from '../../client/autopilot.js'
import type { ConfirmationState, SupervisorConfirmation } from '../../client/hubParsers.js'

const SETTLED: Readonly<Record<ConfirmationState, string | undefined>> = {
  pending: undefined, confirming: undefined, confirmed: 'Confirmed and sent.',
  cancelled: 'Cancelled. Nothing ran.', expired: 'Expired. Ask XERXES again if you still want this.', failed: undefined,
}

export interface ActionConfirmationCardProps {
  readonly item: SupervisorConfirmation; readonly canAct: boolean; readonly onRespond: (decision: 'confirm' | 'cancel') => void
}

export function ActionConfirmationCard({ item, canAct, onRespond }: ActionConfirmationCardProps): ReactElement {
  const settled = SETTLED[item.state], titleId = `action-card-${item.id}`
  const targets = item.targets.length === 0 ? null : <ul className="action-card__targets" aria-label="Affects">{item.targets.map(t => <li key={t}>{t}</li>)}</ul>
  if (item.auto === true) {
    return (
      <article className="action-card action-card--auto" aria-labelledby={titleId} data-state={item.state} data-auto="true">
        <h3 id={titleId} className="action-card__title">XERXES did: {item.tool}</h3>
        <p className="action-card__summary">{item.summary}</p>{targets}
        {item.state === 'failed'
          ? <p role="alert" className="action-card__error">{item.message ?? 'Autopilot tried this and it did not go through.'}</p>
          : <p role="status" className="action-card__result">{autoCardNote(item.confirmedBy)}</p>}
      </article>
    )
  }
  return (
    <article className="action-card" aria-labelledby={titleId} data-state={item.state}>
      <h3 id={titleId} className="action-card__title">XERXES proposes: {item.tool}</h3>
      <p className="action-card__summary">{item.summary}</p>{targets}
      <p className="action-card__meta">
        {item.requestedBy !== undefined && <>Requested by {item.requestedBy}. </>}
        {item.state === 'pending' && 'Nothing runs until you confirm. '}
        {item.expiresAt !== undefined && item.state === 'pending' && Number.isFinite(Date.parse(item.expiresAt)) && <>Expires <time dateTime={item.expiresAt}>{new Date(item.expiresAt).toLocaleTimeString()}</time>.</>}
      </p>
      {item.state === 'pending' && (
        <div className="action-card__actions" role="group" aria-label="Confirm or cancel this action">
          <button type="button" className="btn btn--solid" disabled={!canAct} onClick={() => onRespond('confirm')}>Confirm</button>
          <button type="button" className="btn" disabled={!canAct} onClick={() => onRespond('cancel')}>Cancel</button>
        </div>
      )}
      {item.state === 'confirming' && <p role="status">Sending…</p>}
      {settled !== undefined && <p role="status" className="action-card__result">{settled}</p>}
      {item.state === 'failed' && <p role="alert" className="action-card__error">{item.message ?? 'That did not go through.'}</p>}
    </article>
  )
}
