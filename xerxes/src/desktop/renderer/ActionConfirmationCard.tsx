// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement } from 'react'
import { DecisionEdge } from './DecisionEdge.js'
import { Icon } from './Icon.js'
import { supervisorAction } from './supervisorAction.js'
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
  const { title, detail, run, script, shortened } = supervisorAction(item)
  const settled = SETTLED[item.state], titleId = `action-card-${item.id}`
  const preview = item.runPreview, pending = item.state === 'pending'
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
    <article className="action-card" data-action={run ? 'run' : item.tool} aria-labelledby={titleId} data-state={item.state}>
      {pending && canAct && <DecisionEdge />}
      <div className="action-card__head">
        <span className="action-card__icon"><Icon name={item.tool === 'risk.execute' ? 'warning' : run ? 'terminal' : 'shield'} size={17} /></span>
        <h3 id={titleId} className="action-card__title">{title}{pending ? '?' : ''}</h3>
        {targets}
      </div>
      {run ? <div className="action-card__command">
        <div className="action-card__context">
          <span>{preview ? script ? 'Script' : 'Command and arguments' : 'Command summary'}</span>
          {preview?.cwd && <span><Icon name="folder" size={13} />{preview.cwd}</span>}
        </div>
        <pre tabIndex={0} aria-label="Proposed command"><code>{detail}</code></pre>
      </div> : <p className="action-card__summary">{detail}</p>}
      {shortened && <p className="action-card__warning">This preview is shortened. Review the full action before approving.</p>}
      {pending && <div className="action-card__footer">
        <div className="action-card__meta">
          <span>{canAct ? 'Nothing runs until you confirm.' : 'Reconnect to confirm or cancel.'}</span>
          {item.requestedBy && <span>Requested by {item.requestedBy}</span>}
          {item.expiresAt && Number.isFinite(Date.parse(item.expiresAt)) && <span>Expires <time dateTime={item.expiresAt}>{new Date(item.expiresAt).toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' })}</time></span>}
        </div>
        <div className="action-card__actions" role="group" aria-label="Confirm or cancel this action">
          <button type="button" className="btn" disabled={!canAct} onClick={() => onRespond('cancel')}>Cancel</button>
          <button type="button" className="btn btn--solid" disabled={!canAct} onClick={() => onRespond('confirm')}>{run ? script ? 'Run script' : 'Run command' : 'Confirm'}</button>
        </div>
      </div>}
      {item.state === 'confirming' && <p role="status">Sending…</p>}
      {settled !== undefined && <p role="status" className="action-card__result">{settled}</p>}
      {item.state === 'failed' && <p role="alert" className="action-card__error">{item.message ?? 'That did not go through.'}</p>}
    </article>
  )
}
