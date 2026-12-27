// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Under a reply that used private files: exactly what of them the cloud model got. */

import { memo, type ReactElement } from 'react'

import { sentSummary, type SentToCloud as Sent } from '../../client/sentToCloud.js'
import { Icon } from './Icon.js'
import { localMachineLabel } from './runModeView.js'

export const SentToCloud = memo(function SentToCloud({ sent }: { sent: readonly Sent[] }): ReactElement {
  const answers = sent.filter(s => !s.file && s.text), line = <><Icon name="shield" size={13} /><span>{sentSummary(sent)}</span></>
  if (!answers.length) return <p className="sentcloud sentcloud__line">{line}</p>
  return <details className="sentcloud">
    <summary className="sentcloud__line">{line}<Icon name="caretDown" size={10} /></summary>
    <ul className="sentcloud__list">{answers.map((s, i) => <li key={i}>
      {s.title && <strong>{s.title}</strong>}
      <pre>{s.text}</pre>
      {s.kept > 0 && <p>The rest of this answer stayed on {localMachineLabel()}.</p>}
    </li>)}</ul>
  </details>
})
