// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { BusyInputMode } from '../app/interfaces.js'

export interface BusyInputLabels { readonly enter: string; readonly escape: string; readonly placeholder: string }

const MODE_LABELS: Readonly<Record<string, { readonly enter: string; readonly placeholder: string }>> = {
  steer: { enter: 'steer', placeholder: 'Steer the running turn…' },
  interrupt: { enter: 'interrupt', placeholder: 'Interrupt with a new message…' }
}

export function busyInputLabels(mode: BusyInputMode, queuedCount = 0, editingQueued = false): BusyInputLabels {
  const escape = editingQueued ? 'cancel edit' : queuedCount > 0 ? 'interrupt + clear queue' : 'interrupt'
  return { ...(MODE_LABELS[mode] ?? { enter: 'queue', placeholder: 'Queue a follow-up…' }), escape }
}
