// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
//
// What the composer promises while a turn is running.
//
// The composer used to say "Queue a follow-up…" and "Enter queue" no matter what
// `display.busy_input_mode` was set to, while the default mode is `steer` — so
// pressing Enter injected the message into the running turn and the interface
// said it had been held for later. Typing something to redirect the agent and
// being told it was queued is indistinguishable from steering not working, and it
// also hid the real fallback: when a steer is rejected the text genuinely is
// queued, and nothing in the label changed to say so.

import type { BusyInputMode } from '../app/interfaces.js'

export interface BusyInputLabels {
  /** What Enter does, for the footer hint. */
  readonly enter: string
  /** What Escape does when nothing is queued yet. */
  readonly escape: string
  readonly placeholder: string
}

/**
 * Labels for the active busy-input mode.
 *
 * `queuedCount` and `editingQueued` matter only for Escape, and must mirror the
 * handler's precedence (useInputHandlers): while a queued message is being
 * edited Esc cancels that edit; otherwise Esc interrupts the turn and, when
 * follow-ups are held, clears them too. "clear queue" alone hid the interrupt.
 */
export function busyInputLabels(mode: BusyInputMode, queuedCount = 0, editingQueued = false): BusyInputLabels {
  const escape = editingQueued ? 'cancel edit' : queuedCount > 0 ? 'interrupt + clear queue' : 'interrupt'
  if (mode === 'steer') {
    return {
      placeholder: 'Steer the running turn…',
      enter: 'steer',
      escape,
    }
  }
  if (mode === 'interrupt') {
    return {
      placeholder: 'Interrupt with a new message…',
      enter: 'interrupt',
      escape,
    }
  }
  return {
    placeholder: 'Queue a follow-up…',
    enter: 'queue',
    escape,
  }
}
