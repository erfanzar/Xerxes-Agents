// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { connectionFailureKind } from './connectionFailure.js'

export function setupReadiness(snap: { cwd: string; connection: string; model: string; error?: string | null }) {
  const online = snap.connection === 'online'
  return {
    workspace: Boolean(snap.cwd),
    runtime: online,
    model: Boolean(snap.model.trim()),
    ready: Boolean(snap.cwd && online && snap.model.trim()),
    runtimeStalled: !online && snap.connection !== 'connecting' && connectionFailureKind(snap.error ?? null) !== 'transport',
  }
}
