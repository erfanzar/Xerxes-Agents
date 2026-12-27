// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { BoundaryPermissionPort } from './dataBoundary.js'

/** The data boundary for a run in this folder, by the settings of this process. */
export type RunBoundaryProvider = (cwd: string) => BoundaryPermissionPort | undefined

let provider: RunBoundaryProvider | undefined

/**
 * Chats and their agents bring their own boundary. Any other run (a side question, a swarm worker, a command-line
 * task) gets this one, so none of them reads a private folder because its caller did not think of it.
 */
export function setRunBoundary(next: RunBoundaryProvider | undefined): void { provider = next }
export const runBoundary: RunBoundaryProvider = cwd => provider?.(cwd)
