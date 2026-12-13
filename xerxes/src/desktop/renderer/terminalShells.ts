// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { text, type RpcRecord } from './desktopRpc.js'

export interface ShellRow { readonly id: string; readonly running: boolean }
export const USER_SHELL_LABEL = 'User shell'

export const userShells = (terminals: readonly RpcRecord[]): ShellRow[] =>
  terminals
    .filter(r => r.kind === 'pty' && text(r.label) === USER_SHELL_LABEL && r.running === true && typeof r.id === 'string')
    .map(r => ({ id: r.id as string, running: true }))
