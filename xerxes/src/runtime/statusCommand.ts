// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readdir, readFile } from 'node:fs/promises'
import { join } from 'node:path'

import { readJson } from '../core/atomicFs.js'
import { xerxesHome } from '../daemon/paths.js'
import { errResult, formatKvLines, okResult, type CommandResult } from './commandOptions.js'

export interface StatusOptions { readonly directory?: string | undefined }
export type StatusResult = CommandResult

export async function runStatusCommand(options: StatusOptions = {}): Promise<StatusResult> {
  try {
    const base = options.directory ?? xerxesHome()
    const [scheduler, memory, capabilities, telemetry, workspaces] = await Promise.all([
      readdir(join(base, 'scheduler')).then(e => e.length, () => 0),
      readdir(join(base, 'governed-memory')).then(e => e.length, () => 0),
      readJson(join(base, 'capabilities', 'manifests.json')).then(p => (Array.isArray(p) ? p.length : 0)),
      readFile(join(base, 'telemetry', 'events.jsonl'), 'utf8').then(s => s.split('\n').filter(Boolean).length, () => 0),
      readdir(join(base, 'workspaces'), { withFileTypes: true }).then(e => e.filter(d => d.isDirectory()).length, () => 0),
    ])
    return okResult(formatKvLines([
      ['scheduler triggers', scheduler], ['memory records', memory],
      ['capability manifests', capabilities], ['telemetry events', telemetry], ['workspaces', workspaces],
    ]))
  } catch (error) {
    return errResult(error)
  }
}
