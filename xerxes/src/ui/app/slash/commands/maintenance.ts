// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { NO_CONFIRM_DESTRUCTIVE } from '../../../config/env.js'
import type { SlashCommand } from '../types.js'
import { confirmAction, rpcCall } from './helpers.js'

interface WipeResponse { ok?: boolean; error?: string; removed?: { bytes?: number; files?: number } }

const formatWipeBytes = (bytes: number): string => {
  if (bytes < 1024) return `${bytes} B`
  const units = ['KiB', 'MiB', 'GiB']
  let value = bytes / 1024, idx = 0
  while (value >= 1024 && idx < units.length - 1) { value /= 1024; idx += 1 }
  return `${value.toFixed(value >= 10 ? 0 : 1)} ${units[idx]}`
}

const wipeCommand = (name: string, help: string, rpc: string, title: string, detail: string, doneLabel: string): SlashCommand => ({
  name, help,
  run: (_arg, ctx) => confirmAction({
    confirmLabel: 'Yes, wipe it', danger: true, detail, title,
    onConfirm: () => rpcCall<WipeResponse>(ctx, rpc, {}, r => {
      if (!r.ok) return ctx.transcript.sys(`could not ${doneLabel}: ${r.error ?? 'unknown error'}`)
      ctx.transcript.sys(`${doneLabel}: ${r.removed?.files ?? 0} file(s), ${formatWipeBytes(r.removed?.bytes ?? 0)} removed`)
    })
  }, NO_CONFIRM_DESTRUCTIVE)
})

export const maintenanceCommands: SlashCommand[] = [
  wipeCommand('remove-memory', 'globally wipe all Xerxes agent memory (global, project, and SQLite stores)', 'daemon.wipe_memory', 'Wipe ALL Xerxes memory?', 'This permanently deletes every Xerxes memory store — global and per-project agent memory, plus the SQLite memory databases — for every session. It cannot be undone.', 'memory wiped'),
  wipeCommand('remove-history', 'globally wipe all saved chat history and snapshots', 'daemon.wipe_history', 'Wipe ALL chat history?', 'This permanently deletes every saved session transcript, the search index, and all snapshots. Open sessions keep running but their saved history is gone. It cannot be undone.', 'history wiped')
]
