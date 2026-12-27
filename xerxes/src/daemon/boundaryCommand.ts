// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { DataBoundaryMode } from '../security/boundaryTypes.js'
import { parseDataBoundaryConfig } from '../security/dataBoundary.js'
import { DisclosureLog, renderDisclosures } from '../security/disclosureLog.js'
import { DEFAULT_SOURCE_SESSION, getSourceLog, renderSources, type SourceLog } from '../tools/sourceLog.js'

const MODE_NOTES: Readonly<Record<DataBoundaryMode, string>> = {
  off: 'Data boundary OFF: nothing is gated.',
  private: 'Data boundary PRIVATE: cloud-trust models are refused; only local models may run tools on this workspace.',
  hybrid: 'Data boundary HYBRID: private paths stay local, risky shell commands ask first, inputs are read-only.',
  cloud: 'Data boundary CLOUD: tools and permissions apply, but selected context may leave the machine.',
}
export const BOUNDARY_USAGE =
  'Usage:\n  /boundary                     show the data boundary for this workspace\n  /boundary off|private|hybrid|cloud   switch the mode (off = today\'s behavior)\n  /boundary log [n] [--all]     what left the machine, newest first (this session unless --all)\nPrivate paths: add globs under `private_paths` in .xerxes/data-policy.yaml or runtime.boundary.private_paths.'

export interface BoundaryCommandPorts {
  readonly cwd: string; readonly sessionId?: string; readonly runtime: Record<string, unknown>
  readonly env?: Record<string, string | undefined>; readonly setMode: (mode: DataBoundaryMode) => void; readonly log?: DisclosureLog
}
export interface BoundaryCommandResult { readonly ok: boolean; readonly report: string; readonly mode?: DataBoundaryMode; readonly [key: string]: unknown }

export function boundaryCommand(args: string, ports: BoundaryCommandPorts): BoundaryCommandResult {
  const env = ports.env ?? process.env, words = args.trim().split(/\s+/).filter(Boolean), action = (words[0] ?? 'status').toLowerCase()
  if (action === 'help') return { ok: true, report: BOUNDARY_USAGE }
  if (action === 'status') {
    try {
      const cfg = parseDataBoundaryConfig(ports.runtime, env, { root: ports.cwd })
      const lines = [
        `Data boundary: ${cfg.mode.toUpperCase()}${env.XERXES_DATA_BOUNDARY?.trim() ? ' (set by XERXES_DATA_BOUNDARY)' : ''}`,
        ...(cfg.mode === 'off'
          ? ['Nothing is gated; Xerxes behaves as it always has. Turn it on with /boundary hybrid or /boundary private.']
          : [`Outbound approval: ${cfg.approveOutbound}`, `Inputs read-only: ${cfg.readOnlyInputs ? `yes (write new files or into ${cfg.outputDir}/)` : 'no'}`, `Private paths: ${cfg.privatePaths.length ? cfg.privatePaths.join(', ') : 'none (add private_paths in .xerxes/data-policy.yaml)'}`,
            `Private folders: ${cfg.privateFolders.length ? `${cfg.privateFolders.join(', ')} (no cloud model opens them, in any mode)` : 'none (add one in Desktop, or to runtime.private_folders)'}`,
            ...(cfg.askSensitive ? ['Sensitive files: the cloud model asks before it reads one (set runtime.sensitive_files to allow to turn this off)'] : [])]),
      ]
      return { ok: true, report: lines.join('\n'), mode: cfg.mode }
    } catch (error) { return { ok: false, report: `Data boundary settings are invalid: ${error instanceof Error ? error.message : String(error)}` } }
  }
  if (Object.hasOwn(MODE_NOTES, action)) {
    if (words.length > 1) return { ok: false, report: BOUNDARY_USAGE }
    const mode = action as DataBoundaryMode, override = env.XERXES_DATA_BOUNDARY?.trim()
    if (override && override.toLowerCase() !== mode) return { ok: false, report: `XERXES_DATA_BOUNDARY=${override} overrides the setting; unset it to switch with /boundary.` }
    ports.setMode(mode)
    return { ok: true, report: MODE_NOTES[mode], mode }
  }
  if (action === 'log') {
    const rest = words.slice(1), all = rest.includes('--all'), countWord = rest.find(w => /^\d+$/.test(w))
    if (rest.some(w => w !== '--all' && w !== countWord)) return { ok: false, report: BOUNDARY_USAGE }
    const limit = countWord === undefined ? 20 : Math.min(200, Math.max(1, Number(countWord)))
    const records = (ports.log ?? new DisclosureLog()).read({ limit, ...(all || ports.sessionId === undefined ? {} : { sessionId: ports.sessionId }) })
    return { ok: true, report: renderDisclosures(records), count: records.length }
  }
  return { ok: false, report: BOUNDARY_USAGE }
}

export function sourcesCommand(args: string, sessionId: string | undefined, log: SourceLog = getSourceLog()): BoundaryCommandResult {
  const action = args.trim().toLowerCase(), id = sessionId ?? DEFAULT_SOURCE_SESSION
  if (action === 'clear') { log.clear(id); return { ok: true, report: 'Cleared the recorded sources for this session.' } }
  if (action && action !== 'list') return { ok: false, report: 'Usage: /sources [list|clear]' }
  const list = log.list(id)
  return { ok: true, report: renderSources(list), count: list.length }
}
