// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { CommandResult, HardwareProfile } from './hardware.js'
import { tryRunStdout } from './shared.js'

const GIB = 1024 ** 3, MIB = 1024 ** 2, WINDOW_STEP = 1024
export const FIT_RESERVE_BYTES = 1 * GIB, FIT_CACHE_SHARE = 0.5, MIN_FIT_WINDOW = 4096

export interface WindowFitInput { readonly freeBytes: number; readonly weightsBytes: number; readonly kvBytesPerToken: number; readonly maxWindow: number }
export type WindowFit = { readonly fits: true; readonly ctxSize: number } | { readonly fits: false; readonly ctxSize: number }

export function fitWindow(input: WindowFitInput): WindowFit {
  const spare = (input.freeBytes - input.weightsBytes - FIT_RESERVE_BYTES) * FIT_CACHE_SHARE
  if (spare < 0) return { fits: false, ctxSize: Math.min(MIN_FIT_WINDOW, input.maxWindow) }
  const tokens = input.kvBytesPerToken > 0 ? spare / input.kvBytesPerToken : Number.POSITIVE_INFINITY
  const window = Math.min(input.maxWindow, Math.floor(tokens / WINDOW_STEP) * WINDOW_STEP)
  return window < MIN_FIT_WINDOW
    ? { fits: false, ctxSize: Math.min(MIN_FIT_WINDOW, input.maxWindow) }
    : { fits: true, ctxSize: window }
}

export async function freeMemoryBytes(hw: HardwareProfile, run: (argv: string[]) => Promise<CommandResult>): Promise<number | undefined> {
  if (hw.gpu.vendor === 'nvidia') {
    const smi = await tryRunStdout(run, ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'])
    const free = smi?.split('\n').map(l => Number.parseInt(l.trim(), 10)).filter(v => Number.isFinite(v) && v > 0)
    return free && free.length > 0 ? Math.max(...free) * MIB : undefined
  }
  if (hw.platform === 'darwin') {
    const text = await tryRunStdout(run, ['vm_stat'])
    return text === undefined ? undefined : parseVmStat(text)
  }
  if (hw.platform === 'linux') {
    const text = await tryRunStdout(run, ['cat', '/proc/meminfo'])
    const m = text === undefined ? undefined : /^MemAvailable:\s+(\d+)\s+kB$/m.exec(text)
    return m ? Number(m[1]) * 1024 : undefined
  }
  return undefined
}

export function parseVmStat(text: string): number | undefined {
  const pageSize = /page size of (\d+) bytes/.exec(text)
  if (!pageSize) return undefined
  let pages = 0, found = false
  for (const name of ['free', 'inactive', 'speculative', 'purgeable']) {
    const m = new RegExp(`^Pages ${name}:\\s+(\\d+)\\.`, 'm').exec(text)
    if (m) { pages += Number(m[1]); found = true }
  }
  return found ? pages * Number(pageSize[1]) : undefined
}
