// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { CommandResult, HardwareProfile } from './hardware.js'
import { tryRunStdout } from './shared.js'

const MIB = 1024 ** 2
export const FIT_RESERVE_BYTES = 1024 * MIB, MIN_FIT_WINDOW = 32_768
// A GPU's own memory is mostly the model's; memory shared with the OS and apps gets about half.
export const DEDICATED_MEMORY_SHARE = 0.9, SHARED_MEMORY_SHARE = 0.55

export interface ModelMemory { readonly poolBytes: number; readonly budgetBytes: number; readonly pool: 'GPU memory' | 'memory' }

/** What a local model and its cache may plan on, from total memory so the window is the same on every start. */
export function modelMemory(hw: HardwareProfile): ModelMemory {
  if (hw.gpu.vendor === 'nvidia' && hw.gpu.vramBytes !== undefined) {
    return { poolBytes: hw.gpu.vramBytes, budgetBytes: hw.gpu.vramBytes * DEDICATED_MEMORY_SHARE, pool: 'GPU memory' }
  }
  return { poolBytes: hw.totalMemBytes, budgetBytes: hw.totalMemBytes * SHARED_MEMORY_SHARE, pool: 'memory' }
}

export interface WindowFitInput {
  readonly budgetBytes: number; readonly freeBytes?: number
  readonly weightsBytes: number; readonly kvBytesPerToken: number; readonly maxWindow: number
  /** Weights mapped from the file in memory shared with the OS: free memory counts their cached pages already, so it only has to hold the cache. */
  readonly mappedWeights?: boolean
}
/** `target` is what the budget allows; `ctxSize` is smaller only when free memory is short now, and never under the floor. */
export interface WindowFit { readonly fits: boolean; readonly ctxSize: number; readonly target: number }

export function fitWindow(input: WindowFitInput): WindowFit {
  const floor = Math.min(MIN_FIT_WINDOW, input.maxWindow)
  const tokensFor = (bytes: number, weights: number) => {
    const spare = bytes - weights - FIT_RESERVE_BYTES
    return spare < 0 ? -1 : input.kvBytesPerToken > 0 ? spare / input.kvBytesPerToken : Number.POSITIVE_INFINITY
  }
  const target = windowStep(tokensFor(input.budgetBytes, input.weightsBytes), floor, input.maxWindow)
  if (input.freeBytes === undefined) return { fits: true, ctxSize: target, target }
  const freeTokens = tokensFor(input.freeBytes, input.mappedWeights === true ? 0 : input.weightsBytes), ctxSize = Math.min(target, windowStep(freeTokens, floor, input.maxWindow))
  return { fits: freeTokens >= ctxSize, ctxSize, target }
}

/** The largest of floor, 2x floor, 4x floor… (or the model's own window) that holds `tokens`; the floor when none does. */
function windowStep(tokens: number, floor: number, max: number): number {
  if (tokens >= max) return max
  let window = floor
  while (window * 2 <= tokens && window * 2 <= max) window *= 2
  return window
}

const MODEL_SERVER = /(?:^|\/)(llama-server|mlx_lm\.server|ollama)(?=\s|$)|-m\s+(mlx_lm)\.server\b/

/** Model servers in a `ps -axo pid=,args=` listing, as "llama-server (pid 2301)". */
export function parseModelServers(text: string): string[] {
  const found: string[] = []
  for (const line of text.split('\n')) {
    const m = /^\s*(\d+)\s+(.+)$/.exec(line), name = m === null ? undefined : MODEL_SERVER.exec(m[2]!)
    if (m && name) found.push(`${name[1] ?? `${name[2]}.server`} (pid ${m[1]})`)
  }
  return found
}

export async function runningModelServers(run: (argv: string[]) => Promise<CommandResult>): Promise<string[]> {
  const text = await tryRunStdout(run, ['ps', '-axo', 'pid=,args='])
  return text === undefined ? [] : parseModelServers(text)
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
