// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { statfs } from 'node:fs/promises'
import { cpus, freemem, totalmem } from 'node:os'

import { parseVmStat } from '../local/memoryFit.js'

export interface MachineUsage { readonly used: number; readonly total: number }
export interface MachineStats { readonly cpu_percent: number | null; readonly memory: MachineUsage; readonly disk: MachineUsage | null }
interface CpuSample { readonly at: number; readonly busy: number; readonly total: number }

const SAMPLE_MS = 250, STALE_MS = 60_000

function sampleCpu(): CpuSample {
  let busy = 0, total = 0
  for (const { times } of cpus()) { const all = times.user + times.nice + times.sys + times.idle + times.irq; total += all; busy += all - times.idle }
  return { at: Date.now(), busy, total }
}

/** Load since the previous call; a first or long-idle call takes its own short sample. */
export function createCpuMeter(sample: () => CpuSample = sampleCpu, wait: (ms: number) => Promise<void> = ms => Bun.sleep(ms)): () => Promise<number | null> {
  let previous: CpuSample | undefined, last: number | null = null
  return async () => {
    let next = sample()
    if (previous && last !== null && next.at - previous.at < SAMPLE_MS) return last
    if (!previous || next.at - previous.at > STALE_MS) { previous = next; await wait(SAMPLE_MS); next = sample() }
    const elapsed = next.total - previous.total
    last = elapsed > 0 ? Math.max(0, Math.min(100, Math.round((next.busy - previous.busy) / elapsed * 100))) : last
    previous = next
    return last
  }
}

/** `freemem()` ignores reclaimable cache on macOS and Linux, which would show a healthy machine as full. */
async function availableMemory(): Promise<number> {
  try {
    if (process.platform === 'darwin') {
      const proc = Bun.spawn(['/usr/bin/vm_stat'], { stdin: 'ignore', stdout: 'pipe', stderr: 'ignore', timeout: 2000 })
      return parseVmStat(await new Response(proc.stdout).text()) ?? freemem()
    }
    if (process.platform === 'linux') {
      const kb = /^MemAvailable:\s+(\d+)\s+kB$/m.exec(await Bun.file('/proc/meminfo').text())?.[1]
      if (kb) return Number(kb) * 1024
    }
  } catch { /* fall back to the portable reading */ }
  return freemem()
}

async function diskUsage(directory: string): Promise<MachineUsage | null> {
  try { const fs = await statfs(directory), total = fs.blocks * fs.bsize; return { used: total - fs.bavail * fs.bsize, total } }
  catch { return null }
}

const cpuPercent = createCpuMeter()

/** Usage of the machine running this daemon; the disk is the one holding `directory`. */
export async function machineStats(directory: string): Promise<MachineStats> {
  const [cpu_percent, available, disk] = await Promise.all([cpuPercent(), availableMemory(), diskUsage(directory)])
  const total = totalmem()
  return { cpu_percent, memory: { used: Math.max(0, total - available), total }, disk }
}
