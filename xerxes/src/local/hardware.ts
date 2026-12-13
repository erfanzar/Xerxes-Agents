// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { totalmem } from 'node:os'

import { spawnCaptured, tryRunStdout } from './shared.js'

const MIB = 1024 * 1024, PROBE_TIMEOUT_MS = 5000

export interface CommandResult { readonly exitCode: number; readonly stdout: string }
export interface HardwarePorts {
  run(argv: string[]): Promise<CommandResult>; totalMemBytes(): number
  readonly platform: NodeJS.Platform; readonly arch: string
}
export type GpuVendor = 'apple' | 'nvidia' | 'none'
export interface GpuInfo { readonly vendor: GpuVendor; readonly name?: string; readonly vramBytes?: number }
export interface HardwareProfile {
  readonly platform: NodeJS.Platform; readonly arch: string; readonly totalMemBytes: number
  readonly appleSilicon: boolean; readonly gpu: GpuInfo
}

export function parseNvidiaSmi(stdout: string): { name: string; vramBytes: number } | undefined {
  let best: { name: string; vramBytes: number } | undefined
  for (const line of stdout.split('\n')) {
    const comma = line.lastIndexOf(',')
    if (comma <= 0) continue
    const name = line.slice(0, comma).trim(), mib = Number.parseInt(line.slice(comma + 1).trim(), 10)
    if (name === '' || !Number.isFinite(mib) || mib <= 0) continue
    const vramBytes = mib * MIB
    if (best === undefined || vramBytes > best.vramBytes) best = { name, vramBytes }
  }
  return best
}

export async function probeHardware(ports: HardwarePorts): Promise<HardwareProfile> {
  const { platform, arch } = ports
  let totalMemBytes = ports.totalMemBytes(), appleSilicon = false, gpu: GpuInfo = { vendor: 'none' }
  if (platform === 'darwin') {
    const memText = await tryRunStdout(ports.run, ['sysctl', '-n', 'hw.memsize'])
    if (memText !== undefined && /^\d+$/.test(memText)) {
      const parsed = Number(memText)
      if (Number.isSafeInteger(parsed) && parsed > 0) totalMemBytes = parsed
    }
    const brand = await tryRunStdout(ports.run, ['sysctl', '-n', 'machdep.cpu.brand_string'])
    appleSilicon = brand !== undefined ? /^Apple M/i.test(brand) : arch === 'arm64'
    if (appleSilicon) gpu = { vendor: 'apple', ...(brand === undefined ? {} : { name: brand }) }
  } else {
    const smi = await tryRunStdout(ports.run, ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'])
    const found = smi === undefined ? undefined : parseNvidiaSmi(smi)
    if (found !== undefined) gpu = { vendor: 'nvidia', name: found.name, vramBytes: found.vramBytes }
  }
  return { platform, arch, totalMemBytes, appleSilicon, gpu }
}

export const systemHardwarePorts = (): HardwarePorts => ({
  async run(argv) {
    try { const { exitCode, stdout } = await spawnCaptured(argv, PROBE_TIMEOUT_MS); return { exitCode, stdout } }
    catch { return { exitCode: 127, stdout: '' } }
  },
  totalMemBytes: () => totalmem(), platform: process.platform, arch: process.arch,
})
