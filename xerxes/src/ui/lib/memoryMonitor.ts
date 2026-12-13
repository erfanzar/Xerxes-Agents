// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { getHeapStatistics } from 'node:v8'
import { type HeapDumpResult, performHeapDump } from './memory.js'

export type MemoryLevel = 'critical' | 'high' | 'normal'
export interface MemorySnapshot { heapUsed: number; level: MemoryLevel; rss: number }
export interface MemoryMonitorOptions {
  criticalBytes?: number; highBytes?: number; intervalMs?: number
  onCritical?: (snap: MemorySnapshot, dump: HeapDumpResult | null) => void
  onHigh?: (snap: MemorySnapshot, dump: HeapDumpResult | null) => void
  onWarn?: (snap: MemorySnapshot) => void; warnBytes?: number
}

const GB = 1024 ** 3, MB = 1024 ** 2
let releaseCaches: ((level: 'all' | 'half') => unknown) | null = null
let releaseCachesPromise: Promise<(level: 'all' | 'half') => unknown> | null = null

function resolveThresholds(criticalBytes?: number, highBytes?: number) {
  let limit = 0
  try { limit = getHeapStatistics().heap_size_limit || 0 } catch { /* ignore */ }
  const ceiling = limit > 0 ? limit : 8 * GB
  const critical = criticalBytes ?? Math.max(2 * GB, Math.round(ceiling * 0.88))
  return { critical, high: highBytes ?? Math.max(GB, Math.min(critical - 256 * MB, Math.round(ceiling * 0.7))) }
}

async function ensureReleaseCaches(): Promise<(level: 'all' | 'half') => unknown> {
  if (releaseCaches) return releaseCaches
  return (releaseCachesPromise ??= import('./terminalRuntime.opentui.js')
    .then(m => (releaseCaches = m.releaseTerminalCaches))
    .catch(err => { releaseCachesPromise = null; throw err }))
}

export function startMemoryMonitor({ criticalBytes, highBytes, intervalMs = 10_000, onCritical, onHigh, onWarn, warnBytes = 600 * MB }: MemoryMonitorOptions = {}): () => void {
  const { critical, high } = resolveThresholds(criticalBytes, highBytes)
  const dumped = new Set<Exclude<MemoryLevel, 'normal'>>(), inFlight = new Set<Exclude<MemoryLevel, 'normal'>>()
  const cooldownParsed = Number(process.env.XERXES_AUTO_HEAPDUMP_COOLDOWN_MS?.trim() || NaN)
  const cooldownMs = Number.isFinite(cooldownParsed) && cooldownParsed >= 0 ? cooldownParsed : 600_000
  let lastHeap = -1, warned = false, lastAutoDumpAt = 0

  const tick = async () => {
    const { heapUsed, rss } = process.memoryUsage()
    if (heapUsed < high && lastHeap >= 0) {
      if (!warned && heapUsed >= warnBytes && heapUsed - lastHeap >= 150 * MB) { warned = true; onWarn?.({ heapUsed, level: 'normal', rss }) }
      else if (heapUsed < warnBytes) warned = false
    }
    lastHeap = heapUsed
    const level: MemoryLevel = heapUsed >= critical ? 'critical' : heapUsed >= high ? 'high' : 'normal'
    if (level === 'normal') { dumped.clear(); return }
    if (dumped.has(level) || inFlight.has(level) || Date.now() - lastAutoDumpAt < cooldownMs) return
    inFlight.add(level); lastAutoDumpAt = Date.now()
    try {
      try { (await ensureReleaseCaches())(level === 'critical' ? 'all' : 'half') } catch { /* best-effort */ }
      dumped.add(level)
      const dump = await performHeapDump(level === 'critical' ? 'auto-critical' : 'auto-high').catch(() => null)
      ;(level === 'critical' ? onCritical : onHigh)?.({ heapUsed, level, rss }, dump)
    } finally { inFlight.delete(level) }
  }

  const handle = setInterval(() => void tick(), intervalMs)
  handle.unref?.()
  return () => clearInterval(handle)
}
