// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { useEffect, useState } from 'react'

import { EMPTY_PULSE, parseNumstat, parseStatusPorcelainV2, type RepoPulse } from '../lib/repoPulse.js'

const TTL_MS = 15_000, TIMEOUT_MS = 700, MAX_CACHE = 64
const pexec = promisify(execFile)
const cache = new Map<string, { at: number; pulse: RepoPulse }>()
const inflight = new Map<string, Promise<RepoPulse>>()

const run = (cwd: string, args: readonly string[]): Promise<string> =>
  pexec('git', ['-C', cwd, ...args], { timeout: TIMEOUT_MS }).then(r => r.stdout, () => '')

const fetchPulse = (cwd: string): Promise<RepoPulse> => {
  const pending = inflight.get(cwd)
  if (pending) return pending
  const next = Promise.all([
    run(cwd, ['status', '--porcelain=v2', '--branch', '--untracked-files=normal']),
    run(cwd, ['diff', '--numstat', 'HEAD'])
  ])
    .then(([status, numstat]) => (status ? { ...EMPTY_PULSE, ...parseStatusPorcelainV2(status), ...parseNumstat(numstat) } : EMPTY_PULSE))
    .finally(() => inflight.delete(cwd))
  inflight.set(cwd, next)
  return next
}

export function useRepoPulse(cwd: string): RepoPulse {
  const [pulse, setPulse] = useState<RepoPulse>(() => cache.get(cwd)?.pulse ?? EMPTY_PULSE)

  useEffect(() => {
    if (!cwd) return
    let cancelled = false
    const tick = async () => {
      const hit = cache.get(cwd)
      if (hit && Date.now() - hit.at < TTL_MS) { if (!cancelled) setPulse(hit.pulse); return }
      const next = await fetchPulse(cwd)
      if (!cache.has(cwd) && cache.size >= MAX_CACHE) cache.delete(cache.keys().next().value!)
      cache.set(cwd, { at: Date.now(), pulse: next })
      if (!cancelled) setPulse(next)
    }
    void tick()
    const id = setInterval(() => void tick(), TTL_MS)
    id.unref?.()
    return () => { cancelled = true; clearInterval(id) }
  }, [cwd])

  return pulse
}
