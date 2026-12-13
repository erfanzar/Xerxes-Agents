// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { memo, useEffect, useState, type ReactElement } from 'react'
import { pageIsInactive, subscribePerfPaused } from './pageVisibility.js'

export interface ElapsedClockProps {
  readonly active: boolean; readonly since?: number | null | undefined; readonly baseSeconds: number
  readonly format: (seconds: number) => string; readonly className?: string | undefined
}

export const ElapsedClock = memo(function ElapsedClock({ active, since, baseSeconds, format, className }: ElapsedClockProps): ReactElement {
  const [now, setNow] = useState<number>(() => Date.now())
  useEffect(() => {
    if (!active || since == null) return
    const tick = (): void => { if (!pageIsInactive()) setNow(Date.now()) }
    setNow(Date.now())
    const timer = setInterval(tick, 1_000), unsub = subscribePerfPaused(tick)
    return () => { clearInterval(timer); unsub() }
  }, [active, since])
  const seconds = !active || since == null ? baseSeconds : Math.max(baseSeconds, Math.floor((now - since) / 1000))
  return <span className={className}>{format(seconds)}</span>
})
