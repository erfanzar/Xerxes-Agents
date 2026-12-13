// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { UsageReportCache } from '../auth/usageReport.js'
import type { ProfileStore, ProviderProfile } from '../bridge/profiles.js'
import { chooseFailover, failoverFamily, type FailoverSettings } from '../runtime/accountFailover.js'
import { profileAcceptsModel } from './sessionProvider.js'

export type FailoverReason = 'preflight' | 'quota'
export interface FailoverOutcome { readonly from: string; readonly to: string; readonly reason: string }
interface UsageRow { readonly profile: string; readonly status: string; readonly windows: readonly { readonly usedPercent: number }[] }
export interface AccountFailoverDeps {
  readonly profiles: Pick<ProfileStore, 'get' | 'list' | 'active'>
  readonly settings: () => FailoverSettings
  readonly usage?: (profiles: readonly ProviderProfile[], refresh: boolean) => Promise<readonly UsageRow[]>
}

export function createAccountFailover(deps: AccountFailoverDeps) {
  let cache: UsageReportCache | undefined
  const readUsage = deps.usage ?? (async (profiles: readonly ProviderProfile[], refresh: boolean) => {
    const { buildUsageReport, UsageReportCache: Cache } = await import('../auth/usageReport.js')
    return buildUsageReport(profiles, { cache: cache ??= new Cache(), refresh })
  })
  return async (session: { metadata: Record<string, unknown> }, model: string, reason: FailoverReason): Promise<FailoverOutcome | undefined> => {
    const settings = deps.settings()
    if (!settings.enabled) return undefined
    const pinned = session.metadata.provider_profile
    const current = typeof pinned === 'string' && pinned ? deps.profiles.get(pinned) : deps.profiles.active()
    const family = current ? failoverFamily(current.provider) : undefined
    if (!current || !family) return undefined
    const siblings = deps.profiles.list().filter(p => failoverFamily(p.provider) === family && profileAcceptsModel(p, model))
    if (siblings.length < 2 || !siblings.some(p => p.name === current.name)) return undefined
    const report = await readUsage(siblings, reason === 'quota')
    const peak = (name: string): number | undefined => {
      const row = report.find(e => e.profile === name)
      return row?.status === 'ok' && row.windows.length ? Math.max(...row.windows.map(w => w.usedPercent)) : undefined
    }
    const currentPeak = peak(current.name)
    if (reason === 'preflight' && (currentPeak === undefined || currentPeak < settings.threshold)) return undefined
    const choice = chooseFailover(current, siblings.map(p => ({ name: p.name, provider: p.provider, peakUsed: peak(p.name) })), settings.threshold)
    if (!choice) return undefined
    session.metadata.provider_profile = choice.to
    return {
      from: current.name, to: choice.to,
      reason: reason === 'quota'
        ? `${current.name} hit its usage limit; ${choice.to} is at ${Math.round(choice.peakUsed)}%`
        : `${current.name} is at ${Math.round(currentPeak ?? 0)}% of its limit; ${choice.to} is at ${Math.round(choice.peakUsed)}%`,
    }
  }
}
