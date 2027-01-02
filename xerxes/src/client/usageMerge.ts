// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { parseUsageReport, usageSourceLabel, type ModelUsageView, type UsageProfileView, type UsageReportView } from '../auth/usageView.js'
import { isRecord } from '../hub/protocol.js'
import type { UsageExtras } from './hubStore.js'
import { arr, compactObj, num, rec, str } from './wireSchema.js'

/** Combines `hub.usage` answers across workspaces/runtimes without double-counting shared accounts. Browser-safe. */

const accountKey = (p: UsageProfileView): string => [usageSourceLabel(p.source, p.provider), p.plan ?? '', p.profile].join('\u001f')

function sumModels(a: ModelUsageView, b: ModelUsageView): ModelUsageView {
  return {
    model: a.model, calls: a.calls + b.calls, input: a.input + b.input, output: a.output + b.output,
    cacheRead: a.cacheRead + b.cacheRead, cacheWrite: a.cacheWrite + b.cacheWrite,
    ...compactObj({
      profile: a.profile,
      costUsd: a.costUsd === undefined && b.costUsd === undefined ? undefined : (a.costUsd ?? 0) + (b.costUsd ?? 0),
      costBasis: a.costBasis === 'subscription' && b.costBasis === 'subscription' ? ('subscription' as const) : undefined,
    }),
  }
}

export function mergeUsageReports(reports: readonly UsageReportView[], fetchedAt: number = Date.now()): UsageReportView {
  const profiles = new Map<string, UsageProfileView>()
  const models = new Map<string, ModelUsageView>()
  let modelsSince: number | undefined
  for (const report of reports) {
    for (const p of report.profiles) {
      const k = accountKey(p), known = profiles.get(k)
      if (!known || (p.fetchedAt ?? 0) > (known.fetchedAt ?? 0)) profiles.set(k, p)
    }
    for (const m of report.models ?? []) {
      const k = `${m.profile ?? ''}\u001f${m.model}`, known = models.get(k)
      models.set(k, known ? sumModels(known, m) : m)
    }
    if (report.modelsSince !== undefined) modelsSince = Math.min(modelsSince ?? report.modelsSince, report.modelsSince)
  }
  return {
    fetchedAt: reports.reduce((n, r) => Math.max(n, r.fetchedAt), 0) || fetchedAt,
    profiles: [...profiles.values()],
    ...compactObj({ models: models.size > 0 ? [...models.values()] : undefined, modelsSince }),
  }
}

export function usageExtrasFromResult(result: Readonly<Record<string, unknown>>): UsageExtras | undefined {
  if (!isRecord(result.totals)) return undefined
  const t = result.totals
  return {
    inputTokens: num(t.input) ?? 0, outputTokens: num(t.output) ?? 0,
    ...compactObj({ billableCostUsd: num(t.billable_cost_usd), subscriptionLabel: str(t.subscription_label) }),
    unavailable: arr(result.unavailable_workspaces).filter((id): id is string => typeof id === 'string'),
  }
}

export function usageFromResult(result: Readonly<Record<string, unknown>>): UsageReportView {
  if (Array.isArray(result.by_model)) {
    const report = parseUsageReport({ models: result.by_model, models_since: result.models_since, profiles: result.profiles, fetched_at: Date.now() })
    // Several machines can report the same plan. The model rows are already added up by the Hub.
    return { ...report, profiles: mergeUsageReports([{ fetchedAt: report.fetchedAt, profiles: report.profiles }]).profiles }
  }
  if (Array.isArray(result.reports)) {
    const seen = new Set<string>(), reports: UsageReportView[] = []
    for (const raw of arr(result.reports)) {
      const item = rec(raw), runtime = str(item.runtime_id)
      if (runtime !== undefined) { if (seen.has(runtime)) continue; seen.add(runtime) }
      reports.push(parseUsageReport(item.report ?? item))
    }
    return mergeUsageReports(reports)
  }
  return parseUsageReport(result.report ?? result)
}
