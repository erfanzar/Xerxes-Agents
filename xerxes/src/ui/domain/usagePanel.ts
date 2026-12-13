// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import {
  compactTokens, costLabel, modelUsageSummary, resetIn, sessionUsageRows,
  usageSourceLabel, usd, windowLabel, windowNote, type UsageReportView
} from '../../auth/usageView.js'
import { compactObj } from '../../client/wireSchema.js'
import type { PanelSection } from '../types.js'

export function usagePanelSections(report: UsageReportView, now = Date.now()): PanelSection[] {
  const sections: PanelSection[] = []
  const s = report.session
  if (s) {
    const cost = s.costBasis === 'subscription' ? 'Included in plan' : s.costUsd !== undefined ? `$${s.costUsd.toFixed(s.costUsd < 0.01 ? 4 : 2)}` : undefined
    sections.push({
      heading: { label: 'This session', notes: s.model ? [s.model] : [], state: 'active', ...compactObj({ right: cost }) },
      rows: sessionUsageRows(s).filter(([label]) => label !== 'Cost'),
      ...compactObj({
        meters: s.contextMax > 0 ? [{ label: 'Context', percent: (s.contextUsed / s.contextMax) * 100, note: `${compactTokens(s.contextUsed)} / ${compactTokens(s.contextMax)}` }] : undefined
      })
    })
  }

  if (!report.profiles.length) {
    sections.push({ title: 'Plans & keys', text: 'No provider profiles imported yet. Add one with /provider.' })
    return withModelSpend(sections, report)
  }

  sections.push({ title: 'Plans & keys', count: String(report.profiles.length) })
  for (const p of report.profiles) {
    const notes = [usageSourceLabel(p.source, p.provider), p.plan].filter((n): n is string => Boolean(n))
    const right = p.balance ?? (p.status === 'unsupported' ? 'no limits published' : p.status === 'error' ? 'unavailable' : undefined)
    sections.push({
      heading: {
        label: p.label, notes: [notes.join(' · ')].filter(Boolean),
        state: p.status === 'error' ? 'failed' : p.active ? 'active' : 'idle',
        ...compactObj({ right: right || undefined })
      },
      meters: p.windows.map(w => {
        const reset = resetIn(w, p.fetchedAt, now), note = windowNote(w)
        return { label: windowLabel(w), percent: w.usedPercent, ...compactObj({ note: note || undefined, right: reset ? `resets in ${reset}` : undefined }) }
      }),
      ...compactObj({
        rows: p.facts?.length ? p.facts.map(f => [f.label, f.value] as [string, string]) : undefined,
        text: p.status === 'error' && p.message ? p.message : undefined
      })
    })
  }
  return withModelSpend(sections, report)
}

function withModelSpend(sections: PanelSection[], report: UsageReportView): PanelSection[] {
  const models = report.models
  if (!models) return sections
  if (!models.length) { sections.push({ title: 'By model · last 30 days', text: 'No model calls recorded yet.' }); return sections }
  const priced = models.filter(m => m.costUsd !== undefined && m.costBasis !== 'subscription')
  const total = priced.reduce((sum, m) => sum + (m.costUsd ?? 0), 0)
  const ordered = [...models].sort((a, b) => (b.costUsd ?? -1) - (a.costUsd ?? -1) || b.input + b.output - (a.input + a.output))
  sections.push({
    heading: { label: 'By model', notes: ['last 30 days'], state: 'idle', ...compactObj({ right: priced.length ? usd(total) : undefined }) },
    rows: ordered.map(m => [m.model, `${costLabel(m.costUsd, m.costBasis)} · ${modelUsageSummary(m)}`] as [string, string])
  })
  return sections
}
