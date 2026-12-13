// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage, isRecord } from '../core/parse.js'

export interface WorkflowPreflightRequest { readonly isolation?: 'worktree'; readonly profile?: string; readonly model?: string }
export interface WorkflowPreflightPlan { readonly expected?: number; readonly requests: readonly WorkflowPreflightRequest[] }
type Observation<T> = T | Promise<T>
export interface WorkflowPreflightPorts {
  readonly worktreeAvailable?: () => Observation<boolean>
  readonly resolveModel?: (profile?: string, model?: string) => Observation<'ok' | string>
  readonly quota?: () => Observation<{ readonly exhausted: boolean; readonly detail: string } | undefined>
}
export interface WorkflowPreflightResult { readonly ok: boolean; readonly problems: readonly string[]; readonly notes: readonly string[]; readonly checked: number }

const TOKEN_RE = /\/\/[^\n]*|\/\*[\s\S]*?\*\/|"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'|`(?:\\[\s\S]|[^`\\])*`|[A-Za-z_$][\w$]*|[^\s]/g
const PREFLIGHT_KEYS = new Set(['isolation', 'model', 'profile', 'provider_profile'])

export async function preflightWorkflow(plan: WorkflowPreflightPlan, ports: WorkflowPreflightPorts): Promise<WorkflowPreflightResult> {
  const problems: string[] = [], notes: string[] = []
  let checked = 0
  if (plan.expected !== undefined && (!Number.isSafeInteger(plan.expected) || plan.expected < 1)) {
    problems.push('expect_agents must be a positive integer before starting a workflow.')
  }
  if (plan.requests.some(r => r.isolation === 'worktree')) {
    if (!ports.worktreeAvailable) notes.push('Skipped worktree adapter check: the host did not supply worktreeAvailable; configure this preflight port to verify isolation before starting.')
    else {
      checked += 1
      try {
        if (!await ports.worktreeAvailable()) problems.push('Worktree isolation was requested, but no native worktree adapter is configured. Configure a worktree adapter or remove isolation: "worktree" before starting any agents.')
      } catch (err) { problems.push(`Cannot check the worktree adapter: ${errorMessage(err)}. Restore the adapter before starting agents.`) }
    }
  }
  if (!ports.resolveModel) notes.push('Skipped model/profile credential resolution: the host did not supply resolveModel; configure this preflight port to verify provider availability.')
  else {
    const selections = new Map<string, WorkflowPreflightRequest>()
    for (const r of plan.requests.length ? plan.requests : [{}]) selections.set(JSON.stringify([r.profile ?? null, r.model ?? null]), r)
    for (const { profile, model } of selections.values()) {
      checked += 1
      const sel = `profile ${JSON.stringify(profile ?? '(inherited)')}, model ${JSON.stringify(model ?? '(inherited)')}`
      try {
        const res = await ports.resolveModel(profile, model)
        if (res !== 'ok') problems.push(`Cannot resolve ${sel}: ${res || 'no resolution was returned'}. Configure the provider profile/model and its credentials before starting agents.`)
      } catch (err) { problems.push(`Cannot resolve ${sel}: ${errorMessage(err)}. Fix provider configuration before starting agents.`) }
    }
  }
  if (!ports.quota) notes.push('Skipped quota check: the host did not supply a quota reporter; remaining quota is unverified.')
  else {
    try {
      const q = await ports.quota()
      if (!q) notes.push('Skipped quota check: the usage reporter returned no quota window; remaining quota is unverified.')
      else {
        checked += 1
        if (q.exhausted) problems.push(`Provider quota is exhausted: ${q.detail}. Wait for the quota window to reset or select an available provider before starting agents.`)
      }
    } catch (err) { problems.push(`Cannot check provider quota: ${errorMessage(err)}. Restore the usage reporter before starting agents.`) }
  }
  if (checked === 0 && problems.length === 0) notes.push('No preflight check ran: nothing was verified before starting agents.')
  return { ok: problems.length === 0, problems, notes, checked }
}

export function workflowPreflightPlan(input: { readonly script: string; readonly args?: unknown; readonly expected?: number }): WorkflowPreflightPlan {
  const requests: WorkflowPreflightRequest[] = []
  const seen = new Set<object>()
  const visit = (v: unknown): void => {
    if (!v || typeof v !== 'object' || seen.has(v)) return
    seen.add(v)
    if (Array.isArray(v)) { v.forEach(visit); return }
    const req = requestFromOptions(v as Record<string, unknown>)
    if (req) requests.push(req)
    Object.values(v).forEach(visit)
  }
  visit(input.args)
  const objects: Record<string, unknown>[] = []
  const tokens = scriptTokens(input.script)
  for (let i = 0; i < tokens.length; i += 1) {
    const tok = tokens[i]!
    if (tok.text === '{') objects.push({})
    else if (tok.text === '}') { const obj = objects.pop(), req = obj && requestFromOptions(obj); if (req) requests.push(req) }
    else if (objects.length && tokens[i + 1]?.text === ':') {
      const key = tok.literal ?? tok.text
      if (!PREFLIGHT_KEYS.has(key)) continue
      const val = tokens[i + 2]
      if (val?.literal !== undefined && (tokens[i + 3]?.text === ',' || tokens[i + 3]?.text === '}')) objects[objects.length - 1]![key] = val.literal
      else if (val?.text === 'args') {
        let cur: unknown = input.args, c = i + 3
        while (tokens[c]?.text === '.' && tokens[c + 1]) { cur = isRecord(cur) ? cur[tokens[c + 1]!.text] : undefined; c += 2 }
        if (typeof cur === 'string' && (tokens[c]?.text === ',' || tokens[c]?.text === '}')) objects[objects.length - 1]![key] = cur
      }
    }
  }
  return { ...(input.expected === undefined ? {} : { expected: input.expected }), requests }
}

function requestFromOptions(opts: Record<string, unknown>): WorkflowPreflightRequest | undefined {
  const model = typeof opts.model === 'string' ? opts.model.trim() : ''
  const profileVal = opts.profile ?? opts.provider_profile
  const profile = typeof profileVal === 'string' ? profileVal.trim() : ''
  const isolation = opts.isolation === 'worktree'
  return model || profile || isolation ? { ...(model ? { model } : {}), ...(profile ? { profile } : {}), ...(isolation ? { isolation: 'worktree' } : {}) } : undefined
}

function scriptTokens(script: string): { readonly text: string; readonly literal?: string }[] {
  const tokens: { readonly text: string; readonly literal?: string }[] = []
  for (const m of script.matchAll(TOKEN_RE)) {
    const text = m[0]
    if (text.startsWith('//') || text.startsWith('/*')) continue
    const q = text[0]
    if (q === '"' || q === "'" || q === '`') {
      let literal: string | undefined
      if (q === '"') { try { literal = JSON.parse(text) as string } catch { /* ignore */ } }
      else if (!text.includes('\\') && !(q === '`' && text.includes('${'))) literal = text.slice(1, -1)
      tokens.push({ text, ...(literal === undefined ? {} : { literal }) })
    } else tokens.push({ text })
  }
  return tokens
}
