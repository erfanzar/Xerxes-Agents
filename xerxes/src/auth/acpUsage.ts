// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { execFile } from 'node:child_process'
import { mkdtemp, rm } from 'node:fs/promises'
import { homedir, tmpdir } from 'node:os'
import { basename, isAbsolute, join } from 'node:path'

import type { AcpExternalAgentInfo } from '../acp/externalAgents.js'
import { asRecord } from '../core/parse.js'
import { buildAgySubprocessEnv, loadAgyRuntimeEnv } from './agyRuntimeEnv.js'
import { codexAuthHeaders, codexClaims, importCodexCliTokens } from './codexAuth.js'
import { fetchCodexUsage, fetchSubscriptionUsage, type ProviderUsageReport, type UsageWindow } from './usage.js'
import type { UsageReportCache } from './usageReport.js'

const rec = (v: unknown): Record<string, unknown> => asRecord(v) ?? {}

export function antigravityWindows(response: unknown): UsageWindow[] {
  const groups = rec(rec(rec(response).command).data).groups
  const windows: UsageWindow[] = []
  if (!Array.isArray(groups)) return windows
  for (const group of groups) {
    const { name, buckets } = rec(group)
    if (typeof name !== 'string' || !name.trim() || !Array.isArray(buckets)) continue
    for (const raw of buckets) {
      const b = rec(raw), left = b.remaining_fraction, period = b.window
      if (typeof left !== 'number' || !Number.isFinite(left) || left < 0 || left > 1 || typeof period !== 'string' || !period.trim()) continue
      const reset = typeof b.reset_time === 'string' ? Date.parse(b.reset_time) : NaN
      windows.push({
        label: period.replace(/^(\d+)h$/, '$1-hour'), detail: name.trim(), usedPercent: (1 - left) * 100,
        ...(Number.isFinite(reset) && reset > 0 ? { resetsAt: reset } : {}),
      })
    }
  }
  return windows
}

function parseAgyJson(stdout: string): unknown {
  try { return JSON.parse(stdout) } catch { /* fallback below */ }
  const first = stdout.indexOf('{'), last = stdout.lastIndexOf('}')
  if (first >= 0 && last > first) {
    try { return JSON.parse(stdout.slice(first, last + 1)) } catch {
      for (const line of stdout.split(/\r?\n/).reverse()) {
        if (!line.trimStart().startsWith('{')) continue
        try { const v = JSON.parse(line); if (rec(v).command) return v } catch { /* skip */ }
      }
    }
  }
  return undefined
}

async function agyQuota(path: string): Promise<UsageWindow[]> {
  const env = buildAgySubprocessEnv({ ...process.env, ...await loadAgyRuntimeEnv(homedir()) })
  const cwd = await mkdtemp(join(tmpdir(), 'xerxes-agy-usage-'))
  Object.assign(env, { PWD: cwd, OLDPWD: undefined, INIT_CWD: undefined })
  const run = (args: string[], timeout: number) => new Promise<string>((resolve, reject) => {
    const child = execFile(path, args, { env, cwd, timeout, maxBuffer: 512 * 1024, encoding: 'utf8', windowsHide: true },
      (error, output, stderr) => error ? reject({ code: error.code, killed: error.killed, stdout: output, stderr }) : resolve(output))
    child.stdin?.end()
  })
  try {
    const stdout = await run(['usage', '--json'], 30_000)
    const windows = antigravityWindows(parseAgyJson(stdout))
    if (!windows.length) throw { stdout, code: 'NO_WINDOWS' }
    return windows
  } catch (failure) {
    const { code } = rec(failure)
    if ((typeof code === 'number' || code === 'NO_WINDOWS') && agyFailure(failure).checkLogin) {
      try { await run(['login', '--status'], 10_000) }
      catch (status) {
        const { code: sc, stdout, stderr, killed } = rec(status)
        const detail = [stdout, stderr].join(' ').trim()
        if (!killed && sc === 1 && (!detail || /\b(?:not (?:logged|signed)[ -]in|signed[ -]out|no active (?:login|account))\b/i.test(detail))) throw { code: 'SIGNED_OUT' }
        throw failure
      }
      throw { code: 'SIGNED_IN' }
    }
    throw failure
  } finally { await rm(cwd, { force: true, recursive: true }).catch(() => {}) }
}

function agyFailure(failure: unknown): { message: string; loginStatus?: 'signed_in' | 'signed_out'; checkLogin?: boolean } {
  const { stdout, stderr, code, killed } = rec(failure)
  const detail = [stdout, stderr].filter(v => typeof v === 'string').join('\n')
  if (code === 'ENOENT' || code === 'EACCES') return { message: 'Cannot start agy. Check the Antigravity CLI installation.' }
  if (/unknown command|unknown flag|flag provided but not defined|unrecognized (?:argument|option)/i.test(detail))
    return { message: 'Update the Antigravity CLI to use the usage command.' }
  if (/gemini[_ ]api[_ ]key|api key (?:auth|mode)/i.test(detail))
    return { message: 'Antigravity does not report plan limits for API keys. Check usage in Google AI Studio.' }
  if (code === 'SIGNED_OUT') return { message: 'Sign in to see your Antigravity plan limits.', loginStatus: 'signed_out' }
  if (code === 'SIGNED_IN') return { message: 'Signed in to Antigravity. Plan limits are temporarily unavailable.', loginStatus: 'signed_in' }
  if (killed || code === 'ETIMEDOUT' || /timed out|deadline exceeded/i.test(detail))
    return { message: 'Antigravity timed out. Refresh to try again.' }
  if (/network|connection refused|no such host|offline|unreachable/i.test(detail))
    return { message: 'Antigravity couldn\u2019t reach its service. Check the connection and retry.' }
  if (code === 'NO_WINDOWS') return { message: 'Antigravity returned no readable plan limits.', checkLogin: true }
  return { message: 'Antigravity couldn’t load plan limits. Refresh to try again.', checkLogin: true }
}

async function readPlan(agent: AcpExternalAgentInfo): Promise<ProviderUsageReport> {
  if (agent.usageSource === 'codex') {
    const login = await importCodexCliTokens()
    if (!login) throw new Error('No Codex subscription')
    const { accountId, planType } = codexClaims(login.accessToken)
    return fetchCodexUsage(codexAuthHeaders({ accessToken: login.accessToken, accountId, planType }), { strictUnits: true })
  }
  if (agent.usageSource === 'claude-code') {
    return fetchSubscriptionUsage('claude', { profiles: [{ name: 'claude-code', provider: 'claude-code', api_key: '', base_url: '', model: '' }] })
  }
  const path = agent.agyCliPath ?? agent.binaryPath
  if (agent.usageSource !== 'antigravity' || !path || !isAbsolute(path) || !/^agy(?:\.exe)?$/i.test(basename(path))) {
    throw new Error('No built-in quota reader')
  }
  return { provider: 'antigravity', windows: await agyQuota(path), fetchedAt: Date.now() }
}

export async function companionPlan(
  agent: AcpExternalAgentInfo | undefined, cache: UsageReportCache, refresh: boolean,
  read: (agent: AcpExternalAgentInfo) => Promise<ProviderUsageReport> = readPlan,
) {
  if (!agent?.available || !agent.usageSource || agent.id !== agent.usageSource || agent.provider !== agent.id) return null
  const base = { profile: agent.id, provider: agent.provider, label: agent.name }
  try {
    const result = await cache.get(`acp:${agent.id}`, () => read(agent), refresh)
    return { ...base, status: 'ok', windows: result.windows, fetchedAt: result.fetchedAt, source: result.provider, ...(result.planType ? { plan: result.planType } : {}) }
  } catch (failure) {
    if (agent.usageSource === 'antigravity') {
      const { message, loginStatus } = agyFailure(failure)
      return { ...base, status: 'error', windows: [], message, ...(loginStatus ? { loginStatus } : {}), ...(loginStatus === 'signed_out' ? { canSignIn: true } : {}) }
    }
    return { ...base, status: 'error', windows: [], message: 'Plan limits unavailable. Check your CLI sign-in and refresh.' }
  }
}
