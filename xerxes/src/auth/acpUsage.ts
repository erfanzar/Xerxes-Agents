// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { execFile } from 'node:child_process'
import { mkdtemp, rm } from 'node:fs/promises'
import { homedir, tmpdir } from 'node:os'
import { basename, isAbsolute, join } from 'node:path'

import type { AcpExternalAgentInfo } from '../acp/externalAgents.js'
import { buildAgySubprocessEnv, loadAgyRuntimeEnv } from './agyRuntimeEnv.js'
import { codexAuthHeaders, codexClaims, importCodexCliTokens } from './codexAuth.js'
import { fetchCodexUsage, fetchSubscriptionUsage, type ProviderUsageReport, type UsageWindow } from './usage.js'
import type { UsageReportCache } from './usageReport.js'

const record = (v: unknown): Record<string, unknown> =>
  v && typeof v === 'object' && !Array.isArray(v) ? v as Record<string, unknown> : {}

export function antigravityWindows(response: unknown): UsageWindow[] {
  const groups = record(record(record(response).command).data).groups
  const windows: UsageWindow[] = []
  if (!Array.isArray(groups)) return windows
  for (const group of groups) {
    const { name, buckets } = record(group)
    if (typeof name !== 'string' || !name.trim() || !Array.isArray(buckets)) continue
    for (const raw of buckets) {
      const bucket = record(raw)
      const left = bucket.remaining_fraction
      if (typeof left !== 'number' || !Number.isFinite(left) || left < 0 || left > 1) continue
      const period = bucket.window
      if (typeof period !== 'string' || !period.trim()) continue
      const label = period.replace(/^(\d+)h$/, '$1-hour')
      const reset = typeof bucket.reset_time === 'string' ? Date.parse(bucket.reset_time) : NaN
      windows.push({ label, detail: name.trim(), usedPercent: (1 - left) * 100,
        ...(Number.isFinite(reset) && reset > 0 ? { resetsAt: reset } : {}) })
    }
  }
  return windows
}

// Use the same CLI login as agy acp. Changing HOME hides file-based sign-ins.
// Stay out of the project, do not send a prompt, and never read login files.
async function agyQuota(path: string): Promise<UsageWindow[]> {
  const env = buildAgySubprocessEnv({ ...process.env, ...await loadAgyRuntimeEnv(homedir()) })
  const cwd = await mkdtemp(join(tmpdir(), 'xerxes-agy-usage-'))
  Object.assign(env, { PWD: cwd, OLDPWD: undefined, INIT_CWD: undefined })
  const run = (args: string[], timeout: number) => new Promise<string>((resolve, reject) => {
    const child = execFile(path, args, {
      env, cwd, timeout, maxBuffer: 512 * 1024, encoding: 'utf8', windowsHide: true,
    }, (error, output, stderr) => {
      if (error) reject({ code: error.code, killed: error.killed, stdout: output, stderr })
      else resolve(output)
    })
    child.stdin?.end()
  })
  try {
    const stdout = await run(['usage', '--json'], 30_000)
    // Some releases emit status lines around the JSON command result.
    // Accept a single pretty-printed document as well as line-delimited JSON.
    let response: unknown
    try { response = JSON.parse(stdout) } catch {
      const first = stdout.indexOf('{'), last = stdout.lastIndexOf('}')
      if (first >= 0 && last > first) {
        try { response = JSON.parse(stdout.slice(first, last + 1)) } catch {
          for (const line of stdout.split(/\r?\n/).reverse()) {
            if (!line.trimStart().startsWith('{')) continue
            try {
              const value = JSON.parse(line)
              if (record(value).command) { response = value; break }
            } catch { /* Not a JSON record. */ }
          }
        }
      }
    }
    const windows = antigravityWindows(response)
    if (!windows.length) throw { stdout, code: 'NO_WINDOWS' }
    return windows
  } catch (failure) {
    // An integration can print its own auth error while agy is signed in.
    // Only the official CLI's status command can establish a missing login.
    const { code } = record(failure)
    if ((typeof code === 'number' || code === 'NO_WINDOWS') && agyFailure(failure).checkLogin) {
      try {
        await run(['login', '--status'], 10_000)
      } catch (status) {
        const { code, stdout, stderr, killed } = record(status)
        const detail = [stdout, stderr].join(' ').trim()
        if (!killed && code === 1 && (!detail || /\b(?:not (?:logged|signed)[ -]in|signed[ -]out|no active (?:login|account))\b/i.test(detail)))
          throw { code: 'SIGNED_OUT' }
        throw failure
      }
      throw { code: 'SIGNED_IN' }
    }
    throw failure
  } finally {
    await rm(cwd, { force: true, recursive: true }).catch(() => {})
  }
}

// Only static, actionable messages cross the daemon boundary. The CLI's
// failure output can include local paths, account details and sign-in URLs.
function agyFailure(failure: unknown): { message: string; loginStatus?: 'signed_in' | 'signed_out'; checkLogin?: boolean } {
  const { stdout, stderr, code, killed } = record(failure)
  const detail = [stdout, stderr].filter(v => typeof v === 'string').join('\n')
  if (code === 'ENOENT' || code === 'EACCES') return { message: 'Cannot start agy. Check the Antigravity CLI installation.' }
  if (/unknown command|unknown flag|flag provided but not defined|unrecognized (?:argument|option)/i.test(detail))
    return { message: 'Update the Antigravity CLI to use the usage command.' }
  if (/gemini[_ ]api[_ ]key|api key (?:auth|mode)/i.test(detail))
    return { message: 'Antigravity does not report plan limits for API keys. Check usage in Google AI Studio.' }
  if (code === 'SIGNED_OUT')
    return { message: 'Sign in to see your Antigravity plan limits.', loginStatus: 'signed_out' }
  if (code === 'SIGNED_IN')
    return { message: 'Signed in to Antigravity. Plan limits are temporarily unavailable.', loginStatus: 'signed_in' }
  if (killed || code === 'ETIMEDOUT' || /timed out|deadline exceeded/i.test(detail))
    return { message: 'Antigravity timed out. Refresh to try again.' }
  if (/network|connection refused|no such host|offline|unreachable/i.test(detail))
    return { message: 'Antigravity couldn\u2019t reach its service. Check the connection and retry.' }
  if (code === 'NO_WINDOWS') return { message: 'Antigravity returned no readable plan limits.', checkLogin: true }
  return { message: 'Antigravity couldn’t load plan limits. Refresh to try again.', checkLogin: true }
}

async function readPlan(agent: AcpExternalAgentInfo): Promise<ProviderUsageReport> {
  if (agent.usageSource === 'codex') {
    // The named Xerxes OAuth session may belong to a different workspace.
    // Read the CLI's own login without adopting, refreshing or persisting it.
    const login = await importCodexCliTokens()
    if (!login) throw new Error('No Codex subscription')
    const { accountId, planType } = codexClaims(login.accessToken)
    return fetchCodexUsage(codexAuthHeaders({ accessToken: login.accessToken, accountId, planType }), { strictUnits: true })
  }
  if (agent.usageSource === 'claude-code') {
    return fetchSubscriptionUsage('claude', { profiles: [
      { name: 'claude-code', provider: 'claude-code', api_key: '', base_url: '', model: '' },
    ] })
  }
  const path = agent.agyCliPath ?? agent.binaryPath
  if (agent.usageSource !== 'antigravity' || !path || !isAbsolute(path) || !/^agy(?:\.exe)?$/i.test(basename(path))) {
    throw new Error('No built-in quota reader')
  }
  const windows = await agyQuota(path)
  return { provider: 'antigravity', windows, fetchedAt: Date.now() }
}

/** Only the daemon's built-in agents can supply a reader. Never execute a client-supplied command. */
export async function companionPlan(
  agent: AcpExternalAgentInfo | undefined, cache: UsageReportCache, refresh: boolean,
  read: (agent: AcpExternalAgentInfo) => Promise<ProviderUsageReport> = readPlan,
) {
  if (!agent?.available || !agent.usageSource || agent.id !== agent.usageSource || agent.provider !== agent.id) return null
  const base = { profile: agent.id, provider: agent.provider, label: agent.name }
  try {
    const result = await cache.get('acp:' + agent.id, () => read(agent), refresh)
    return { ...base, status: 'ok', windows: result.windows, fetchedAt: result.fetchedAt,
      source: result.provider, ...(result.planType ? { plan: result.planType } : {}) }
  } catch (failure) {
    if (agent.usageSource === 'antigravity') {
      const { message, loginStatus } = agyFailure(failure)
      return { ...base, status: 'error', windows: [], message, ...(loginStatus ? { loginStatus } : {}),
        ...(loginStatus === 'signed_out' ? { canSignIn: true } : {}) }
    }
    // Never forward CLI stderr, provider responses or sign-in details.
    return { ...base, status: 'error', windows: [], message: 'Plan limits unavailable. Check your CLI sign-in and refresh.' }
  }
}
