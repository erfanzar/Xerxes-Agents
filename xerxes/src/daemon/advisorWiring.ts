// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ProfileStore } from '../bridge/profiles.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import { AdvisorBudget, parseAdvisorConfig } from '../runtime/advisorBudget.js'
import { recordModelUsage } from '../runtime/modelUsageLedger.js'
import type { OutboundGate, OutboundRequestSummary } from '../security/boundaryTypes.js'
import { DataBoundary, deriveDataTrust, parseDataBoundaryConfig } from '../security/dataBoundary.js'
import { DisclosureLog } from '../security/disclosureLog.js'
import { ADVISOR_MAX_OUTPUT_TOKENS, createAdvisorClientFromLlm, registerAdvisorTool, type AdvisorClient } from '../tools/advisorTool.js'

export interface AdvisorWiringOptions {
  readonly runtime: Record<string, unknown>; readonly env?: Record<string, string | undefined>
  readonly profiles: Pick<ProfileStore, 'get'>; readonly workspaceRoot: string
  readonly approveOutbound?: (summary: OutboundRequestSummary, signal?: AbortSignal) => Promise<boolean>
  readonly log?: DisclosureLog; readonly reportError?: (message: string) => void
}

export function registerConfiguredAdvisor(tools: ToolRegistry, options: AdvisorWiringOptions): boolean {
  const env = options.env ?? process.env, config = parseAdvisorConfig(options.runtime, env)
  if (!config.profile) return false
  const profile = options.profiles.get(config.profile)
  if (!profile) { options.reportError?.(`advisor: provider profile "${config.profile}" not found; AskAdvisor is not available`); return false }
  const model = config.model ?? profile.model
  const budgets = new Map<string, AdvisorBudget>()
  let advisorClient: AdvisorClient | undefined
  const client: AdvisorClient = {
    async complete(input) {
      if (!advisorClient) {
        const [{ createLlmClient }, { profileSessionOptions }] = await Promise.all([import('../llms/client.js'), import('../auth/profileSessionOptions.js')])
        const llm = createLlmClient(model, { provider: profile.provider, ...(profile.api_key ? { api_key: profile.api_key } : {}), ...(profile.base_url ? { base_url: profile.base_url } : {}) }, profileSessionOptions(profile))
        advisorClient = createAdvisorClientFromLlm(llm, model, ADVISOR_MAX_OUTPUT_TOKENS)
      }
      return advisorClient.complete(input)
    },
  }
  const gate: OutboundGate = {
    async check(request, signal) {
      const cfg = parseDataBoundaryConfig(options.runtime, env, { root: options.workspaceRoot })
      if (cfg.mode === 'off') return { allow: true, decision: 'sent' }
      return new DataBoundary(cfg, options.workspaceRoot).outboundGate({ approve: options.approveOutbound ?? (async () => false), log: options.log ?? new DisclosureLog() })
        .check({ ...request, provider: profile.name, model }, signal)
    },
  }
  return registerAdvisorTool(tools, {
    config: { ...config, model }, client, gate, trust: deriveDataTrust(profile),
    onConsult: r => recordModelUsage({ model: r.model, profile: profile.name, ...(r.sessionId ? { session: r.sessionId } : {}), role: 'advisor', inputTokens: r.inputTokens, outputTokens: r.outputTokens, bytesSent: r.bytes }),
    budgetFor: id => { let b = budgets.get(id); if (!b) budgets.set(id, b = new AdvisorBudget(config)); return b },
  })
}
