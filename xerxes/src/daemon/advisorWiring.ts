// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ProfileStore } from '../bridge/profiles.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import { createLlmClient } from '../llms/client.js'
import { profileSessionOptions } from '../auth/profileSessionOptions.js'
import { recordModelUsage } from '../runtime/modelUsageLedger.js'
import { AdvisorBudget, parseAdvisorConfig } from '../runtime/advisorBudget.js'
import { ESCALATION_ASK_ENV, parseEscalationAskBeforeCloud, parseEscalationAskScope } from '../runtime/escalationPolicy.js'
import type { DataTrust, OutboundGate, OutboundRequestSummary } from '../security/boundaryTypes.js'
import { DataBoundary, deriveDataTrust, parseDataBoundaryConfig } from '../security/dataBoundary.js'
import { DisclosureLog } from '../security/disclosureLog.js'
import { ADVISOR_MAX_OUTPUT_TOKENS, createAdvisorClientFromLlm, registerAdvisorTool } from '../tools/advisorTool.js'
import type { EscalationApprover } from './outboundGate.js'

export interface AdvisorWiringOptions {
  readonly runtime: Record<string, unknown>
  readonly env?: Record<string, string | undefined>
  readonly profiles: Pick<ProfileStore, 'get'>
  readonly workspaceRoot: string
  /**
   * Ask the user to approve one outbound request. Absent: every request that
   * needs approval is refused (fail closed) with a reason the model sees.
   */
  readonly approveOutbound?: (summary: OutboundRequestSummary, signal?: AbortSignal) => Promise<boolean>
  /**
   * Ask the person before work escalates to a cloud advisor
   * (`runtime.escalation.ask_before_cloud`, on by default). Absent: a cloud
   * consult is refused with a reason that names the setting.
   */
  readonly approveEscalation?: EscalationApprover
  readonly log?: DisclosureLog
  readonly reportError?: (message: string) => void
}

export interface AdvisorGateOptions {
  readonly runtime: Record<string, unknown>
  readonly env: Record<string, string | undefined>
  readonly workspaceRoot: string
  /** The advisor's provider profile: its name for the card and its address for trust. */
  readonly profile: { readonly name: string; readonly base_url?: string; readonly data_trust?: DataTrust }
  readonly model: string
  readonly approveOutbound?: (summary: OutboundRequestSummary, signal?: AbortSignal) => Promise<boolean>
  readonly approveEscalation?: EscalationApprover
  readonly log?: DisclosureLog
}

/** Why a cloud consult was refused when the run has no way to ask. */
export const ESCALATION_CANNOT_ASK = 'escalating to a cloud model needs your approval and this run cannot ask; '
  + `set runtime.escalation.ask_before_cloud: false (or ${ESCALATION_ASK_ENV}=0) to allow it without asking`

/**
 * The gate every advisor consult passes, whether the cascade or the model asked
 * for it. A cloud advisor is an escalation: unless `ask_before_cloud` is off,
 * the person is asked first, and "Allow for this task" stops the asking for that
 * session. Then the data boundary, when one is set, decides and logs as before.
 */
export function createAdvisorGate(options: AdvisorGateOptions): OutboundGate {
  const cloud = deriveDataTrust(options.profile) === 'cloud'
  const allowedTasks = new Set<string>()
  return {
    async check(request, signal) {
      const summary: OutboundRequestSummary = { ...request, provider: options.profile.name, model: options.model }
      let escalationApproved = false
      if (cloud && parseEscalationAskBeforeCloud(options.runtime, options.env)) {
        const task = request.sessionId
        if (task === undefined || !allowedTasks.has(task)) {
          if (options.approveEscalation === undefined || task === undefined) return { allow: false, reason: ESCALATION_CANNOT_ASK }
          const answer = await options.approveEscalation(summary, signal)
          if (answer === 'keep_local') return { allow: false, reason: 'you chose to keep this task local' }
          // "Ask once per task" (escalation.ask_scope: task) makes any yes last the task.
          if (answer === 'allow_task' || parseEscalationAskScope(options.runtime) === 'task') allowedTasks.add(task)
        }
        escalationApproved = true
      }
      const boundaryConfig = parseDataBoundaryConfig(options.runtime, options.env, { root: options.workspaceRoot })
      if (boundaryConfig.mode === 'off') return { allow: true, decision: escalationApproved ? 'approved' : 'sent' }
      const boundary = new DataBoundary(boundaryConfig, options.workspaceRoot)
      return boundary.outboundGate({
        // One question per escalation: a yes to the card already covers the boundary's own approval.
        approve: escalationApproved ? async () => true : options.approveOutbound ?? (async () => false),
        log: options.log ?? new DisclosureLog(),
      }).check(summary, signal)
    },
  }
}

/**
 * Register `AskAdvisor` when `advisor.profile` (or XERXES_ADVISOR_PROFILE) is
 * set. Off by default: with no profile nothing is registered and the model
 * never sees the tool. An unknown profile registers nothing and reports why.
 */
export function registerConfiguredAdvisor(tools: ToolRegistry, options: AdvisorWiringOptions): boolean {
  const env = options.env ?? process.env
  const config = parseAdvisorConfig(options.runtime, env)
  if (!config.profile) return false
  const profile = options.profiles.get(config.profile)
  if (!profile) {
    options.reportError?.(`advisor: provider profile "${config.profile}" not found; AskAdvisor is not available`)
    return false
  }
  const model = config.model ?? profile.model
  const llm = createLlmClient(model, {
    provider: profile.provider,
    ...(profile.api_key ? { api_key: profile.api_key } : {}),
    ...(profile.base_url ? { base_url: profile.base_url } : {}),
  }, profileSessionOptions(profile))
  const budgets = new Map<string, AdvisorBudget>()
  const gate = createAdvisorGate({
    runtime: options.runtime,
    env,
    workspaceRoot: options.workspaceRoot,
    profile,
    model,
    ...(options.approveOutbound ? { approveOutbound: options.approveOutbound } : {}),
    ...(options.approveEscalation ? { approveEscalation: options.approveEscalation } : {}),
    ...(options.log ? { log: options.log } : {}),
  })
  return registerAdvisorTool(tools, {
    config: { ...config, model },
    client: createAdvisorClientFromLlm(llm, model, ADVISOR_MAX_OUTPUT_TOKENS),
    gate,
    trust: deriveDataTrust(profile),
    // Each consult is charged to its task in the usage record, so Hybrid can
    // show how much of a task ran on the cloud advisor and what it sent.
    onConsult: record => recordModelUsage({
      model: record.model,
      profile: profile.name,
      ...(record.sessionId ? { session: record.sessionId } : {}),
      role: 'advisor',
      inputTokens: record.inputTokens,
      outputTokens: record.outputTokens,
      bytesSent: record.bytes,
    }),
    budgetFor: sessionId => {
      let budget = budgets.get(sessionId)
      if (!budget) {
        budget = new AdvisorBudget(config)
        budgets.set(sessionId, budget)
      }
      return budget
    },
  })
}
