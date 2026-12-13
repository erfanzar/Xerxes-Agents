// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { EscalationController, parseEscalationConfig } from '../runtime/escalationPolicy.js'
import { renderFindings, type CheckFinding } from '../runtime/resultChecks.js'
import type { DataBoundaryMode } from '../security/boundaryTypes.js'

export interface EscalationNotice {
  readonly action: 'retry_local' | 'change_model' | 'ask_advisor' | 'stop'
  readonly level: 'info' | 'warning'; readonly message: string; readonly feedback?: string
  readonly advisorRequest?: { readonly question: string; readonly context: string }
}
export interface EscalationFactoryOptions<S extends { readonly id: string; readonly cwd: string }> {
  readonly runtime: () => Record<string, unknown>; readonly env?: Record<string, string | undefined>
  readonly boundaryMode: (session: S) => DataBoundaryMode; readonly touchesPrivate?: (session: S) => boolean
  readonly advisorAvailable: () => boolean; readonly defaultMode?: (session: S) => 'off' | 'on'
}

const MAX_TRACKED_SESSIONS = 500

export function createEscalationFactory<S extends { readonly id: string; readonly cwd: string }>(
  options: EscalationFactoryOptions<S>,
): (session: S, findings: readonly CheckFinding[]) => EscalationNotice | undefined {
  const controllers = new Map<string, EscalationController>()
  return (session, findings) => {
    const config = parseEscalationConfig(options.runtime(), options.env ?? process.env, options.defaultMode?.(session) ?? 'off')
    if (config.mode === 'off' || !findings.some(f => f.severity === 'error')) { controllers.delete(session.id); return undefined }
    let controller = controllers.get(session.id)
    if (controller === undefined) {
      controller = new EscalationController({
        config, boundaryMode: options.boundaryMode(session),
        touchesPrivate: options.touchesPrivate?.(session) ?? false, advisorAvailable: options.advisorAvailable(), alternateModelAvailable: false,
      })
      controllers.set(session.id, controller)
      while (controllers.size > MAX_TRACKED_SESSIONS) {
        const oldest = controllers.keys().next().value
        if (oldest === undefined) break
        controllers.delete(oldest)
      }
    }
    const step = controller.next({ findings }), summary = controller.summary()
    switch (step.action) {
      case 'accept': controllers.delete(session.id); return undefined
      case 'retry_local': return {
        action: 'retry_local', level: 'info',
        message: `Escalation: checks failed, retrying locally (${summary.localRetries} of ${config.maxLocalRetries}).`,
        feedback: `${step.feedback}\nFix these and run a check that proves the fix before you report the task as done.`,
      }
      case 'change_model': return {
        action: 'change_model', level: 'info',
        message: 'Escalation: checks keep failing; a stronger model is suggested (switch with /model).', feedback: step.feedback,
      }
      case 'ask_advisor': return {
        action: 'ask_advisor', level: 'info',
        message: `Escalation: checks keep failing after local retries; consulting the advisor (${summary.advisorCalls} of ${config.maxAdvisorCalls}).`,
        feedback: `Local retries did not fix the failed checks. Call AskAdvisor once, with exactly this question and context, then apply its answer:\nquestion: ${step.question}\ncontext: ${step.context}`,
        advisorRequest: { question: step.question, context: step.context },
      }
      case 'stop':
        controllers.delete(session.id)
        return { action: 'stop', level: 'warning', message: `Escalation stopped: ${step.reason}. ${renderFindings(step.findings)}` }
    }
  }
}
