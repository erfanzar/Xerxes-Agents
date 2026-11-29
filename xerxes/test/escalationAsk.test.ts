// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ValidationError } from '../src/core/errors.js'
import { createAdvisorGate, ESCALATION_CANNOT_ASK, type AdvisorGateOptions } from '../src/daemon/advisorWiring.js'
import {
  ESCALATION_ALLOW_TASK,
  ESCALATION_KEEP_LOCAL,
  ESCALATION_SEND,
  escalationApprovalPort,
  type AskPort,
  type EscalationAnswer,
} from '../src/daemon/outboundGate.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { AdvisorBudget, type AdvisorConfig } from '../src/runtime/advisorBudget.js'
import { parseEscalationAskBeforeCloud, parseEscalationAskScope, parseEscalationConfig } from '../src/runtime/escalationPolicy.js'
import type { OutboundRequestSummary } from '../src/security/boundaryTypes.js'
import { registerAdvisorTool, type AdvisorClient } from '../src/tools/advisorTool.js'

const CLOUD = { name: 'openai', base_url: 'https://api.openai.com/v1' }
const LOCAL = { name: 'bonsai-local', base_url: 'http://127.0.0.1:11581/v1' }

function summary(sessionId = 's1'): OutboundRequestSummary {
  return { provider: 'advisor', model: 'gpt-5', trust: 'cloud', purpose: 'advisor', sessionId, text: 'help me', bytes: 2048 }
}

/** An approver that answers from a script and records every card it was shown. */
function approver(...answers: EscalationAnswer[]): { readonly asked: OutboundRequestSummary[]; readonly approve: (s: OutboundRequestSummary) => Promise<EscalationAnswer> } {
  const asked: OutboundRequestSummary[] = []
  return {
    asked,
    approve: async s => {
      asked.push(s)
      return answers.shift() ?? 'keep_local'
    },
  }
}

function gate(overrides: Partial<AdvisorGateOptions> = {}) {
  return createAdvisorGate({ runtime: {}, env: {}, workspaceRoot: '/work', profile: CLOUD, model: 'gpt-5', ...overrides })
}

test('ask_before_cloud is on unless the setting or XERXES_ESCALATION_ASK turns it off', () => {
  expect(parseEscalationAskBeforeCloud({}, {})).toBe(true)
  expect(parseEscalationAskBeforeCloud({ escalation: { mode: 'on' } }, {})).toBe(true)
  expect(parseEscalationAskBeforeCloud({ escalation: { ask_before_cloud: false } }, {})).toBe(false)
  expect(parseEscalationAskBeforeCloud({ escalation: { ask_before_cloud: true } }, { XERXES_ESCALATION_ASK: ' off ' })).toBe(false)
  expect(parseEscalationAskBeforeCloud({ escalation: { ask_before_cloud: false } }, { XERXES_ESCALATION_ASK: '1' })).toBe(true)
  expect(() => parseEscalationAskBeforeCloud({ escalation: { ask_before_cloud: 'no' } }, {})).toThrow(ValidationError)
  expect(() => parseEscalationAskBeforeCloud({}, { XERXES_ESCALATION_ASK: 'maybe' })).toThrow('XERXES_ESCALATION_ASK')
  // The ladder's own parser accepts the key rather than calling it unknown.
  expect(parseEscalationConfig({ escalation: { mode: 'on', ask_before_cloud: false } }, {}).mode).toBe('on')
})

test('a cloud advisor asks every time: send goes once, keep it local refuses', async () => {
  const card = approver('send', 'keep_local')
  const advisor = gate({ approveEscalation: card.approve })
  expect(await advisor.check(summary(), undefined)).toEqual({ allow: true, decision: 'approved' })
  expect(await advisor.check(summary(), undefined)).toEqual({ allow: false, reason: 'you chose to keep this task local' })
  expect(card.asked).toHaveLength(2)
  // The card names the advisor as configured, not the caller's label.
  expect(card.asked[0]).toMatchObject({ provider: 'openai', model: 'gpt-5', bytes: 2048 })
})

test('"Allow for this task" stops the asking for that task only', async () => {
  const card = approver('allow_task', 'send')
  const advisor = gate({ approveEscalation: card.approve })
  expect((await advisor.check(summary('task-a'), undefined)).allow).toBe(true)
  expect((await advisor.check(summary('task-a'), undefined)).allow).toBe(true)
  expect((await advisor.check(summary('task-a'), undefined)).allow).toBe(true)
  expect(card.asked).toHaveLength(1)
  expect((await advisor.check(summary('task-b'), undefined)).allow).toBe(true)
  expect(card.asked.map(s => s.sessionId)).toEqual(['task-a', 'task-b'])
})

test('a run that cannot ask keeps the work local and says which setting allows it', async () => {
  const refused = await gate().check(summary(), undefined)
  expect(refused).toEqual({ allow: false, reason: ESCALATION_CANNOT_ASK })
  expect(ESCALATION_CANNOT_ASK).toContain('ask_before_cloud: false')
  // No session to show a card in is the same: nobody said yes.
  const card = approver('send')
  const { sessionId: _sessionId, ...noSession } = summary()
  expect((await gate({ approveEscalation: card.approve }).check(noSession, undefined)).allow).toBe(false)
  expect(card.asked).toHaveLength(0)
})

test('no card when asking is turned off, or when the advisor runs on this machine', async () => {
  const card = approver()
  const off = gate({ runtime: { escalation: { ask_before_cloud: false } }, approveEscalation: card.approve })
  expect(await off.check(summary(), undefined)).toEqual({ allow: true, decision: 'sent' })
  const local = gate({ profile: LOCAL, approveEscalation: card.approve })
  expect(await local.check({ ...summary(), trust: 'local' }, undefined)).toEqual({ allow: true, decision: 'sent' })
  expect(card.asked).toHaveLength(0)
})

test('with a data boundary that also asks, one yes covers both, and a no still refuses', async () => {
  const card = approver('send')
  let boundaryAsked = 0
  const advisor = gate({
    runtime: { data_boundary: 'hybrid', boundary: { approve_outbound: 'every' } },
    approveEscalation: card.approve,
    approveOutbound: async () => { boundaryAsked += 1; return false },
  })
  expect((await advisor.check(summary(), undefined)).allow).toBe(true)
  expect(card.asked).toHaveLength(1)
  expect(boundaryAsked).toBe(0)
  // Asking off: the boundary's own approval decides, as before.
  const boundaryOnly = gate({
    runtime: { data_boundary: 'hybrid', boundary: { approve_outbound: 'every' }, escalation: { ask_before_cloud: false } },
    approveOutbound: async () => { boundaryAsked += 1; return false },
  })
  expect((await boundaryOnly.check(summary(), undefined)).allow).toBe(false)
  expect(boundaryAsked).toBe(1)
})

test('the card offers send, allow for the task and keep local; anything else keeps it local', async () => {
  const shown: Array<{ question: string; options: readonly string[]; allowFreeform: boolean }> = []
  const port = (answer: string | Error) => escalationApprovalPort((async (_session, question) => {
    shown.push(question)
    if (answer instanceof Error) throw answer
    return answer
  }) satisfies AskPort)
  expect(await port(ESCALATION_SEND)(summary())).toBe('send')
  expect(await port(ESCALATION_ALLOW_TASK)(summary())).toBe('allow_task')
  expect(await port(ESCALATION_KEEP_LOCAL)(summary())).toBe('keep_local')
  // A dismissed card or an aborted turn answers '', and no active turn throws.
  expect(await port('')(summary())).toBe('keep_local')
  expect(await port(new Error('User question requested outside an active daemon turn'))(summary())).toBe('keep_local')
  expect(shown[0]).toMatchObject({ options: [ESCALATION_SEND, ESCALATION_ALLOW_TASK, ESCALATION_KEEP_LOCAL], allowFreeform: false })
  expect(shown[0]!.question).toContain('Escalate to the cloud?')
  expect(shown[0]!.question).toContain('advisor/gpt-5')
  expect(shown[0]!.question).toContain('2.0 KiB')
})

test('a local model calling AskAdvisor waits for the card: kept local, the cloud model is never called', async () => {
  const config: AdvisorConfig = { profile: 'openai', maxCalls: 5, maxUsd: 1, autoOnCheckFail: false, timeoutMs: 5000, maxInputChars: 40_000 }
  let cloudCalls = 0
  const client: AdvisorClient = {
    complete: async () => { cloudCalls += 1; return { text: 'Use XlsxWriter.', inputTokens: 10, outputTokens: 5, model: 'gpt-5' } },
  }
  const run = async (answer: EscalationAnswer) => {
    const registry = new ToolRegistry()
    const card = approver(answer)
    registerAdvisorTool(registry, {
      config,
      client,
      gate: gate({ approveEscalation: card.approve }),
      trust: 'cloud',
      budgetFor: () => new AdvisorBudget(config),
    })
    const result = await registry.execute({ id: 'a1', type: 'function', function: { name: 'AskAdvisor', arguments: { question: 'How do I write a real workbook?' } } }, { metadata: {}, sessionId: 's1' })
    return { result: String(result), asked: card.asked.length }
  }
  const kept = await run('keep_local')
  expect(kept.asked).toBe(1)
  expect(kept.result).toContain('Advisor not consulted: you chose to keep this task local')
  expect(cloudCalls).toBe(0)
  const sent = await run('send')
  expect(sent.result).toContain('Use XlsxWriter.')
  expect(cloudCalls).toBe(1)
})

test('"Ask once per task" makes the first send cover the rest of that task', async () => {
  expect(parseEscalationAskScope({})).toBe('request')
  expect(parseEscalationAskScope({ escalation: { ask_scope: 'task' } })).toBe('task')
  expect(() => parseEscalationAskScope({ escalation: { ask_scope: 'forever' } })).toThrow('escalation.ask_scope')
  // The ladder's own parser accepts the key rather than calling it unknown.
  expect(parseEscalationConfig({ escalation: { mode: 'on', ask_scope: 'task' } }, {}).mode).toBe('on')
  const card = approver('send', 'send')
  const advisor = gate({ runtime: { escalation: { ask_scope: 'task' } }, approveEscalation: card.approve })
  expect((await advisor.check(summary('task-a'), undefined)).allow).toBe(true)
  expect((await advisor.check(summary('task-a'), undefined)).allow).toBe(true)
  expect(card.asked.map(s => s.sessionId)).toEqual(['task-a'])
  // Another task asks again.
  expect((await advisor.check(summary('task-b'), undefined)).allow).toBe(true)
  expect(card.asked.map(s => s.sessionId)).toEqual(['task-a', 'task-b'])
})
