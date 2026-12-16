// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { DaemonInteractionBoard } from '../src/daemon/interactions.js'
import { ALREADY_ANSWERED_NOTE, CONTINUE_QUESTION_REFUSED, isContinueQuestion, normalizeQuestionText, QUESTION_LIMIT_REACHED } from '../src/daemon/questionGuard.js'
import type { DaemonEvent, DaemonSession, TurnRunControls } from '../src/daemon/runtime.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { TURN_RESUME_PROMPT } from '../src/daemon/turnResume.js'
import type { LlmClient } from '../src/llms/client.js'
import { goalRoundPrompt } from '../src/runtime/goalRoundDriver.js'
import type { GoalView } from '../src/runtime/goalDomain.js'
import type { JsonObject, ToolDefinition } from '../src/types/toolCalls.js'

const mkSession = (id: string): DaemonSession => ({
  activeTurnId: 'live', agentId: 'default', cancelRequested: false, cwd: process.cwd(), extra: {}, id,
  interactionMode: 'code', sessionKey: id, lastActive: 0, messages: [], metadata: {}, model: 'gpt-4o',
  planMode: false, status: 'working', thinkingContent: [], toolExecutions: [], totalInputTokens: 0,
  totalOutputTokens: 0, turnCount: 0, workspace: '/tmp/agents/default',
})
const drainRun = async (runner: AgentTurnRunner, session: DaemonSession, text: string, controls: TurnRunControls): Promise<DaemonEvent[]> => {
  const out: DaemonEvent[] = []
  for await (const event of runner.run(session, text, new AbortController().signal, controls)) out.push(event)
  return out
}

type Call = readonly [name: string, args: JsonObject]
const ASK = 'AskUserQuestionTool'
const ask = (question: string, options?: readonly string[]): Call => [ASK, { question, ...(options ? { options: [...options] } : {}) }]
const read: Call = ['ReadFile', { file_path: 'a' }]
const tools: ToolDefinition[] = [ASK, 'ask_user', 'clarify', 'create_goal', 'ReadFile', 'WriteFile'].map(name => ({ type: 'function', function: { name, description: '', parameters: { type: 'object' } } }))

/** Plays one scripted round per model call, then ends the turn with text. */
function harness(answer: (question: string, nth: number) => string = () => 'Yes', permissionMode: 'accept-all' | 'manual' = 'accept-all') {
  const board = new DaemonInteractionBoard(), shown: string[] = [], executed: string[] = []
  let rounds: (readonly Call[])[] = [], id = 0
  const llm: LlmClient = { async *stream() {
    const next = rounds.shift()
    if (!next) { yield { content: 'Done.' }; return }
    yield { toolCalls: next.map(([name, args]) => ({ id: `call-${++id}`, type: 'function' as const, function: { name, arguments: args } })) }
  } }
  const make = () => new AgentTurnRunner({
    interactions: board, llm, model: 'gpt-4o', permissionMode, tools,
    toolExecutor: { async execute(call) { executed.push(call.function.name); return 'ok' } },
  })
  let runner = make()
  const play = (session: DaemonSession, ...script: (readonly Call[])[]) => turn(session, {}, ...script)
  const turn = async (session: DaemonSession, { text = 'work', ...controls }: TurnRunControls & { text?: string }, ...script: (readonly Call[])[]) => {
    rounds = script
    const before = session.messages.length
    const release = board.bind(session.id, event => {
      if (event.type !== 'question_request') return
      const item = (event.payload.questions as { id: string; question: string }[])[0]!
      shown.push(item.question)
      queueMicrotask(() => board.respondQuestion(String(event.payload.id), { [item.id]: answer(item.question, shown.length) }))
    })
    let events: DaemonEvent[]
    try { events = await drainRun(runner, session, text, controls) } finally { release() }
    return { events, results: session.messages.slice(before).filter(m => m.role === 'tool').map(m => String(m.content)) }
  }
  return { board, shown, executed, play, turn, restart: () => { runner = make() } }
}

test('normalisation ignores case, spacing, punctuation and "(Recommended)" but keeps names that differ by symbol', () => {
  expect(normalizeQuestionText('  Which   DATABASE -- Postgres?! (Recommended) ')).toBe(normalizeQuestionText('which database: postgres'))
  expect(normalizeQuestionText('Use C++?')).not.toBe(normalizeQuestionText('Use C?'))
  expect(normalizeQuestionText('از کدام پایگاه داده؟')).not.toBe('')
  expect(normalizeQuestionText('???')).toBe('???')
})

test('only a bare "may I carry on?" counts as a continue question', () => {
  for (const q of [
    'Continue implementation without more questions?', 'Should I continue?', 'should we proceed', 'Keep going?', 'Shall I keep going with the remaining tasks?',
    'Do you want me to continue?', 'Would you like me to proceed with the approved plan?', 'Is it OK to continue?', 'Ready to proceed?', 'Proceed with the brief as written?', 'Continue? (yes/no)',
  ]) expect([q, isContinueQuestion(q, ['Yes (Recommended)', 'No'])]).toEqual([q, true])
  for (const q of [
    'Should I proceed with deleting the production database?', 'The migration drops the users table. Should I proceed?', 'Continue with Postgres or switch to SQLite?',
    'How should I continue?', 'Which phase should I continue with?', 'Should I push the branch?', 'Should I continue using the old API?',
  ]) expect([q, isContinueQuestion(q, ['Yes', 'No'])]).toEqual([q, false])
  expect(isContinueQuestion('How do I continue?')).toBe(false)
  expect(isContinueQuestion('Should I proceed?', ['Yes, delete the old tables', 'No'])).toBe(false)
  expect(isContinueQuestion('Continue?', ['Use Postgres', 'Use SQLite'])).toBe(false)
  expect(isContinueQuestion('Continue?', ['Yes, continue without more questions', 'Stop here'])).toBe(true)
})

test('a repeated question is answered from the first reply and never shown again', async () => {
  const h = harness(() => 'Postgres'), s = mkSession('repeat')
  const { results } = await h.play(s, [ask('Which database?', ['Postgres (Recommended)', 'SQLite'])], [ask('which  DATABASE', ['Postgres', 'SQLite'])],
    [read], [['clarify', { question: 'Which database?', options: ['SQLite', 'Postgres'] }]], [['ask_user', { question: 'Which database?' }]])
  expect(h.shown).toEqual(['Which database?'])
  expect(JSON.parse(results[1]!)).toEqual({ question: 'which  DATABASE', answer: 'Postgres', note: ALREADY_ANSWERED_NOTE })
  expect(JSON.parse(results[0]!)).toEqual({ question: 'Which database?', answer: 'Postgres' })
  expect(JSON.parse(results[3]!)).toMatchObject({ answer: 'Postgres', answered: true, selected_index: 1, note: ALREADY_ANSWERED_NOTE })
  expect(JSON.parse(results[4]!)).toMatchObject({ answer: 'Postgres', note: ALREADY_ANSWERED_NOTE })
})

const PUSH = ask('Should I push the branch?', ['Yes', 'No']), DELETE = ask('Should I proceed with deleting the old files?', ['Yes', 'No'])
const goalTurn = (round: number, objective = 'Ship the fix') => ({ goalRound: round, text: goalRoundPrompt({ objective, maxGoalRounds: 9 } as GoalView, round) })
const resumed = { text: TURN_RESUME_PROMPT, displayText: 'Continue after the runtime restart', origin: 'agent' } as const

test('a new message from a person forgets an old yes to a push or a delete', async () => {
  const h = harness(), s = mkSession('new-message')
  await h.play(s, [PUSH], [DELETE], [read], [PUSH])
  expect(h.shown).toHaveLength(2)
  await h.play(s, [PUSH], [DELETE])
  expect(h.shown).toHaveLength(4)
})

test('a scheduled, monitor or agent-started turn asks again', async () => {
  const h = harness(), s = mkSession('background')
  await h.play(s, [PUSH])
  for (const [i, origin] of (['schedule', 'monitor', 'agent'] as const).entries()) {
    await h.turn(s, { origin }, [PUSH])
    expect([origin, h.shown.length]).toEqual([origin, i + 2])
  }
})

test('a message that reaches a running turn also forgets earlier answers', async () => {
  const h = harness(), s = mkSession('steer')
  let rounds = 0
  await h.turn(s, { drainSteer: () => ++rounds === 3 ? ['Now do the release branch instead.'] : [] }, [PUSH], [PUSH], [PUSH])
  // The first repeat replays. The third call in a row is still refused by the limit.
  expect(h.shown).toHaveLength(1)
  rounds = 0
  await h.turn(s, { drainSteer: () => ++rounds === 3 ? ['Now do the release branch instead.'] : [] }, [PUSH], [read], [PUSH])
  expect(h.shown).toHaveLength(3)
})

test('later rounds of the same goal replay; another goal, or a goal round after a person spoke, asks again', async () => {
  const h = harness(), s = mkSession('goal')
  await h.turn(s, goalTurn(1), [PUSH])
  await h.turn(s, goalTurn(2), [PUSH])
  h.restart()
  await h.turn(s, goalTurn(3), [PUSH])
  expect(h.shown).toHaveLength(1)
  await h.turn(s, goalTurn(4, 'Clean up the release'), [PUSH])
  expect(h.shown).toHaveLength(2)
  await h.play(s, [read])
  await h.turn(s, goalTurn(5, 'Clean up the release'), [PUSH])
  expect(h.shown).toHaveLength(3)
  await h.turn(s, goalTurn(1, 'Clean up the release'), [PUSH])
  expect(h.shown).toHaveLength(4)
})

test('a goal created during the turn carries that turn\'s answers into its first round', async () => {
  const h = harness(), s = mkSession('created-goal')
  await h.play(s, [PUSH], [['create_goal', { objective: 'Ship the fix' }]])
  await h.turn(s, goalTurn(1), [PUSH])
  expect(h.shown).toHaveLength(1)
})

test('a restart in the middle of a turn replays; a restart followed by a new message or schedule asks again', async () => {
  for (const [next, shown] of [[resumed, 1], [{}, 2], [{ origin: 'schedule' as const }, 2], [{ ...resumed, text: 'Carry on.' }, 2]] as const) {
    const h = harness(), s = mkSession('restart')
    await h.play(s, [PUSH])
    h.restart()
    await h.turn(s, next, [PUSH])
    expect([next, h.shown.length]).toEqual([next, shown])
  }
})

test('after a restart, only answers from the resumed work count', async () => {
  const h = harness(), s = mkSession('restart-old')
  await h.play(s, [DELETE])
  await h.play(s, [PUSH])
  h.restart()
  await h.turn(s, resumed, [PUSH], [DELETE])
  expect(h.shown).toEqual(['Should I proceed with deleting the old files?', 'Should I push the branch?', 'Should I proceed with deleting the old files?'])
})

test('an answer belongs to its session only', async () => {
  const h = harness()
  await h.play(mkSession('one'), [ask('Which database?')])
  await h.play(mkSession('two'), [ask('Which database?')])
  expect(h.shown).toHaveLength(2)
})

test('asking whether to continue is refused with instructions and never shown', async () => {
  const h = harness()
  const { results, events } = await h.play(mkSession('continue'), [ask('Continue implementation without more questions?', ['Yes (Recommended)', 'No'])])
  expect(h.shown).toEqual([])
  expect(results[0]).toContain(CONTINUE_QUESTION_REFUSED)
  expect(events.some(e => e.type === 'question_request')).toBe(false)
})

test('the reported loop reaches nobody and the turn ends', async () => {
  const h = harness(), loop = Array.from({ length: 30 }, () => [ask('Continue implementation without more questions?', ['Yes (Recommended)', 'No'])])
  const { results } = await h.play(mkSession('loop'), ...loop)
  expect(h.shown).toEqual([])
  expect(results.length).toBeLessThan(10)
})

test('the third question call in a row is refused, and so is every later one in that turn', async () => {
  const h = harness(), s = mkSession('limit')
  const { results } = await h.play(s, [ask('Which colour?')], [ask('Which size?')], [ask('Which font?')], [read], [ask('Which shape?')])
  expect(h.shown).toEqual(['Which colour?', 'Which size?'])
  expect(results[2]).toContain(QUESTION_LIMIT_REACHED)
  expect(results[4]).toContain(QUESTION_LIMIT_REACHED)
  expect(h.executed).toEqual(['ReadFile'])
  await h.play(s, [ask('Which font?')])
  expect(h.shown).toEqual(['Which colour?', 'Which size?', 'Which font?'])
})

test('a different tool call in between resets the count', async () => {
  const h = harness()
  await h.play(mkSession('reset'), [ask('Which colour?')], [ask('Which size?')], [read], [ask('Which font?')], [ask('Which shape?')])
  expect(h.shown).toEqual(['Which colour?', 'Which size?', 'Which font?', 'Which shape?'])
})

test('distinct questions still reach the person, even with the same words and other choices', async () => {
  const h = harness(q => q === 'Which one?' ? 'Red' : 'Yes')
  await h.play(mkSession('distinct'), [ask('Which one?', ['Red', 'Blue'])], [read], [ask('Which one?', ['Large', 'Small'])], [read], [ask('Should I proceed with deleting the production database?', ['Yes', 'No'])])
  expect(h.shown).toEqual(['Which one?', 'Which one?', 'Should I proceed with deleting the production database?'])
})

test('in a group of questions only the settled ones are skipped', async () => {
  const h = harness()
  const { results } = await h.play(mkSession('group'), [ask('Which colour?')], [[ASK, { questions: [
    { id: 'colour', question: 'Which colour?' }, { id: 'go', question: 'Should I continue?' }, { id: 'size', question: 'Which size?' },
  ] }]])
  expect(h.shown).toEqual(['Which colour?', 'Which size?'])
  expect(JSON.parse(results[1]!)).toEqual({ answers: [
    { question: 'Which colour?', answer: 'Yes', id: 'colour', note: ALREADY_ANSWERED_NOTE },
    { question: 'Should I continue?', id: 'go', error: CONTINUE_QUESTION_REFUSED },
    { question: 'Which size?', answer: 'Yes', id: 'size' },
  ] })
})

test('an unanswered question is not remembered', async () => {
  const h = harness(), s = mkSession('cancelled')
  const original = h.board.askDetailed.bind(h.board)
  h.board.askDetailed = async () => ({ answer: '', auto: false })
  await h.play(s, [ask('Which colour?')])
  h.board.askDetailed = original
  await h.play(s, [ask('Which colour?')])
  expect(h.shown).toEqual(['Which colour?'])
})

test('consent to use the screen is asked every time', async () => {
  const h = harness(), s = mkSession('consent'), q = 'May I take control of your screen?'
  await h.play(s, [ask(q)], [read], [ask(q)])
  expect(h.shown).toEqual([q, q])
})

test('permission requests are untouched: each call still asks, however many come in a row', async () => {
  const h = harness(() => 'Yes', 'manual'), s = mkSession('permissions'), write: Call = ['WriteFile', { file_path: 'same', content: 'x' }]
  const asked: string[] = [], request = h.board.permissionBroker.bind(h.board)
  h.board.permissionBroker = sessionId => {
    const broker = request(sessionId)
    return { ...broker, request: (req, signal) => {
      asked.push(req.toolCall.function.name)
      const pending = broker.request(req, signal)
      queueMicrotask(() => h.board.respondPermission(req.requestId, 'approve'))
      return pending
    } }
  }
  await h.play(s, [write], [write], [write], [write])
  expect(asked).toEqual(['WriteFile', 'WriteFile', 'WriteFile', 'WriteFile'])
  expect(h.executed).toHaveLength(4)
  expect(h.shown).toEqual([])
})
