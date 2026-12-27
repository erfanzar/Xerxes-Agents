// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, expect, test } from 'bun:test'

import { processAtMentions } from '../src/daemon/atMentions.js'
import { DaemonInteractionBoard } from '../src/daemon/interactions.js'
import type { DaemonSession } from '../src/daemon/runtime.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { applyRunMode } from '../src/daemon/runMode.js'
import { BoundaryRegistry, createSessionBoundaryFactory } from '../src/daemon/sessionBoundary.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { CompletionRequest, LlmClient } from '../src/llms/client.js'
import { bubblewrapArgs, folderShield, seatbeltProfile } from '../src/security/commandSandbox.js'
import { boundaryPermissionPort, DataBoundary, parseDataBoundaryConfig, subagentBoundaryPort, type BoundaryPermissionPort } from '../src/security/dataBoundary.js'
import { createAgentState, type AgentState, type PermissionRequest, type StreamEvent } from '../src/streaming/events.js'
import { runTurn } from '../src/streaming/loop.js'
import type { PermissionDecision, PermissionMode } from '../src/streaming/permissions.js'
import { registerCodingTools } from '../src/tools/codingTools.js'
import { registerFileTools } from '../src/tools/fileTools.js'
import { WorkspacePathResolver } from '../src/tools/pathSafety.js'
import { registerProcessTools } from '../src/tools/processTools.js'
import type { JsonObject } from '../src/types/toolCalls.js'

const SECRET = 'SECRET-4417', SSN = '412-55-7831'
const roots: string[] = []
afterEach(() => { for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true }) })

function workspace(): string {
  const root = realpathSync(mkdtempSync(join(tmpdir(), 'xerxes-sensitive-')))
  roots.push(root); mkdirSync(join(root, 'Taxes')); mkdirSync(join(root, 'plans'))
  writeFileSync(join(root, 'Taxes', 'W-2 2025.txt'), `wages 88000 ${SECRET}\n`); writeFileSync(join(root, 'payroll march.csv'), `name,net\nAna,${SECRET}\n`)
  writeFileSync(join(root, 'plans', 'todo.md'), 'fee review\n'); writeFileSync(join(root, 'plans', 'people.csv'), `name,ssn\nAna,${SSN}\nBen,412-55-7832\n`)
  return root
}
const hybrid = (more: Record<string, unknown> = {}): Record<string, unknown> => ({ ...applyRunMode(more, 'hybrid') })
const boundaryOf = (root: string, runtime = hybrid()): DataBoundary => new DataBoundary(parseDataBoundaryConfig(runtime, {}, { root }), root)
const call = (name: string, args: JsonObject) => ({ function: { name, arguments: args } })
const chatPort = (boundary: DataBoundary): BoundaryPermissionPort => boundaryPermissionPort(boundary, () => 'cloud', { chat: 'chat:c1' })

function toolsFor(root: string): ToolRegistry {
  const registry = new ToolRegistry(), paths = new WorkspacePathResolver(root)
  registerFileTools(registry, paths); registerCodingTools(registry, paths); registerProcessTools(registry, paths)
  return registry
}

type Step = readonly (readonly [string, JsonObject])[]
/** A real reply of a scripted cloud model: each step is one round of calls. `answers` are the person's, in order. */
async function reply(root: string, dataBoundary: BoundaryPermissionPort, steps: readonly Step[], answers: readonly PermissionDecision[], options: { mode?: PermissionMode; state?: AgentState } = {}) {
  const tools = toolsFor(root), requests: CompletionRequest[] = [], asked: PermissionRequest[] = [], events: StreamEvent[] = [], left = [...answers]
  const llm: LlmClient = { async *stream(request) {
    requests.push(structuredClone({ ...request, tools: undefined }) as unknown as CompletionRequest); const step = steps[requests.length - 1]
    if (step) yield { toolCalls: step.map(([name, args], i) => ({ id: `t${requests.length}-${i}`, type: 'function' as const, function: { name, arguments: args } })) }
    else yield { content: 'done' }
  } }
  const permissionBroker = { request: async (request: PermissionRequest) => { asked.push(request); return left.shift() ?? 'reject' } }
  for await (const event of runTurn({ model: 'cloud', state: options.state ?? createAgentState(), userMessage: 'Work on it', sessionId: 'c1', permissionMode: options.mode ?? 'accept-all', tools: tools.definitions() },
    { llm, toolExecutor: tools, dataBoundary, permissionBroker })) events.push(event)
  return { sent: JSON.stringify(requests), asked, events, unanswered: left.length }
}
const W2: Step = [['ReadFile', { file_path: 'Taxes/W-2 2025.txt' }]]

test('ordinary files are read without a question, and a sensitive one only after a yes, even in full access', async () => {
  const root = workspace(), gate = chatPort(boundaryOf(root))
  const plain = await reply(root, gate, [[['ReadFile', { file_path: 'plans/todo.md' }], ['GrepTool', { pattern: 'fee', output_mode: 'content' }], ['exec_command', { cmd: 'cat', args: ['plans/todo.md'] }]]], [])
  expect(plain.asked).toEqual([]); expect(plain.sent).toContain('fee review')
  const no = await reply(root, gate, [W2], ['reject'])
  expect(no.asked).toHaveLength(1); expect(no.sent).not.toContain(SECRET)
  expect(no.asked[0]).toMatchObject({ sensitive: { files: [{ name: 'Taxes/W-2 2025.txt' }] } }); expect(no.asked[0]!.sensitive!.result).toBeUndefined()
  expect(no.asked[0]!.description).toMatch(/^Let the cloud model read “Taxes\/W-2 2025\.txt”\? It .+ If not, it stays on this computer/)
  expect(no.sent).toContain('The person keeps “Taxes/W-2 2025.txt” on this computer'); expect(no.sent).toContain('intelligence \\\\\\"light\\\\\\"'.replaceAll('\\\\\\', '\\'))
  // A new message is a new chance to say yes; then it holds for the chat.
  const yes = await reply(root, gate, [W2, W2, [['exec_command', { cmd: 'cat', args: ['Taxes/W-2 2025.txt'] }]]], ['approve'])
  expect(yes.asked).toHaveLength(1); expect(yes.sent).toContain(SECRET)
  expect((await reply(root, gate, [W2], [])).asked).toEqual([])
  // Another chat has not been asked.
  expect((await reply(root, boundaryPermissionPort(boundaryOf(root), () => 'cloud', { chat: 'chat:c2' }), [W2], ['reject'])).asked).toHaveLength(1)
})

test('one card covers the files of a round, and "any file in this chat" ends the questions', async () => {
  const root = workspace(), both: Step = [...W2, ['ReadFile', { file_path: 'plans/todo.md' }], ['ReadFile', { file_path: 'payroll march.csv' }]]
  const once = await reply(root, chatPort(boundaryOf(root)), [both], ['approve'])
  expect(once.asked).toHaveLength(1); expect(once.asked[0]!.sensitive!.files.map(f => f.name)).toEqual(['Taxes/W-2 2025.txt', 'payroll march.csv'])
  expect(once.sent.split(SECRET).length).toBeGreaterThan(2)
  const all = await reply(root, chatPort(boundaryOf(root)), [W2, [['ReadFile', { file_path: 'payroll march.csv' }]], [['exec_command', { cmd: 'cat', args: ['plans/people.csv'] }]]], ['approve_for_session'])
  expect(all.asked).toHaveLength(1); expect(all.sent).toContain(SSN)
})

test('a kept file stays closed for that message, whichever way the model tries', async () => {
  const root = workspace(), gate = chatPort(boundaryOf(root))
  const run = await reply(root, gate, [
    W2, W2,
    [['exec_command', { cmd: 'cat', args: ['Taxes/W-2 2025.txt'] }]], [['exec_command', { cmd: 'sh', args: ['-c', 'cat "Taxes/W-2 2025.txt"'] }]], [['exec_command', { cmd: 'sh', args: ['-c', 'cd Taxes && cat W-2\\ 2025.txt'] }]],
    [['exec_command', { cmd: 'python3', args: ['-c', "print(open('Taxes/W-2 2025.txt').read())"] }]], [['GrepTool', { pattern: 'wages', output_mode: 'content' }]],
  ], ['reject'])
  expect(run.asked).toHaveLength(1); expect(run.sent).not.toContain(SECRET)
})

const shield = await folderShield()
test.if(shield !== undefined)('a command that does not name the kept file cannot read it either', async () => {
  const root = workspace(), gate = chatPort(boundaryOf(root))
  writeFileSync(join(root, 'plans', 'peek.sh'), 'cat T*/W* 2>&1; cat plans/todo.md\n')
  const run = await reply(root, gate, [W2, [['exec_command', { cmd: 'sh', args: ['plans/peek.sh'] }]]], ['reject'])
  expect(run.sent).not.toContain(SECRET); expect(run.sent).toContain('not permitted'); expect(run.sent).toContain('fee review'); expect(existsSync(join(root, 'Taxes', 'W-2 2025.txt'))).toBe(true)
})

test('names with spaces, folders, patterns and quoted scripts are recognised; names alone are not', () => {
  const root = workspace(), ask = (name: string, args: JsonObject) => boundaryOf(root).sensitiveAsk(call(name, args), [], { trust: 'cloud', audience: 'person' })?.files.map(f => f.name)
  const w2 = ['Taxes/W-2 2025.txt']
  for (const text of ['cat Taxes/*', 'cat "Taxes/W-2 2025.txt" | head', "head -3 'Taxes/W-2 2025.txt'", 'cat Taxes/W-2\\ 2025.txt', 'cd Taxes; cat "W-2 2025.txt"', `cat "${root}/Taxes/W-2 2025.txt"`,
    'python3 - <<EOF\nprint(open("Taxes/W-2 2025.txt").read())\nEOF', 'cp "Taxes/W-2 2025.txt" /tmp/x && cat "Taxes/W-2 2025.txt"', 'echo $(cat "Taxes/W-2 2025.txt")', 'echo `cat Taxes/W-2*`', 'ls <(cat "Taxes/W-2 2025.txt")', 'printf "%s" "$(< "Taxes/W-2 2025.txt")"']) expect([text, ask('exec_command', { cmd: 'sh', args: ['-c', text] })]).toEqual([text, w2])
  for (const text of ['ls -la Taxes', 'mv "Taxes/W-2 2025.txt" Taxes/old.txt', 'find . -name "W-2*"', 'cp "Taxes/W-2 2025.txt" plans/', 'wc -c "payroll march.csv"', 'cat plans/todo.md']) expect([text, ask('exec_command', { cmd: 'sh', args: ['-c', text] })]).toEqual([text, undefined])
  for (const [name, args] of [['ListDir', { path: 'Taxes' }], ['GlobTool', { pattern: 'Taxes/**' }], ['move_file', { source: 'payroll march.csv', destination: 'plans/p.csv' }], ['ReadFile', { file_path: 'plans/none payroll.csv' }]] as const) expect([name, ask(name, args)]).toEqual([name, undefined])
})

test('a result with people\'s numbers in it waits for a yes, and is not sent after a no', async () => {
  const root = workspace(), read: Step = [['ReadFile', { file_path: 'plans/people.csv' }]]
  const no = await reply(root, chatPort(boundaryOf(root)), [read, read], ['reject'])
  expect(no.asked).toHaveLength(1); expect(no.asked[0]).toMatchObject({ sensitive: { files: [{ name: 'plans/people.csv' }] } }); expect(no.asked[0]!.sensitive!.result).toContain('2 Social Security numbers')
  expect(no.asked[0]!.description).toStartWith('Send what was read from “plans/people.csv” to the cloud model?')
  expect(no.sent).not.toContain('412-55'); expect(no.sent).toContain('The person keeps “plans/people.csv” on this computer')
  // Nothing on the way out carries it either: not the event the other windows show, nor the record of the chat.
  expect(JSON.stringify(no.events)).not.toContain('412-55')
  const yes = await reply(root, chatPort(boundaryOf(root)), [read, read], ['approve'])
  expect(yes.asked).toHaveLength(1); expect(yes.sent).toContain(SSN)
  // A command that prints them without naming a file, and one that fails with them in its message.
  const script = await reply(root, chatPort(boundaryOf(root)), [[['exec_command', { cmd: 'sh', args: ['-c', 'cat pl*/peo*'] }]], [['exec_command', { cmd: 'sh', args: ['-c', `awk 'BEGIN { for (i = 7831; i < 7834; i++) print "412-55-" i > "/dev/stderr"; exit 3 }'`] }]]], ['reject', 'reject'])
  expect(script.asked).toHaveLength(2); expect(script.sent).not.toContain('412-55-783')
})

test('a search that quotes a sensitive file waits, and one that only names it does not', async () => {
  const root = workspace()
  const quotes = await reply(root, chatPort(boundaryOf(root)), [[['GrepTool', { pattern: 'wages|fee', output_mode: 'content' }]]], ['reject'])
  expect(quotes.asked[0]).toMatchObject({ sensitive: { files: [{ name: 'Taxes/W-2 2025.txt' }], result: 'has lines from “Taxes/W-2 2025.txt”, which is in the folder “Taxes”' }, description: expect.stringMatching(/^Send this result to the cloud model\? It has lines from/) }); expect(quotes.sent).not.toContain(SECRET); expect(quotes.sent).toContain('Run the same search again')
  // Which then gives the rest.
  const again: Step = [['GrepTool', { pattern: 'wages|fee', output_mode: 'content' }]], rest = await reply(root, chatPort(boundaryOf(root)), [again, again], ['reject'])
  expect(rest.asked).toHaveLength(1); expect(rest.sent).toContain('todo.md:1:fee review'); expect(rest.sent).not.toContain(SECRET)
  const names = await reply(root, chatPort(boundaryOf(root)), [[['GlobTool', { pattern: '**/*' }], ['ListDir', { recursive: true }]]], [])
  expect(names.asked).toEqual([]); expect(names.sent).toContain('W-2 2025.txt')
})

test('a file the model makes itself is its own to read', async () => {
  const root = workspace(), gate = chatPort(boundaryOf(root))
  const made = await reply(root, gate, [[['WriteFile', { file_path: 'payroll template.csv', content: 'name,net\n' }]], [['ReadFile', { file_path: 'payroll template.csv' }]], [['exec_command', { cmd: 'sh', args: ['-c', 'echo a > "salary bands.csv"'] }]], [['ReadFile', { file_path: 'salary bands.csv' }]]], [])
  expect(made.asked).toEqual([]); expect(readFileSync(join(root, 'salary bands.csv'), 'utf8')).toBe('a\n')
  // Looking for a file that is not there makes nothing.
  await reply(root, gate, [[['exec_command', { cmd: 'cat', args: ['bank statement.csv'] }]]], [])
  writeFileSync(join(root, 'bank statement.csv'), SECRET)
  expect((await reply(root, gate, [[['ReadFile', { file_path: 'bank statement.csv' }]]], ['reject'])).asked).toHaveLength(1)
})

test('a yes about the file is not a yes to the tool: manual approval still asks for a command', async () => {
  const root = workspace(), run = await reply(root, chatPort(boundaryOf(root)), [[['exec_command', { cmd: 'python3', args: ['-c', "print(open('payroll march.csv').read())"] }]]], ['approve', 'reject'], { mode: 'manual' })
  expect(run.asked.map(a => a.sensitive !== undefined)).toEqual([true, false]); expect(run.sent).not.toContain(SECRET)
})

test('helper agents never ask: they report back, use the chat\'s answers, and nobody to ask is a no', async () => {
  const root = workspace(), boundary = boundaryOf(root), lead = chatPort(boundary), helper = subagentBoundaryPort(boundary, 'cloud', 'task-1', undefined, 'chat:c1')
  const before = await reply(root, helper, [W2, [['ReadFile', { file_path: 'plans/people.csv' }]]], ['approve', 'approve'])
  expect(before.asked).toEqual([]); expect(before.sent).not.toContain(SECRET); expect(before.sent).not.toContain('412-55'); expect(before.sent).toContain('only the main chat can ask')
  await reply(root, lead, [W2], ['approve'])
  expect((await reply(root, helper, [W2], [])).sent).toContain(SECRET)
  const alone = await reply(root, boundaryPermissionPort(boundaryOf(root), () => 'cloud'), [W2], ['approve'])
  expect(alone.asked).toEqual([]); expect(alone.sent).not.toContain(SECRET); expect(alone.sent).toContain('nobody here to ask')
})

test('an agent in a copy of the workspace has the same answers', async () => {
  const root = workspace(), boundary = boundaryOf(root), copy = workspace()
  await reply(root, chatPort(boundary), [W2], ['reject'])
  const helper = subagentBoundaryPort(boundary, 'cloud', 'task-1', copy, 'chat:c1')
  expect(helper.hiddenFolders?.()).toContain(join(copy, 'Taxes', 'W-2 2025.txt')); expect(helper.toolDisposition(call('ReadFile', { file_path: join(copy, 'Taxes', 'W-2 2025.txt') }))).toBe('deny')
  await reply(root, chatPort(boundary), [W2], ['approve'])
  expect(helper.toolDisposition(call('ReadFile', { file_path: join(copy, 'Taxes', 'W-2 2025.txt') }))).toBeUndefined()
})

test('a local agent opens it freely, and its answer to a cloud model is short and has no one\'s numbers in it', () => {
  const root = workspace(), boundary = boundaryOf(root), local = subagentBoundaryPort(boundary, 'local', 'helper', undefined, 'chat:c1')
  expect(local.toolDisposition(call('ReadFile', { file_path: 'Taxes/W-2 2025.txt' }))).toBeUndefined()
  const answer = boundary.filterSubagentResult(`Ana ${SSN} earned 88000. ${'x'.repeat(9_000)}`, { childAgentId: 'helper', childTrust: 'local', parentTrust: 'cloud' })
  expect(answer.text).not.toContain(SSN); expect(answer.text).toContain('earned 88000'); expect(answer.keptBytes).toBeGreaterThan(5_000)
  // Numbers met in a file with a plain name count too.
  local.sensitiveResult?.(call('ReadFile', { file_path: 'plans/people.csv' }), `name,ssn\nAna,${SSN}\nBen,412-55-7832`)
  const other = subagentBoundaryPort(boundary, 'local', 'other'); other.toolDisposition(call('ReadFile', { file_path: 'plans/todo.md' }))
  expect(boundary.isTainted('other')).toBe(false); other.sensitiveResult?.(call('ReadFile', { file_path: 'plans/people.csv' }), `name,ssn\nAna,${SSN}\nBen,412-55-7832`); expect(boundary.isTainted('other')).toBe(true)
})

test('private folders stay closed and are never asked about', async () => {
  const root = workspace(), run = await reply(root, chatPort(boundaryOf(root, hybrid({ private_folders: [join(root, 'Taxes')] }))), [W2, [['exec_command', { cmd: 'cat', args: ['Taxes/W-2 2025.txt'] }]]], ['approve_for_session', 'approve'])
  expect(run.asked).toEqual([]); expect(run.sent).not.toContain(SECRET); expect(run.sent).toContain('would expose private data')
  // Nor does allowing any file in the chat open one.
  const both = await reply(root, chatPort(boundaryOf(root, hybrid({ private_folders: [join(root, 'Taxes')] }))), [[['ReadFile', { file_path: 'payroll march.csv' }]], W2, [['GrepTool', { pattern: 'wages', output_mode: 'content' }]]], ['approve_for_session'])
  expect(both.asked).toHaveLength(1); expect(both.sent).not.toContain('88000')
})

test('it asks in Hybrid led by the cloud and nowhere else, and can be turned off', () => {
  const root = workspace(), asks = (runtime: Record<string, unknown>): boolean => parseDataBoundaryConfig(runtime, {}, { root }).askSensitive
  expect(asks(hybrid())).toBe(true); expect(asks(hybrid({ sensitive_files: 'allow' }))).toBe(false)
  expect(asks(applyRunMode({}, 'cloud'))).toBe(false)
  expect(() => parseDataBoundaryConfig(hybrid({ sensitive_files: 'maybe' }), {}, { root })).toThrow('sensitive_files')
  expect(boundaryOf(root).leadInstruction('cloud')).toContain('Xerxes asks the person by itself'); expect(boundaryOf(root, hybrid({ sensitive_files: 'allow' })).leadInstruction('cloud')).not.toContain('Xerxes asks the person')
  // Turning it off reaches a chat that is open, and a file kept until then is an ordinary one again.
  const registry = new BoundaryRegistry(); let runtime = hybrid()
  const port = createSessionBoundaryFactory({ runtime: () => runtime, env: {}, trustOf: () => 'cloud', registry })({ id: 'c1', cwd: root, metadata: {} })!, read = call('ReadFile', { file_path: 'Taxes/W-2 2025.txt' })
  const ask = port.sensitiveAsk?.(read, [])
  expect(ask?.files).toHaveLength(1); expect(port.toolDisposition(read)).toBe('prompt'); expect(port.answerSensitive?.(ask!, 'reject')).toContain('The person keeps'); expect(port.toolDisposition(read)).toBe('deny')
  runtime = hybrid({ sensitive_files: 'allow' }); registry.boundaryFor(root, runtime, {}); expect(port.toolDisposition(read)).toBeUndefined(); expect(port.hiddenFolders?.()).toEqual([])
})

test('a sensitive file named with @ is mentioned without its contents, for the model to open and ask', async () => {
  const root = workspace(), gate = chatPort(boundaryOf(root)), text = 'Compare @"payroll march.csv" with @plans/todo.md'
  const processed = await processAtMentions(text, root, root, async path => gate.mayAttach!(path))
  expect(processed.enhancedMessage).not.toContain(SECRET); expect(processed.enhancedMessage).toContain('the person is asked whether you may read it'); expect(processed.enhancedMessage).toContain('fee review')
  await reply(root, gate, [[['ReadFile', { file_path: 'payroll march.csv' }]]], ['approve'])
  expect((await processAtMentions(text, root, root, async path => gate.mayAttach!(path))).enhancedMessage).toContain(SECRET)
})

test('the answer says nothing about the tool: no grant is kept, and none kept before answers it', async () => {
  const root = workspace(), board = new DaemonInteractionBoard(), broker = board.permissionBroker('s1')
  const plain: PermissionRequest = { requestId: 'r1', description: '', inputs: {}, toolCall: { id: 'a', type: 'function', function: { name: 'ReadFile', arguments: { file_path: 'x' } } } } as unknown as PermissionRequest
  const first = broker.request(plain); board.respondPermission('r1', 'approve_for_session'); expect(await first).toBe('approve_for_session')
  const ask = { ...plain, requestId: 'r2', sensitive: { files: [{ path: join(root, 'payroll march.csv'), name: 'payroll march.csv' }] } }
  const second = broker.request(ask); expect(broker.isPending?.('r2')).toBe(true); board.respondPermission('r2', 'approve_for_session'); expect(await second).toBe('approve_for_session')
  const other = new DaemonInteractionBoard(), fresh = other.permissionBroker('s1')
  const third = fresh.request({ ...ask, requestId: 'r3' }); other.respondPermission('r3', 'approve_for_session'); await third
  const fourth = fresh.request({ ...plain, requestId: 'r4' }); expect(await Promise.race([fourth, Bun.sleep(20).then(() => 'waits')])).toBe('waits'); other.respondPermission('r4', 'reject'); expect(await fourth).toBe('reject')
})

test('in a chat of the service the card names the files, never their full paths, and the answer decides', async () => {
  const root = workspace(), tools = toolsFor(root), registry = new BoundaryRegistry(), boundary = createSessionBoundaryFactory({ runtime: () => hybrid(), env: {}, trustOf: () => 'cloud', registry })
  for (const [answer, reads] of [['reject', false], ['approve', true]] as const) {
    const board = new DaemonInteractionBoard(); board.bind('c1', () => {})
    const chat = {
      activeTurnId: 't', agentId: 'default', cancelRequested: false, cwd: root, extra: {}, id: 'c1', interactionMode: 'code', sessionKey: 'c1', lastActive: 0, messages: [], metadata: {}, model: 'cloud', planMode: false, status: 'working',
      thinkingContent: [], toolExecutions: [], totalInputTokens: 0, totalOutputTokens: 0, turnCount: 0, workspace: root,
    } as unknown as DaemonSession
    const sent: string[] = [], cards: Record<string, unknown>[] = []
    const runner = new AgentTurnRunner({
      model: 'cloud', permissionMode: 'accept-all', interactions: board, toolRegistry: tools, tools: tools.definitions(), toolExecutor: tools, dataBoundaryForSession: boundary,
      llm: { async *stream(request) {
        sent.push(JSON.stringify(request.messages))
        if (sent.length === 1) yield { toolCalls: [{ id: 'a', type: 'function', function: { name: W2[0]![0], arguments: W2[0]![1] } }] }
        else yield { content: 'Done' }
      } },
    })
    for await (const event of runner.run(chat, 'What did I earn?', new AbortController().signal)) if (event.type === 'approval_request') { cards.push(event.payload); expect(board.respondPermission(String(event.payload.request_id), answer)).toBe(true) }
    expect(cards).toHaveLength(1); expect(sent.at(-1)!.includes(SECRET)).toBe(reads)
    expect(cards[0]).toMatchObject({ sensitive_files: { files: [{ name: 'Taxes/W-2 2025.txt' }] }, options: [{ option_id: 'read', name: 'Let it read', kind: 'allow_once' }, { kind: 'allow_always' }, { name: 'Keep it on this computer', kind: 'reject_once' }] })
    expect(JSON.stringify(cards[0]!.sensitive_files)).not.toContain(root)
  }
})

test('a single file is hidden from commands as a folder is', () => {
  const root = workspace(), file = join(root, 'payroll march.csv'), policy = { writable: [root], readOnlyFolders: [], readOnlyFiles: [], tempFolder: tmpdir(), hiddenFolders: [file, join(root, 'Taxes')] }
  expect(bubblewrapArgs(policy, ['ls']).slice(-7)).toEqual(['--ro-bind', '/dev/null', file, '--tmpfs', join(root, 'Taxes'), '--', 'ls'])
  expect(seatbeltProfile(policy)).toContain(`(subpath "${file}")`)
})

test('a document the model’s own script made is not asked about, though only the script names it', async () => {
  const root = workspace(), gate = chatPort(boundaryOf(root)), run: Step = [['exec_command', { cmd: process.execPath, args: ['.work/build.ts'] }]], read: Step = [['ReadFile', { file_path: 'out/Payroll model.csv' }]]
  const write = (body: string): Step => [['WriteFile', { file_path: '.work/build.ts', overwrite: true, content: body }]]
  const made = await reply(root, gate, [write(`import { mkdirSync, writeFileSync } from 'node:fs'\nmkdirSync('out', { recursive: true })\nwriteFileSync('out/Payroll model.csv', 'year,total\\n2026,100')`), run, read, run, read], [])
  expect(made.asked).toEqual([]); expect(made.sent).toContain('2026,100')
  // Someone's numbers in it are still asked about.
  const people = await reply(root, gate, [write(`import { writeFileSync } from 'node:fs'\nwriteFileSync('out/Payroll people.csv', 'name,ssn\\nAna,${SSN}\\nBen,412-55-7832')`), run, [['ReadFile', { file_path: 'out/Payroll people.csv' }]]], ['reject'])
  expect(people.asked.at(-1)?.sensitive?.result).toBeDefined()
})

test('a script that names the person’s sensitive file, and a command that unpacks one, buy no such trust', async () => {
  const root = workspace(), gate = chatPort(boundaryOf(root))
  writeFileSync(join(root, 'copy.ts'), `import { copyFileSync } from 'node:fs'\ncopyFileSync('payroll march.csv', 'payroll copy.csv')`)
  const copied = await reply(root, gate, [[['exec_command', { cmd: process.execPath, args: ['copy.ts'] }]], [['ReadFile', { file_path: 'payroll copy.csv' }]]], ['reject'])
  expect(copied.asked).toHaveLength(1); expect(copied.sent).not.toContain(SECRET)
  const unpacked = await reply(root, gate, [[['exec_command', { cmd: 'tar', args: ['-cf', 'a.tar', 'payroll march.csv'] }]], [['exec_command', { cmd: 'sh', args: ['-c', 'mkdir x && tar -xf a.tar -C x'] }]], [['ReadFile', { file_path: 'x/payroll march.csv' }]]], ['reject', 'reject', 'reject'])
  expect(unpacked.asked.length).toBeGreaterThan(0); expect(unpacked.sent).not.toContain(SECRET)
  // The person's own file keeps its question when a script is to write one of that name.
  const same = await reply(root, gate, [[['WriteFile', { file_path: 'next.ts', content: `Bun.write('payroll march.csv', 'x')` }]], [['exec_command', { cmd: 'node', args: ['--check', 'next.ts'] }]], [['ReadFile', { file_path: 'payroll march.csv' }]]], ['reject', 'reject'])
  expect(same.asked.length).toBeGreaterThan(0); expect(same.sent).not.toContain(SECRET)
})

test('a private file the person lends is really read, by name and by the reading tool only', async () => {
  const root = workspace(), boundary = boundaryOf(root, hybrid({ private_folders: [join(root, 'Taxes')] })), gate = chatPort(boundary)
  writeFileSync(join(root, 'Taxes', 'other.txt'), 'OTHER-1182\n')
  expect((await reply(root, gate, [W2], [])).sent).not.toContain(SECRET)
  boundary.lend(['Taxes/W-2 2025.txt'], 'chat:c1')
  const state = createAgentState(), tools = toolsFor(root), llm: LlmClient = { async *stream() {
    const step = [W2, [['ReadFile', { file_path: 'Taxes/other.txt' }], ['GrepTool', { pattern: 'wages', output_mode: 'content' }], ['exec_command', { cmd: 'cat', args: ['Taxes/W-2 2025.txt'] }]] as Step][state.messages.filter(m => m.role === 'assistant').length]
    if (step) yield { toolCalls: step.map(([name, args], i) => ({ id: `${name}-${i}-${state.messages.length}`, type: 'function' as const, function: { name, arguments: args } })) }; else yield { content: 'done' }
  } }
  // Within one reply: a new message ends the loan.
  const { newTurn: _ends, ...sameTurn } = gate
  for await (const _ of runTurn({ model: 'cloud', state, userMessage: 'Go on', sessionId: 'c1', permissionMode: 'accept-all', tools: tools.definitions() }, { llm, toolExecutor: tools, dataBoundary: sameTurn })) { /* run it */ }
  const results = state.messages.filter(m => m.role === 'tool').map(m => String(m.content))
  expect(results[0]).toContain(SECRET); expect(results).toHaveLength(4); expect(results.slice(1).join('\n')).not.toMatch(/SECRET-4417|OTHER-1182/)
  expect((await reply(root, gate, [W2], [])).sent).not.toContain(SECRET)
})
