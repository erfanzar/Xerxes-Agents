// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, beforeEach, expect, test } from 'bun:test'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { BUILTIN_AGENTS } from '../src/agents/definitions.js'
import { helperStart, PRIVATE_HELPER_REPLY_BUDGET, PRIVATE_HELPER_THINKING, privateHelperPrompt, privateHelperTools } from '../src/daemon/privateHelper.js'
import { PrivateWait } from '../src/daemon/privateWait.js'
import { DaemonSubagentEventBus } from '../src/daemon/subagentEvents.js'
import { createNativeSubagentHost, type NativeSubagentHostOptions } from '../src/daemon/subagentHost.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { type CompletionRequest, type LlmClient, OpenAiCompatibleClient, ProviderConnectTimeoutError } from '../src/llms/client.js'
import { DataBoundary, parseDataBoundaryConfig } from '../src/security/dataBoundary.js'
import { registerClaudeAgentTools } from '../src/tools/claudeTools/agentOps.js'
import { registerCoreTools } from '../src/tools/index.js'

let root = ''
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'xerxes-private-helper-'))
  await mkdir(join(root, 'Private'))
  await writeFile(join(root, 'Private', 'Pay 2026.csv'), 'name,team,pay\nAda,Support,10\nBo,Support,20\nCy,Sales,90\nDi,Support,30\nEl,Sales,1\n')
  await writeFile(join(root, 'Private', 'review.md'), 'Rating: 3 out of 5\n')
})
afterEach(async () => { await rm(root, { recursive: true, force: true }) })

const registry = (): ToolRegistry => { const tools = new ToolRegistry(); registerCoreTools(tools, { workspaceRoot: root, includeWebTools: false }); return tools }
const names = (brief: string): string[] => privateHelperTools(registry().definitions(), brief).map(t => t.function.name)
const start = (brief: string) => helperStart(brief, root, names(brief))

function host(llm: LlmClient, extra: Partial<NativeSubagentHostOptions> = {}) {
  const tools = registry(), boundary = new DataBoundary(parseDataBoundaryConfig({ mode: 'hybrid', private_folders: [join(root, 'Private')], boundary: { mode: 'hybrid' } }, {}, { root }), root)
  return createNativeSubagentHost({
    agentDefinitions: BUILTIN_AGENTS, cwd: root, eventBus: new DaemonSubagentEventBus(), llm, model: 'local-model', permissionMode: 'accept-all', tools: tools.definitions(), toolExecutor: tools,
    dataBoundaryFor: () => boundary, trustOfProfile: () => 'local', sourceTrust: () => 'cloud', promptProfileFor: () => 'lean', ...extra,
  })
}

test('a private job gets only the tools it calls for', () => {
  expect(names('Read Private/review.md and tell me the rating.')).toEqual(['ReadFile', 'WriteFile', 'exec_command'])
  expect(names('Put the notices in a PDF named notices.pdf.')).toContain('PdfWriter')
  expect(names('Read "Private/Claims.xlsx".')).toEqual(expect.arrayContaining(['XlsxConvert', 'XlsxWriter']))
  expect(names('Use GlobTool to list the folder.')).toContain('GlobTool')
  const prompt = privateHelperPrompt({ cwd: root, date: '2026-12-27 Sunday', toolNames: ['ReadFile', 'WriteFile', 'exec_command'] })
  expect(prompt.length).toBeLessThan(2_200)
  expect(prompt).toContain('Never add up, average, count or sort in your head')
})

test('a script in the brief runs first and is not sent to the model twice', () => {
  const { message, calls } = start('File: "Private/Pay 2026.csv". Give the average.\n```python\nprint(1)\n```\nReply in one line.')
  expect(calls.map(c => c.function)).toEqual([{ name: 'exec_command', arguments: { cmd: 'python3', args: ['-'], stdin: 'print(1)\n' } }])
  expect(message).not.toContain('print(1)')
  expect(message).toContain('Reply in one line.')
})

test('named files are opened, a table only at its top, and files still to be made are not', () => {
  const { calls } = start('Read "Private/review.md" and "Private/Pay 2026.csv", then save "Private/summary.md". Paths like ../x.md do not matter.')
  expect(calls.map(c => c.function.arguments)).toEqual([{ file_path: 'Private/review.md', max_chars: 16_000 }, { file_path: 'Private/Pay 2026.csv', limit: 4 }])
})

test('a name with an apostrophe in it is one name', async () => {
  await writeFile(join(root, 'Private', "Ada's notes.md"), 'x')
  expect(start('Read "Private/Ada\'s notes.md" and say what Bo\'s part is.').calls.map(c => c.function.arguments.file_path)).toEqual(["Private/Ada's notes.md"])
})

test('a workbook is turned into a table a script can read', async () => {
  await writeFile(join(root, 'Private', 'Claims (1).xlsx'), 'x')
  expect(start('Read "Private/Claims (1).xlsx".').calls.map(c => c.function)).toEqual([{ name: 'XlsxConvert', arguments: { path: 'Private/Claims (1).xlsx', output_path: join('Private', '.work', 'Claims (1).csv'), overwrite: true } }])
})

test('the helper starts with its files open, thinks within a limit, and what it says counts as private', async () => {
  const requests: CompletionRequest[] = [], llm: LlmClient = { async *stream(request) { requests.push(request); yield { content: 'Rating: 3 out of 5' } } }
  const kit = host(llm)
  try {
    const child = await kit.managerPort.spawn({ message: 'Read "Private/review.md". What is the rating?', title: 'Rating', promptProfile: 'coder', sourceAgentId: 'chat-1' })
    const { completed: [done] } = await kit.managerPort.wait([child.id], 5_000)
    expect(done?.status).toBe('completed')
    expect(requests).toHaveLength(1)
    expect(requests[0]?.thinking).toEqual(PRIVATE_HELPER_THINKING)
    expect(requests[0]?.tools?.map(t => t.function.name)).toEqual(['ReadFile', 'WriteFile', 'exec_command'])
    expect(JSON.stringify(requests[0]?.messages)).toContain('Rating: 3 out of 5')
    expect(done?.lastOutput).toContain('which read private data')
  } finally { await kit.manager.shutdown() }
})

test('an agent on a cloud model keeps its own tools and rules', async () => {
  const requests: CompletionRequest[] = [], llm: LlmClient = { async *stream(request) { requests.push(request); yield { content: 'ok' } } }
  const kit = host(llm, { trustOfProfile: () => 'cloud' })
  try {
    const child = await kit.managerPort.spawn({ message: 'Summarize the plan.', title: 'Plan', promptProfile: 'coder', sourceAgentId: 'chat-1' })
    await kit.managerPort.wait([child.id], 5_000)
    expect(requests[0]?.thinking).toBeUndefined()
    expect(requests[0]?.tools?.length).toBeGreaterThan(10)
  } finally { await kit.manager.shutdown() }
})

test('Stop ends the work on the model of this computer and leaves cloud agents running', async () => {
  let aborted = 0
  const llm: LlmClient = { async *stream(_request, signal) { await new Promise((_, reject) => signal?.addEventListener('abort', () => { aborted += 1; reject(signal.reason) }, { once: true })); yield {} } }
  const local = host(llm), cloud = host(llm, { trustOfProfile: () => 'cloud' })
  try {
    const spawn = { message: 'Work on it.', title: 'Work', promptProfile: 'coder', sourceAgentId: 'chat-1' }
    await local.managerPort.spawn(spawn); await cloud.managerPort.spawn(spawn); await Bun.sleep(30)
    expect(local.interruptLocal('another-chat')).toBe(0)
    expect(local.interruptLocal('chat-1')).toBe(1)
    expect(cloud.interruptLocal('chat-1')).toBe(0)
    await Bun.sleep(30)
    expect(aborted).toBe(1)
    expect(local.manager.listTasks()[0]?.status).toBe('cancelled')
  } finally { await local.manager.shutdown(); await cloud.manager.shutdown() }
})

test('the thinking limit reaches a llama.cpp server under the names it knows', async () => {
  let body: Record<string, unknown> = {}
  const client = new OpenAiCompatibleClient({
    providerName: 'custom', baseUrl: 'http://127.0.0.1:9/v1', apiKey: 'x',
    fetchImplementation: async (_input, init) => { body = JSON.parse(String(init?.body)) as Record<string, unknown>; return new Response('data: [DONE]\n\n', { headers: { 'content-type': 'text/event-stream' } }) },
  })
  for await (const delta of client.stream({ model: 'local-model', messages: [{ role: 'user', content: 'hi' }], thinking: PRIVATE_HELPER_THINKING })) void delta
  expect(body).toMatchObject({ thinking_budget_tokens: PRIVATE_HELPER_THINKING.budgetTokens, reasoning_budget_message: PRIVATE_HELPER_THINKING.wrapUp })
  expect(PRIVATE_HELPER_REPLY_BUDGET.maxReasoningTokens).toBeGreaterThan(PRIVATE_HELPER_THINKING.budgetTokens!)
})

test('a silent local server is called busy, not missing', () => {
  expect(new ProviderConnectTimeoutError('127.0.0.1:11581', 300_000).message).toContain('probably still busy with earlier work')
  expect(new ProviderConnectTimeoutError('api.example.com:443', 300_000).message).toBe('cannot reach api.example.com:443 within 300s')
})

test('the model that waits on private work is told what the person chose', async () => {
  const llm: LlmClient = { async *stream(_request, signal) { await new Promise((_, reject) => signal?.addEventListener('abort', () => reject(signal.reason), { once: true })); yield {} } }
  const kit = host(llm), asked: string[] = [], lent: string[] = [], tools = new ToolRegistry()
  const privateWait = new PrivateWait({
    running: chat => kit.privateWork(chat), finished: ids => kit.managerPort.wait(ids, 60_000), stop: id => { kit.manager.cancel(id) }, lend: (_chat, files) => { lent.push(...files) },
    ask: async (_chat, q) => { asked.push(q.question); return q.options![1]! }, reportError: e => { throw e }, askAfterMs: 20,
  })
  registerClaudeAgentTools(tools, { manager: kit.managerPort, privateWait })
  try {
    for (const [name, inputs] of [['AgentTool', { prompt: 'Read "Private/review.md". What is the rating?', title: 'Rating' }], ['AwaitAgents', { timeout_seconds: 5 }]] as const) {
      if (name === 'AwaitAgents') await kit.managerPort.spawn({ message: 'Read "Private/review.md" again.', title: 'Again', promptProfile: 'coder', sourceAgentId: 'chat-1' })
      const result = JSON.stringify(await tools.execute({ id: 'c1', type: 'function', function: { name, arguments: { ...inputs } } }, { metadata: {}, sessionId: 'chat-1' }))
      expect(result).toContain('cancelled'); expect(result).toContain('for this message only')
    }
    expect(asked).toHaveLength(2); expect(asked[0]).toContain('“review.md”'); expect(lent).toEqual(['Private/review.md', 'Private/review.md'])
  } finally { await kit.manager.shutdown() }
})

test('a brief that is only a script answers with what it prints, without the model', async () => {
  let asked = 0
  const kit = host({ async *stream() { asked += 1; yield { content: 'from the model' } } })
  const run = async (message: string) => { const child = await kit.managerPort.spawn({ message, title: 'Sum', promptProfile: 'coder', sourceAgentId: 'chat-1' }); return (await kit.managerPort.wait([child.id], 20_000)).completed[0]?.lastOutput }
  try {
    const script = '```python\nimport csv\nrows=[r for r in csv.DictReader(open("Private/Pay 2026.csv")) if r["team"]=="Support"]\nprint("people", len(rows), "average", sum(int(r["pay"]) for r in rows)/len(rows))\n```'
    const reply = await run(script)
    expect(reply).toContain('people 3 average 20.0'); expect(reply).toContain('which read private data'); expect(asked).toBe(0)
    expect(await run('```python\nraise SystemExit("no such column")\n```')).toContain('The script failed (exit code 1).\nno such column')
    expect(await run(`${script}\nSay who is paid least.`)).toContain('from the model'); expect(asked).toBe(1)
  } finally { await kit.manager.shutdown() }
})
