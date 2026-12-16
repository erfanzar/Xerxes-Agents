// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

// bun --no-env-file --no-install xerxes/scripts/benchmarkAgentLoop.ts
// Options: --shape-only, --case=<exact case name>, --fixture=<normalized workspace text path>
// Offline: real runner, registry, tools and OpenAI-compatible SSE codec; fake transport only.
// JSONL: deterministic request shape first, then batch medians/IQR in microseconds per turn.
// throughLastRequest includes bootstrap, tool work between rounds and encoding up to the last fetch.
// wirePrep sums only provider preparation up to each fetch; turn also includes final SSE and teardown.
import assert from 'node:assert/strict'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import type { DaemonSession } from '../src/daemon/runtime.js'
import type { CompletionRequest, LlmClient } from '../src/llms/client.js'
import type { ToolCall } from '../src/types/toolCalls.js'

const model = 'gpt-4o'
const cwd = resolve('/benchmark/project')
const search = 'ToolSearchTool', target = 'CSVProcessor'
const answer = 'Found 2 rows including the header; the data row is a,42.'
const prompt = 'Count the rows in sample.csv, including the header, and report the data row.'
const primePrompt = 'Keep the earlier checks in context for a follow-up.'
const primeAnswer = 'Ready for the follow-up.'
const files = { 'sample.csv': 'name,n\na,42\n', 'malformed.csv': 'name,n\n"a,42\n' }
const batchSize = 10, warmupTurns = 20, samples = 9
const digest = (v: string) => new Bun.CryptoHasher('sha256').update(v).digest('hex').slice(0, 16)
const shapeOnly = process.argv.includes('--shape-only')
const option = (name: string) => process.argv.find(arg => arg.startsWith(`--${name}=`))?.slice(name.length + 3)
const json = (value: unknown) => console.log(JSON.stringify(value))
const asRecords = (v: readonly unknown[]) => v as readonly Record<string, unknown>[]

if (import.meta.main) {
  const home = await mkdtemp(join(tmpdir(), 'xerxes-benchmark-'))
  try {
    for (const k of Object.keys(process.env)) if (k !== 'PATH') delete process.env[k]
    Object.assign(process.env, { HOME: home, USERPROFILE: home, XERXES_HOME: home, TZ: 'UTC' })
    // Fail closed on any accidental unmocked HTTP access in dynamic imports or tools.
    globalThis.fetch = Object.assign(async () => { throw Error('Unexpected HTTP in offline benchmark') }, { preconnect() { throw Error('Unexpected preconnect') } })
    await run(home)
  } finally { await rm(home, { recursive: true, force: true }) }
}

async function run(home: string) {
  const { BUILTIN_AGENTS } = await import('../src/agents/definitions.js')
  const { AgentTurnRunner } = await import('../src/daemon/turnRunner.js')
  const { ToolRegistry } = await import('../src/executors/toolRegistry.js')
  const { bootstrap, bootstrapSubagentsForAgent, createSystemBootstrapHost } = await import('../src/runtime/bootstrap.js')
  const { SkillRegistry } = await import('../src/extensions/skills.js')
  const { registerClaudeAgentTools, registerClaudeSkillTool, registerClaudeWorkflowTools, registerCoreTools } = await import('../src/tools/index.js')
  const { registerClaudeNotebookTools } = await import('../src/tools/claudeTools/notebook.js')
  const { registerSkillCatalogTools } = await import('../src/tools/agentMetaTools.js')
  const { registerGoalTools } = await import('../src/runtime/goalTools.js')
  const { estimateContextTokens } = await import('../src/context/windowUsage.js')
  const { OpenAiCompatibleClient } = await import('../src/llms/client.js')
  const repo = resolve(import.meta.dir, '../..')
  const skills = new SkillRegistry()
  await skills.discover(join(repo, 'xerxes/skills'))
  const host = createSystemBootstrapHost()
  const instructions = await Bun.file(join(repo, 'AGENTS.md')).text()
  const fixture = option('fixture')
  const workspace = fixture !== undefined ? await Bun.file(fixture).text() : (await host.projectWorkspace(repo)).replaceAll(repo, cwd)
  assert.ok(workspace.includes('# Project Agent Workspace'), 'Expected nonempty repository context; pass --fixture for a snapshot without .agents')
  const history = Array.from({ length: 192 }, (_, i): DaemonSession['messages'] => [
    { role: 'user', content: `Inspect module ${i}` },
    { role: 'assistant', content: '', tool_calls: [csvCall(`history_${i}`, 'sample.csv')] },
    { role: 'tool', name: target, content: JSON.stringify({ total_rows: 2, sample_data: [['a', '42']] }), tool_call_id: `history_${i}` },
    { role: 'assistant', content: `Module ${i} checked. ` + 'Verified source and tests. '.repeat(24) },
  ]).flat()
  json({ kind: 'fixture', bun: Bun.version, model, skills: skills.names.length, repoFixture: digest(JSON.stringify([instructions, workspace])),
    priorFixture: digest(JSON.stringify(history)), csvFixture: digest(JSON.stringify(files)), warmupTurns, batchSize, samples })
  await Promise.all(Object.entries(files).map(([name, text]) => Bun.write(join(home, name), text)))
  const only = option('case')
  let cases = 0
  for (const deferred of [false, true]) {
    // Match the built-in agent/workflow/skill/goal surface without optional plugins or integrations.
    const registry = new ToolRegistry({ deferredToolLoading: deferred })
    registerClaudeNotebookTools(registry, registerCoreTools(registry, { workspaceRoot: home }))
    registerClaudeSkillTool(registry, skills)
    registerSkillCatalogTools(registry, skills)
    registerGoalTools(registry, { sessionId: () => 'bench', metadata: () => ({}), isHumanTurn: () => true, currentRound: () => 1 })
    registerClaudeAgentTools(registry, { availableAgents: bootstrapSubagentsForAgent(BUILTIN_AGENTS), get manager(): never { throw Error('offline') } })
    registerClaudeWorkflowTools(registry, { skillRegistry: skills, agentDefinitions: [...BUILTIN_AGENTS.values()] })
    for (const project of ['empty', 'repo'] as const) for (const sessionKind of ['short', 'long-cold', 'long-followup'] as const) for (const recovery of [false, true]) {
      if (project === 'empty' && (sessionKind !== 'short' || recovery)) continue // short control for repo context cost
      const label = `${project}/${deferred ? 'deferred' : 'full'}/${sessionKind}/${recovery ? 'recovery' : 'success'}`
      if (only !== undefined && label !== only) continue
      cases++
      const prior = sessionKind === 'short' ? [] : history
      const calls = [searchCall('search_first'), ...(recovery ? [csvCall('csv_bad', 'malformed.csv')] : []), csvCall('csv_ok', 'sample.csv'), searchCall('search_again')]
      const sse = [...calls.map(call => mockSse({ tool_calls: [{ ...call, index: 0, function: { ...call.function, arguments: JSON.stringify(call.function.arguments) } }] }, 'tool_calls')), mockSse({ content: answer }, 'stop')]
      const rounds: object[] = []
      let session = createSession(prior)
      let nextId = 0, shape = true, priming = false, step = 0, fetches = 0, sawSuccess = false
      let prepStart: Stamp, requestStart: Stamp, lastRequest: Stamp, prepCpuUs = 0, prepWallUs = 0
      let captured: CompletionRequest
      const wire = new OpenAiCompatibleClient({ baseUrl: 'https://example.invalid/v1', apiKey: 'offline', providerName: 'openai',
        fetchImplementation: async (_, init) => {
          if (priming) return new Response(mockSse({ content: primeAnswer }, 'stop'), { headers: { 'content-type': 'text/event-stream' } })
          if (!shape) {
            lastRequest = stamp()
            prepCpuUs += lastRequest.cpuUs - prepStart.cpuUs
            prepWallUs += lastRequest.wallUs - prepStart.wallUs
          }
          assert.equal(step, ++fetches, 'unexpected duplicate request')
          const body = init?.body
          assert.equal(typeof body, 'string', 'transport must receive serialized JSON')
          if (shape) {
            const { messages, tools = [] } = captured
            const last = messages.at(-1), scaffold = session.requestScaffold?.toolSchemas ?? []
            assert.deepEqual(scaffold, tools)
            assert.equal(tools.filter(t => t.function.name === target).length, !deferred || step > 1 ? 1 : 0)
            const toolRecords = asRecords(tools)
            rounds.push({ messages: messages.length, tools: tools.length, scaffoldTools: scaffold.length,
              bytes: Buffer.byteLength(String(body)), hash: digest(String(body)),
              estimatedTokens: estimateContextTokens(asRecords(messages), { model, toolSchemas: toolRecords }),
              schemaEstimatedTokens: estimateContextTokens([], { model, toolSchemas: toolRecords }),
              ...(last?.role === 'tool' ? { result: last.name, resultError: String(last.content).startsWith('Tool execution failed:'), resultHash: digest(String(last.content)) } : {}),
            })
          }
          return new Response(sse[step - 1], { headers: { 'content-type': 'text/event-stream' } })
        },
      })
      const llm: LlmClient = { async *stream(request, signal) {
        if (priming) { yield* wire.stream(request, signal); return }
        const previous = calls[step - 1]
        if (previous !== undefined) {
          const last = request.messages.at(-1)
          assert.ok(last?.role === 'tool', `expected a tool result before step ${step + 1}`)
          assert.equal(last.tool_call_id, previous.id)
          assert.equal(last.name, previous.function.name)
          const content = String(last.content)
          assert.equal(content.startsWith('Tool execution failed:'), previous.id === 'csv_bad')
          if (previous.function.name === search) assert.ok(content.includes(target), 'discovery did not find CSVProcessor')
          if (previous.id === 'csv_bad') assert.match(content, /unterminated CSV quote/)
          if (previous.id === 'csv_ok') {
            assert.deepEqual(JSON.parse(content), { empty_cells: 0, headers: ['name', 'n'], sample_data: [['a', '42']], total_columns: 2, total_rows: 2 })
            sawSuccess = true
          }
        }
        if (step === calls.length) assert.ok(sawSuccess, 'the answer requires verified CSV output')
        step++
        if (shape) captured = request
        else prepStart = stamp()
        yield* wire.stream(request, signal)
      } }
      const runner = new AgentTurnRunner({ llm, model, toolRegistry: registry, tools: registry.definitions(), toolExecutor: registry,
        contextLimit: 128000, autoCompactThreshold: () => 0.9, reduceContext: async () => { throw Error('unexpected compaction') },
        permissionMode: 'accept-all', agentDefinitions: BUILTIN_AGENTS,
        bootstrapSystemPrompt: async ({ tools, agentId }) => (await bootstrap({
          cwd, model, includeGitInfo: false, tools: tools ?? [], skills: skills.markdownIndex(), subagents: bootstrapSubagentsForAgent(BUILTIN_AGENTS, agentId),
          host: { ...host, date: () => new Date('2026-01-05T12:00Z'),
            readText: async path => project === 'repo' && path === join(cwd, 'AGENTS.md') ? instructions : undefined,
            projectWorkspace: async () => project === 'repo' ? workspace : '',
          },
        })).systemPrompt,
      })
      async function prepareSession() {
        const fresh = createSession(prior, `bench-${++nextId}`)
        if (sessionKind === 'long-followup') {
          priming = true
          try {
            for await (const event of runner.run(fresh, primePrompt, new AbortController().signal)) checkEvent(event)
            assert.equal(fresh.messages.at(-1)?.content, primeAnswer)
          } finally { priming = false }
        }
        return fresh
      }
      async function turn(fresh: DaemonSession) {
        session = fresh
        step = 0; fetches = 0; sawSuccess = false; prepCpuUs = 0; prepWallUs = 0
        requestStart = stamp(); lastRequest = requestStart
        for await (const event of runner.run(session, prompt, new AbortController().signal)) checkEvent(event)
        const last = session.messages.at(-1)
        assert.ok(last?.role === 'assistant' && last.content === answer, `${label} stopped after ${step} requests: ${JSON.stringify(last)}`)
        assert.equal(step, sse.length)
        assert.equal(fetches, sse.length)
        return {
          throughLastRequest: elapsed(requestStart, lastRequest),
          wirePrep: { cpuUs: prepCpuUs, wallUs: prepWallUs },
        }
      }
      const shapeSession = await prepareSession()
      const priorMessages = shapeSession.messages.length
      await turn(shapeSession)
      runner.dropSession(shapeSession.id)
      json({ kind: 'shape', case: label, prior: priorMessages, registered: registry.definitions().length, rounds })
      if (shapeOnly) continue
      shape = false
      for (let i = 0; i < warmupTurns; i++) {
        const fresh = await prepareSession()
        await turn(fresh)
        runner.dropSession(fresh.id)
      }
      const timings = []
      for (let i = 0; i < samples; i++) {
        // A genuine prior turn populated these sessions; exclude it from the timed follow-up.
        const fresh = []
        for (let j = 0; j < batchSize; j++) fresh.push(await prepareSession())
        const throughLastRequest = { cpuUs: 0, wallUs: 0 }, wirePrep = { cpuUs: 0, wallUs: 0 }
        const start = stamp()
        for (const s of fresh) {
          const t = await turn(s)
          for (const key of ['cpuUs', 'wallUs'] as const) {
            throughLastRequest[key] += t.throughLastRequest[key]
            wirePrep[key] += t.wirePrep[key]
          }
        }
        const turnTime = elapsed(start, stamp())
        for (const s of fresh) runner.dropSession(s.id)
        timings.push({ turn: turnTime, throughLastRequest, wirePrep })
      }
      json({ kind: 'timing', case: label, serializedRequestsPerTurn: sse.length, batchSize,
        turn: summarize(timings.map(t => t.turn)), throughLastRequest: summarize(timings.map(t => t.throughLastRequest)),
        wirePrep: summarize(timings.map(t => t.wirePrep)),
      })
    }
  }
  assert.ok(cases > 0, `unknown --case=${only}`)
}

function createSession(prior: Readonly<DaemonSession['messages']>, id = 'bench'): DaemonSession {
  return { id, sessionKey: id, workspace: cwd, cwd, agentId: 'default', interactionMode: 'code', model, activeTurnId: '',
    extra: {}, metadata: {}, status: 'working', cancelRequested: false, messages: prior.slice(), planMode: false, lastActive: 0,
    thinkingContent: [], toolExecutions: [], totalInputTokens: 0, totalOutputTokens: 0, turnCount: 0,
  }
}

function searchCall(id: string): ToolCall {
  return { id, type: 'function', function: { name: search, arguments: { query: target } } }
}

function csvCall(id: string, filePath: string): ToolCall {
  return { id, type: 'function', function: { name: target, arguments: { operation: 'analyze', file_path: filePath } } }
}

function mockSse(delta: object, reason: string): string {
  return `data: ${JSON.stringify({ choices: [{ index: 0, delta, finish_reason: reason }] })}\n\ndata: [DONE]\n\n`
}

function checkEvent(event: { type: string; payload: Record<string, unknown> }) {
  assert.notEqual(event.type, 'approval_request')
  if (event.type === 'status_update') assert.ok(!['compressing', 'compaction', 'network_retry'].includes(String(event.payload.kind)))
  if (event.type === 'notification') assert.ok(event.payload.retry === undefined, String(event.payload.message))
}

interface Stamp { cpuUs: number; wallUs: number }

function stamp(): Stamp {
  const wallUs = performance.now() * 1000
  const { user, system } = process.cpuUsage()
  return { cpuUs: user + system, wallUs }
}

function elapsed(start: Stamp, end: Stamp): Stamp {
  return { cpuUs: end.cpuUs - start.cpuUs, wallUs: end.wallUs - start.wallUs }
}

function summarize(values: readonly Stamp[]) {
  const stats = (key: keyof Stamp) => {
    const batchUsPerTurn = values.map(v => +((v[key] / batchSize).toFixed(1)))
    const sorted = batchUsPerTurn.slice().sort((a, b) => a - b)
    return { median: sorted[4], q1: sorted[2], q3: sorted[6], batchUsPerTurn }
  }
  return { cpuUs: stats('cpuUs'), wallUs: stats('wallUs') }
}
