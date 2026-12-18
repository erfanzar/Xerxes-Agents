// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { buildBootstrapSystemPrompt } from '../src/runtime/bootstrap.js'
import { VERIFICATION_MANDATE_RULES } from '../src/runtime/verificationMandate.js'

const promptPath = join(import.meta.dir, '..', 'src', 'agents', 'default', 'system.md')
const fnTool = (name: string) => ({ type: 'function' as const, function: { name, description: '', parameters: { type: 'object', properties: {} } } })

test('default agent prompt uses only current conditional tool names and stays bounded', async () => {
  const prompt = await readFile(promptPath, 'utf8')
  expect(Buffer.byteLength(prompt, 'utf8')).toBeLessThan(3_500)
  for (const s of [
    'Avoid speculative abstractions', 'remove superseded paths', 'read environment variables only when the user asks', 'Never silence',
    '${ROLE_ADDITIONAL}', '`pty_close`', '`FileEditTool`',
  ]) expect(prompt).toContain(s)
  expect(prompt).not.toContain('write_stdin')
  expect(prompt).toContain('requested output format takes precedence over default style and updates')
  expect(prompt).not.toContain('LSPTool')
  for (const stale of ['Shell', 'TaskList', 'TaskOutput', 'TaskStop', 'StrReplaceFile']) expect(prompt).not.toContain('`' + stale + '`')
  // Tool-gated rules moved to the bootstrap, which renders them only when the tool is supplied.
  const gated = ['SkillTool', 'ArtifactTool', 'ExitPlanModeTool', 'SpawnAgents', 'Workflow', 'AwaitAgents', 'SendMessageTool', 'TaskListTool', 'PeekAgent', 'TaskOutputTool', 'TaskStopTool', 'exec_command']
  const boot = buildBootstrapSystemPrompt({ cwd: '/workspace', skills: '- run-research: plan\n- parallel-research: fan out' }, '', gated.map(fnTool))
  for (const s of [
    'run-research', 'parallel-research', 'Answer ordinary questions inline', 'In plan mode', 'never by asking for "go" in prose',
    'provider-supplied tool list', 'TaskListTool', 'TaskOutputTool', 'TaskStopTool', 'Spawn at most 32 agents per batch',
    'Registration is concurrency-limited', 'Track spawned work without waiting for a user reminder',
    'Do not final-answer while required agents are queued or running', 'AwaitAgents with wake_on: all', 'PeekAgent',
    'Do not busy-poll individual agents or retry stale targets', 'retrieve every required omitted output before the final answer',
  ]) expect(boot).toContain(s)
  const bare = buildBootstrapSystemPrompt({ cwd: '/workspace' }, '', [fnTool('ReadFile')])
  for (const s of ['ArtifactTool', 'ExitPlanModeTool', 'run-research', 'TaskListTool']) expect(bare).not.toContain(s)
})

test('default agent prompt forbids calculator processes and Python package guidance', async () => {
  const prompt = await readFile(promptPath, 'utf8')
  expect(prompt).toContain('do not add a Python runtime')
  const boot = buildBootstrapSystemPrompt({ cwd: '/workspace' })
  for (const s of ['Do not use tools for greetings, simple arithmetic', 'Never launch Python, Node, Bun']) expect(boot).toContain(s)
  for (const re of [/\b(?:pip|virtualenv|venv)\b/iu, /Python packages?/iu, /install third-party (?:tools|packages)/iu]) expect(prompt).not.toMatch(re)
})

test('default agent prompt states the parallel-call rule; acting-safely rules ride in the bootstrap of agents that can act', async () => {
  const prompt = await readFile(promptPath, 'utf8')
  expect(prompt).toContain('Issue independent tool calls together in one response so they run in parallel')
  expect(prompt).toContain("when one call's input depends on another's result, call them in separate steps")
  expect(prompt).not.toContain('expect an approval prompt')
  const tool = (name: string) => ({ type: 'function' as const, function: { name, description: '', parameters: { type: 'object', properties: {} } } })
  const acting = buildBootstrapSystemPrompt({ cwd: '/workspace' }, '', [tool('exec_command')])
  for (const s of ['# Acting safely', 'One approval covers one action', 'Most commands run unprompted']) expect(acting).toContain(s)
  expect(buildBootstrapSystemPrompt({ cwd: '/workspace' }, '', [tool('ReadFile')])).not.toContain('# Acting safely')
  for (const name of ['ApplyPatchTool', 'pty_write', 'XlsxWriter', 'ScheduleCronTool', 'generate_image', 'find_and_replace', 'ha_call_service', 'mcp__github__create_issue', 'plugin_uploader']) {
    expect(buildBootstrapSystemPrompt({ cwd: '/workspace' }, '', [tool(name)])).toContain('# Acting safely')
  }
  const secrets = 'Never send secrets, credentials, private code or personal data'
  const search = buildBootstrapSystemPrompt({ cwd: '/workspace' }, '', [tool('ReadFile'), tool('ToolSearchTool')])
  for (const rule of ['# Acting safely', secrets, 'Never repeat a failed call unchanged', '2–3 distinct attempts']) expect(search).toContain(rule)
  expect(buildBootstrapSystemPrompt({ cwd: '/workspace' }, '', [tool('ApplyPatchTool')])).not.toContain(secrets)
  for (const name of ['DuckDuckGoSearch', 'WebScraper', 'generate_image', 'AskAdvisor', 'mcp__github__create_issue', 'plugin_uploader']) {
    expect(buildBootstrapSystemPrompt({ cwd: '/workspace' }, '', [tool('ApplyPatchTool'), tool(name)])).toContain(secrets)
  }
})

test('the live bootstrap prompt ships the same verification mandate as the runtime prefix', () => {
  const prompt = buildBootstrapSystemPrompt({ cwd: '/workspace', date: '2026-07-27 Monday', model: 'test-model', platform: 'darwin' })
  expect(prompt).toContain('# Verification')
  for (const rule of VERIFICATION_MANDATE_RULES) expect(prompt).toContain(rule)
})
