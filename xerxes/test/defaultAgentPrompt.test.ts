// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

import { buildBootstrapSystemPrompt } from '../src/runtime/bootstrap.js'
import { VERIFICATION_MANDATE_RULES } from '../src/runtime/verificationMandate.js'

const promptPath = join(import.meta.dir, '..', 'src', 'agents', 'default', 'system.md')

test('default agent prompt uses only current conditional tool names and stays bounded', async () => {
  const prompt = await readFile(promptPath, 'utf8')

  // The ceiling exists because this text is re-sent on every turn; raise it only for a rule
  // the tool surface actually depends on, never for restating something already stated.
  // Raised for the result-durability rule: the runtime prunes, off-loads and summarizes tool
  // results, and nothing else in the prompt tells the model that, so it plans to scroll back
  // to a value that is no longer there.
  // Raised again for the module-depth and proportional-typing rules: without them agents
  // defaulted to pass-through layers and checker-silencing casts, and the matching skills
  // (codebase-design, python-types) are only one index line each, so they cannot carry it alone.
  // Raised for the user-requested one-path and explicit-configuration rules: agents added a
  // second code path beside the old one and read ad-hoc environment variables instead of inputs.
  // Raised for the user-requested artifact rule: the tool's own guidance alone left agents
  // answering plans and explanations inline instead of writing an artifact first.
  // Raised for the user-requested plan-approval rule: agents ended plans with "reply go"
  // in prose, so the Plan ready card (ExitPlanModeTool) never appeared.
  // Raised for the user-requested research-skill pointer: run-research and parallel-research are
  // one index line each among ~190 skills, and agents never picked them for goals on their own.
  expect(Buffer.byteLength(prompt, 'utf8')).toBeLessThan(7_300)
  expect(prompt).toContain('`run-research`')
  expect(prompt).toContain('`parallel-research`')
  expect(prompt).toContain('write a plan artifact before non-trivial work')
  expect(prompt).toContain('never by asking for "go" in prose')
  expect(prompt).toContain('Prefer deep modules')
  expect(prompt).toContain('One job, one path')
  expect(prompt).toContain('read environment variables only when the user asks')
  expect(prompt).toContain('Type in proportion')
  expect(prompt).toContain('${ROLE_ADDITIONAL}')
  expect(prompt).toContain('provider-supplied tool list')
  expect(prompt).toContain('`exec_command`')
  // No entry point registers write_stdin, so the prompt must not name it.
  expect(prompt).not.toContain('write_stdin')
  expect(prompt).toContain('`pty_close`')
  expect(prompt).toContain('`FileEditTool`')
  expect(prompt).toContain('`TaskListTool`')
  expect(prompt).toContain('`TaskOutputTool`')
  expect(prompt).toContain('`TaskStopTool`')
  expect(prompt).toContain('`SpawnAgents` for batches of at most 32 agents')
  expect(prompt).toContain('Spawn registration is concurrency-limited')
  expect(prompt).toContain('Track every cohort without user reminders')
  expect(prompt).toContain('Do not final-answer while required children are queued or running')
  expect(prompt).toContain('`AwaitAgents` with `wake_on: all`')
  expect(prompt).toContain('`PeekAgent`')
  expect(prompt).toContain('Do not busy-poll individual agents or retry stale targets')
  expect(prompt).toContain('retrieve every required omitted output before the final answer')
  expect(prompt).toContain('`SkillTool` is supplied')

  for (const staleName of ['Shell', 'TaskList', 'TaskOutput', 'TaskStop', 'StrReplaceFile']) {
    expect(prompt).not.toContain('`' + staleName + '`')
  }
})

test('default agent prompt forbids calculator processes and Python package guidance', async () => {
  const prompt = await readFile(promptPath, 'utf8')

  expect(prompt).toContain('simple arithmetic directly without tools')
  expect(prompt).toContain('Never launch Python, Node, Bun')
  expect(prompt).toContain('do not add a Python runtime')
  expect(prompt).not.toMatch(/\b(?:pip|virtualenv|venv)\b/iu)
  expect(prompt).not.toMatch(/Python packages?/iu)
  expect(prompt).not.toMatch(/install third-party (?:tools|packages)/iu)
})

test('default agent prompt states the parallel-call rule; acting-safely rules ride in the bootstrap of agents that can act', async () => {
  const prompt = await readFile(promptPath, 'utf8')

  expect(prompt).toContain('Issue independent tool calls together in one response so they run in parallel')
  expect(prompt).toContain("when one call's input depends on another's result, call them in separate steps")
  // It used to promise an approval prompt that the default accept-all mode never shows.
  expect(prompt).not.toContain('expect an approval prompt')
  const tool = (name: string) => ({ type: 'function' as const, function: { name, description: '', parameters: { type: 'object', properties: {} } } })
  const acting = buildBootstrapSystemPrompt({ cwd: '/workspace' }, '', [tool('exec_command')])
  expect(acting).toContain('# Acting safely')
  expect(acting).toContain('One approval covers one action')
  expect(acting).toContain('Most commands run unprompted')
  // Read-only agents are not told about pushes and deletes.
  expect(buildBootstrapSystemPrompt({ cwd: '/workspace' }, '', [tool('ReadFile')])).not.toContain('# Acting safely')
  // An agent whose only writer is the patch tool still acts, so it gets the rules.
  for (const name of ['ApplyPatchTool', 'pty_write', 'XlsxWriter', 'ScheduleCronTool', 'generate_image', 'find_and_replace', 'ha_call_service', 'mcp__github__create_issue', 'plugin_uploader']) {
    expect(buildBootstrapSystemPrompt({ cwd: '/workspace' }, '', [tool(name)])).toContain('# Acting safely')
  }
  // The secrets rule follows every outbound tool, not only shell and APIClient.
  const secrets = 'Never send secrets, credentials, private code or personal data'
  expect(buildBootstrapSystemPrompt({ cwd: '/workspace' }, '', [tool('ApplyPatchTool')])).not.toContain(secrets)
  for (const name of ['DuckDuckGoSearch', 'WebScraper', 'generate_image', 'AskAdvisor', 'mcp__github__create_issue', 'plugin_uploader']) {
    expect(buildBootstrapSystemPrompt({ cwd: '/workspace' }, '', [tool('ApplyPatchTool'), tool(name)])).toContain(secrets)
  }
})

test('the live bootstrap prompt ships the same verification mandate as the runtime prefix', () => {
  // The mandate previously existed only in PromptContextBuilder, which no shipping path calls;
  // asserting against the prompt the daemon actually sends is what keeps the two halves joined.
  const prompt = buildBootstrapSystemPrompt({
    cwd: '/workspace',
    date: '2026-07-27 Monday',
    model: 'test-model',
    platform: 'darwin',
  })

  expect(prompt).toContain('# Verification')
  for (const rule of VERIFICATION_MANDATE_RULES) {
    expect(prompt).toContain(rule)
  }
})
