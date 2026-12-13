// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { extractAgentOption, extractOutputFormatOption, parseValueOptions } from '../src/runtime/commandOptions.js'
import { withTempDir } from './support/tempWorkspace.js'

const CLI = join(import.meta.dir, '../src/cli.ts')

const runCli = (args: readonly string[]) => withTempDir(async root => {
  const child = Bun.spawn([process.execPath, CLI, ...args], { cwd: root, env: { ...process.env, XERXES_HOME: join(root, 'home') }, stderr: 'pipe', stdout: 'pipe' })
  const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
  return { exitCode, stderr, stdout }
}, 'xerxes-bun-cli-flags-')

test('agent option extracts a name or path and keeps the remaining prompt words', () => {
  expect(extractAgentOption(['--agent', 'researcher', 'summarize', 'this'])).toEqual({ agent: 'researcher', rest: ['summarize', 'this'] })
  expect(extractAgentOption(['summarize', '--agent', './agents/qa.yaml'])).toEqual({ agent: './agents/qa.yaml', rest: ['summarize'] })
  expect(extractAgentOption(['--agent=./agents/qa.yaml', 'run'])).toEqual({ agent: './agents/qa.yaml', rest: ['run'] })
  expect(extractAgentOption(['plain', 'prompt'])).toEqual({ agent: undefined, rest: ['plain', 'prompt'] })
})

test('agent option rejects a missing or flag-like value', () => {
  for (const args of [['--agent'], ['--agent', '--resume'], ['--agent=']]) {
    expect(() => extractAgentOption(args)).toThrow('The --agent option requires an agent name or file path')
  }
})

test('the CLI rejects --agent on commands that own their runtime', async () => {
  for (const args of [['daemon', '--agent', 'researcher'], ['--agent', 'researcher', '--resume', 'session-id']]) {
    const res = await runCli(args)
    expect(res.exitCode).not.toBe(0); expect(res.stderr).toContain('The --agent option is only supported for one-shot prompts')
  }
})

test('help documents the --agent option', async () => {
  const res = await runCli(['--help'])
  expect(res.exitCode).toBe(0); expect(res.stdout).toContain('--agent <name|path>')
})

test('value-option parser consumes values and rejects positional tokens', () => {
  expect(parseValueOptions(['--socket', '/tmp/x.sock', '--project-dir', '/workspace'], 'daemon', ['--project-dir', '--socket'])).toEqual(new Map([['--socket', '/tmp/x.sock'], ['--project-dir', '/workspace']]))
  expect(() => parseValueOptions(['--token', 'test-token', 'poll'], 'telegram', ['--token'])).toThrow('Unexpected telegram argument: poll')
})

test('daemon rejects unknown or misspelled flags instead of ignoring them', async () => {
  for (const [args, msg] of [[['daemon', '--socke', '/tmp/x.sock'], 'Unknown daemon option: --socke'], [['daemon', '--port', '8080'], 'Unknown daemon option: --port']] as const) {
    const res = await runCli(args)
    expect(res.exitCode).not.toBe(0); expect(res.stderr).toContain(msg)
  }
})

test('daemon rejects a flag-like value where an option value is required', async () => {
  const res = await runCli(['daemon', '--socket', '--pid-file', '/tmp/x.pid'])
  expect(res.exitCode).not.toBe(0); expect(res.stderr).toContain('daemon option --socket requires a value')
})

test('daemon rejects unsupported positional arguments', async () => {
  const res = await runCli(['daemon', '--socket', '/tmp/x.sock', 'serve'])
  expect(res.exitCode).not.toBe(0); expect(res.stderr).toContain('Unexpected daemon argument: serve')
})

test('telegram rejects unknown or misspelled flags instead of ignoring them', async () => {
  for (const [args, msg] of [[['telegram', '--token', 'test-token', '--prot', '1234'], 'Unknown telegram option: --prot'], [['telegram', '--token'], 'telegram option --token requires a value']] as const) {
    const res = await runCli(args)
    expect(res.exitCode).not.toBe(0); expect(res.stderr).toContain(msg)
  }
})

test('telegram rejects unsupported positional arguments after consuming option values', async () => {
  const res = await runCli(['telegram', '--token', 'test-token', '--host', '127.0.0.1', 'poll'])
  expect(res.exitCode).not.toBe(0); expect(res.stderr).toContain('Unexpected telegram argument: poll')
})

test('extractOutputFormatOption accepts text/json/stream-json and rejects the rest', () => {
  expect(extractOutputFormatOption(['--output-format', 'json', 'hi']).format).toBe('json')
  expect(extractOutputFormatOption(['--output-format=json', 'hi']).format).toBe('json')
  expect(extractOutputFormatOption(['hi', '--output-format', 'stream-json'])).toEqual({ format: 'stream-json', rest: ['hi'] })
  expect(extractOutputFormatOption(['hi']).format).toBe('text')
  expect(() => extractOutputFormatOption(['--output-format', 'xml'])).toThrow(/--output-format/)
  expect(() => extractOutputFormatOption(['--output-format'])).toThrow(/--output-format/)
})

test('one-shot flag parsing keeps --output-format out of the prompt text', () => {
  expect(extractOutputFormatOption(['--output-format', 'json', 'explain', 'this']).rest).toEqual(['explain', 'this'])
})
