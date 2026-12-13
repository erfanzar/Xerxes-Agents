// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { AuthCommandError, runAuthCommand } from '../src/auth/command.js'
import type { CopilotCredential, CopilotSession } from '../src/auth/copilotAuth.js'
import { CliWriter } from '../src/runtime/cliStyle.js'
import { withEnv } from './support/tempWorkspace.js'

const capture = () => { const lines: string[] = []; return { lines, writer: new CliWriter({ write: l => lines.push(l) }) } }
const copilotSession = (opts: { credential?: CopilotCredential | undefined; loggedOut?: boolean }) =>
  ({ stored: async () => opts.credential, logout: async () => opts.loggedOut ?? opts.credential !== undefined }) as unknown as CopilotSession
const CRED: CopilotCredential = { access: 'copilot-access', refresh: 'gho_test', expires: Math.floor(Date.now() / 1000) + 3_600 }

test('auth status copilot reports the stored session and its expiry', async () => {
  const { lines, writer } = capture()
  expect(await runAuthCommand(['status', 'copilot'], { copilotSession: copilotSession({ credential: CRED }), writer })).toBe(0)
  expect(lines.join('\n')).toContain('Signed in (github-copilot)')
})

test('auth status copilot without a session fails with the login hint', () => withEnv(
  { COPILOT_GITHUB_TOKEN: undefined, GH_TOKEN: undefined, GITHUB_TOKEN: undefined },
  async () => {
    const { lines, writer } = capture()
    expect(await runAuthCommand(['status', 'copilot'], { copilotSession: copilotSession({}), writer })).toBe(1)
    expect(lines.join('\n')).toContain('xerxes auth login copilot')
  },
))

test('auth logout copilot removes the stored session', async () => {
  const { lines, writer } = capture()
  expect(await runAuthCommand(['logout', 'gh-copilot'], { copilotSession: copilotSession({ credential: CRED }), writer })).toBe(0)
  expect(lines.join('\n')).toContain('Removed the stored github-copilot session')
})

test('auth rejects unknown providers as usage errors', async () => {
  const { writer } = capture()
  await expect(runAuthCommand(['login', 'gemini'], { writer })).rejects.toBeInstanceOf(AuthCommandError)
  await expect(runAuthCommand(['login'], { writer })).rejects.toThrow(/requires a provider/)
})
