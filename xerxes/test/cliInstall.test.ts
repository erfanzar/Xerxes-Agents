// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { CLAUDE_CODE_PACKAGE, InstallCommandError, parseInstallCommandOptions, runInstallCommand } from '../src/runtime/companionInstall.js'

async function runCli(...args: string[]) {
  const child = Bun.spawn([process.execPath, join(import.meta.dir, '../src/cli.ts'), ...args], { stderr: 'pipe', stdout: 'pipe' })
  const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
  return { stdout, stderr, exitCode }
}

test('Bun install command parses Claude Code aliases and retires the managed Node installer', () => {
  expect(parseInstallCommandOptions(['--cloud-code', '--force', '--dry-run'])).toEqual({ dryRun: true, force: true })
  expect(() => parseInstallCommandOptions(['--node'])).toThrow(InstallCommandError)
  expect(() => parseInstallCommandOptions([])).toThrow('Choose an install target')
})

test('Bun install command uses a native global install, with safe dry-run and installed checks', async () => {
  const installedOutput: string[] = []
  expect(await runInstallCommand(['--claude-code'], {
    findExecutable: n => n === 'claude' ? '/opt/bin/claude' : null,
    run: async () => { throw new Error('already-installed commands must not spawn') },
    write: l => installedOutput.push(l),
  })).toEqual({ command: [], status: 'already-installed' })
  expect(installedOutput.join('\n')).toContain('/opt/bin/claude')

  const dryRunOutput: string[] = []
  expect(await runInstallCommand(['--cloud-code', '--force', '--dry-run'], {
    bunExecutable: 'bun', findExecutable: () => '/opt/bin/claude',
    run: async () => { throw new Error('dry-run commands must not spawn') },
    write: l => dryRunOutput.push(l),
  })).toEqual({ command: ['bun', 'add', '--global', '--force', CLAUDE_CODE_PACKAGE], status: 'dry-run' })
  expect(dryRunOutput).toEqual(['Would run: bun add --global --force ' + CLAUDE_CODE_PACKAGE])

  const commands: string[][] = [], installOutput: string[] = []
  expect((await runInstallCommand(['--claude-code', '--force'], {
    bunExecutable: '/opt/bun', findExecutable: () => null,
    run: async cmd => { commands.push([...cmd]); return 0 },
    write: l => installOutput.push(l),
  })).status).toBe('installed')
  expect(commands).toEqual([['/opt/bun', 'add', '--global', '--force', CLAUDE_CODE_PACKAGE]])
  expect(installOutput).toEqual(['Claude Code installed.', 'Login with: claude auth login'])
})

test('Bun CLI exposes the companion installer without starting Python', async () => {
  const { stdout, stderr, exitCode } = await runCli('install', '--cloud-code', '--force', '--dry-run')
  expect(exitCode).toBe(0); expect(stderr).toBe('')
  expect(stdout).toBe('Would run: ' + process.execPath + ' add --global --force ' + CLAUDE_CODE_PACKAGE + '\n')
})

test('Bun CLI renders install option errors as one clean line without a stack dump', async () => {
  const { stdout, stderr, exitCode } = await runCli('install', '--node')
  expect(exitCode).toBe(1); expect(stdout).toBe('')
  const lines = stderr.trim().split('\n')
  expect(lines).toHaveLength(2); expect(lines[0]).toContain('error: '); expect(lines[1]).toBe("run 'xerxes install --help' for usage.")
  expect(stderr).not.toContain('at '); expect(stderr).not.toContain('cli.js')
})
