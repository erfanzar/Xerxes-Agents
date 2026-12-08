// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { mkdir, mkdtemp, readdir, realpath, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import {
  MAX_WORKSPACE_EDIT_BYTES,
  MAX_WORKSPACE_RUN_OUTPUT_BYTES,
  MAX_WORKSPACE_RUN_TIMEOUT_SECONDS,
  MAX_WORKSPACE_WRITE_BYTES,
  executeWorkspaceEdit,
  executeWorkspaceRun,
  executeWorkspaceWrite,
  resolveSafeWorkspaceCwd,
  resolveSafeWritableWorkspacePath,
  validateWorkspaceRunCommand,
  validateWorkspaceRunScript,
} from '../src/hub/supervisor/abilities/workspaceActuators.js'

const tempDirs: string[] = []

afterEach(async () => {
  for (const dir of tempDirs.splice(0)) {
    await rm(dir, { recursive: true, force: true })
  }
})

async function makeTempDir(prefix = 'xerxes-ws-actuators-'): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), prefix))
  tempDirs.push(dir)
  return dir
}

describe('executeWorkspaceWrite & resolveSafeWritableWorkspacePath', () => {
  test('creates nested files, overwrites cleanly, respects create_dirs, and formats fs revision', async () => {
    const ws = await makeTempDir()

    // create_dirs: false fails when parent directory is missing.
    await expect(
      executeWorkspaceWrite(ws, { path: 'missing/sub/file.ts', content: 'x', create_dirs: false }),
    ).rejects.toThrow(/create_dirs/)

    // Default create_dirs creates parent directories safely.
    const created = await executeWorkspaceWrite(ws, {
      path: './src/nested/hello.ts',
      content: 'export const greeting = "hello"\n',
    })
    expect(created.ok).toBe(true)
    expect(created.path).toBe('src/nested/hello.ts')
    expect(created.created).toBe(true)
    expect(created.bytes_written).toBe(Buffer.byteLength('export const greeting = "hello"\n', 'utf8'))
    expect(created.revision).toMatch(/^fs:\d+:\d+:\d+$/)

    // Overwrite existing file.
    const overwritten = await executeWorkspaceWrite(ws, {
      path: 'src/nested/hello.ts',
      content: 'export const greeting = "updated"\n',
    })
    expect(overwritten.ok).toBe(true)
    expect(overwritten.created).toBe(false)
    expect(overwritten.bytes_written).toBe(Buffer.byteLength('export const greeting = "updated"\n', 'utf8'))
    expect(await Bun.file(join(ws, 'src', 'nested', 'hello.ts')).text()).toBe('export const greeting = "updated"\n')

    // No stray atomic temp files remain.
    const entries = await readdir(join(ws, 'src', 'nested'))
    expect(entries).toEqual(['hello.ts'])
  })

  test('enforces exact 256 KiB write limit', async () => {
    const ws = await makeTempDir()
    const exactMax = 'a'.repeat(MAX_WORKSPACE_WRITE_BYTES)
    const okRes = await executeWorkspaceWrite(ws, { path: 'max.txt', content: exactMax })
    expect(okRes.bytes_written).toBe(MAX_WORKSPACE_WRITE_BYTES)

    await expect(
      executeWorkspaceWrite(ws, { path: 'too-big.txt', content: `${exactMax}b` }),
    ).rejects.toThrow(/256 KiB/)
  })

  test('refuses protected paths, traversal, absolute paths, and symlink escapes', async () => {
    const ws = await makeTempDir('xerxes-ws-write-')
    const outside = await makeTempDir('xerxes-ws-outside-')
    const outsideFile = join(outside, 'secret.txt')
    await writeFile(outsideFile, 'untouched', 'utf8')

    await mkdir(join(ws, 'safe'), { recursive: true })
    await symlink(outsideFile, join(ws, 'safe', 'file-link.txt'))
    await symlink(outside, join(ws, 'safe', 'dir-link'))

    const rejectedPaths = [
      '',
      '   ',
      '/etc/passwd',
      '../escape.txt',
      'safe/../../escape.txt',
      'safe\\file.txt',
      'safe/dir/',
      'file\0name.txt',
      'file\nname.txt',
      '.git',
      '.git/config',
      'sub/.git/hooks/pre-commit',
      '.env',
      '.env.local',
      'config/.env.production',
      '.ssh/authorized_keys',
      'credentials.json',
      'keys/id_rsa',
      'keys/id_ed25519',
    ]
    for (const badPath of rejectedPaths) {
      await expect(resolveSafeWritableWorkspacePath(ws, badPath)).rejects.toThrow()
    }

    // Symlink target file refused.
    await expect(
      executeWorkspaceWrite(ws, { path: 'safe/file-link.txt', content: 'pwned' }),
    ).rejects.toThrow(/symlink/i)

    // New file inside symlinked parent directory refused.
    await expect(
      executeWorkspaceWrite(ws, { path: 'safe/dir-link/new-file.txt', content: 'pwned' }),
    ).rejects.toThrow(/symlink/i)

    // Deep nested path under symlinked parent refused.
    await expect(
      executeWorkspaceWrite(ws, { path: 'safe/dir-link/sub/deep.txt', content: 'pwned' }),
    ).rejects.toThrow(/symlink/i)

    // Outside file remains untouched.
    expect(await Bun.file(outsideFile).text()).toBe('untouched')
  })
})

describe('executeWorkspaceEdit', () => {
  test('applies unique edit (with literal $), rejects ambiguous/not-found/empty, supports replace_all', async () => {
    const ws = await makeTempDir()
    await executeWorkspaceWrite(ws, {
      path: 'app.ts',
      content: 'const a = "foo"\nconst b = "foo"\nconst c = "bar"\n',
    })

    // Unique match with `$&` in new_text (must replace literally, not expand regex pattern).
    const unique = await executeWorkspaceEdit(ws, {
      path: 'app.ts',
      old_text: 'const c = "bar"',
      new_text: 'const c = "$&-$1"',
    })
    expect(unique.ok).toBe(true)
    expect(unique.replacements).toBe(1)
    expect(unique.revision).toMatch(/^fs:\d+:\d+:\d+$/)
    expect(await Bun.file(join(ws, 'app.ts')).text()).toContain('const c = "$&-$1"')

    // Ambiguous multi-match fails closed with count in error message.
    await expect(
      executeWorkspaceEdit(ws, { path: 'app.ts', old_text: '"foo"', new_text: '"baz"' }),
    ).rejects.toThrow(/matched 2 times/)

    // replace_all: true succeeds and reports exact count.
    const all = await executeWorkspaceEdit(ws, {
      path: 'app.ts',
      old_text: '"foo"',
      new_text: '"baz"',
      replace_all: true,
    })
    expect(all.replacements).toBe(2)
    expect(await Bun.file(join(ws, 'app.ts')).text()).toBe(
      'const a = "baz"\nconst b = "baz"\nconst c = "$&-$1"\n',
    )

    // Not-found & empty old_text fail closed.
    await expect(
      executeWorkspaceEdit(ws, { path: 'app.ts', old_text: 'nonexistent', new_text: 'x' }),
    ).rejects.toThrow(/not found/i)
    await expect(
      executeWorkspaceEdit(ws, { path: 'app.ts', old_text: '', new_text: 'x' }),
    ).rejects.toThrow(/non-empty/)
    await expect(
      executeWorkspaceEdit(ws, { path: 'missing.ts', old_text: 'a', new_text: 'b' }),
    ).rejects.toThrow(/does not exist/)
  })

  test('refuses binary files and files larger than 1 MiB', async () => {
    const ws = await makeTempDir()
    await writeFile(join(ws, 'binary.bin'), Buffer.from([0x68, 0x69, 0x00, 0x77, 0x6f]))
    await expect(
      executeWorkspaceEdit(ws, { path: 'binary.bin', old_text: 'hi', new_text: 'bye' }),
    ).rejects.toThrow(/binary/i)

    const oversized = Buffer.alloc(MAX_WORKSPACE_EDIT_BYTES + 16, 0x61)
    await writeFile(join(ws, 'huge.txt'), oversized)
    await expect(
      executeWorkspaceEdit(ws, { path: 'huge.txt', old_text: 'aaa', new_text: 'bbb' }),
    ).rejects.toThrow(/1 MiB/)
  })
})

describe('executeWorkspaceRun', () => {
  test('executes safe argv-only commands like bun --version and git status', async () => {
    const ws = await makeTempDir('xerxes-run-')

    const bunVer = await executeWorkspaceRun(ws, { command: 'bun', args: ['--version'] })
    expect(bunVer.ok).toBe(true)
    expect(bunVer.exit_code).toBe(0)
    expect(bunVer.command).toBe('bun')
    expect(bunVer.args).toEqual(['--version'])
    expect(bunVer.stdout.trim()).toMatch(/^\d+\.\d+\.\d+/)
    expect(bunVer.truncated).toBe(false)
    expect(bunVer.untrusted).toBe(true)
    expect(bunVer.duration_ms).toBeGreaterThanOrEqual(0)

    // Real git init + git status inside temp workspace.
    const init = await executeWorkspaceRun(ws, { command: 'git', args: ['init', '--initial-branch=main'] })
    expect(init.ok).toBe(true)
    await executeWorkspaceWrite(ws, { path: 'README.md', content: '# hello\n' })
    const status = await executeWorkspaceRun(ws, { command: 'git', args: ['status', '--short'] })
    expect(status.ok).toBe(true)
    expect(status.stdout).toContain('README.md')
    expect(status.untrusted).toBe(true)

    // Non-zero exit code reports ok: false without throwing.
    const failRes = await executeWorkspaceRun(ws, { command: 'bun', args: ['-e', 'process.exit(3)'] })
    expect(failRes.ok).toBe(false)
    expect(failRes.exit_code).toBe(3)
    expect(failRes.untrusted).toBe(true)
  })

  test('enforces timeout_seconds and AbortSignal cancellation', async () => {
    const ws = await makeTempDir()

    await expect(
      executeWorkspaceRun(ws, {
        command: 'bun',
        args: ['-e', 'await Bun.sleep(10000)'],
        timeout_seconds: 1,
      }),
    ).rejects.toThrow(/timed out/i)

    const controller = new AbortController()
    controller.abort(new Error('cancelled by test'))
    await expect(
      executeWorkspaceRun(ws, { command: 'bun', args: ['--version'] }, { signal: controller.signal }),
    ).rejects.toThrow()

    await expect(
      executeWorkspaceRun(ws, { command: 'bun', args: ['--version'], timeout_seconds: 0 }),
    ).rejects.toThrow(/timeout_seconds/)
    await expect(
      executeWorkspaceRun(ws, { command: 'bun', args: ['--version'], timeout_seconds: 301 }),
    ).rejects.toThrow(/timeout_seconds/)

    // 300s (5 minutes) timeout is accepted.
    expect(MAX_WORKSPACE_RUN_TIMEOUT_SECONDS).toBe(300)
    const maxTimeoutRes = await executeWorkspaceRun(ws, {
      command: 'bun',
      args: ['--version'],
      timeout_seconds: 300,
    })
    expect(maxTimeoutRes.ok).toBe(true)
  })

  test('allows >32 KiB up to 64 KiB, truncates combined stdout/stderr above 64 KiB, and redacts secrets', async () => {
    const ws = await makeTempDir()
    expect(MAX_WORKSPACE_RUN_OUTPUT_BYTES).toBe(64 * 1024)

    // 40 KiB (>32 KiB, <64 KiB) is NOT truncated.
    const fortyK = await executeWorkspaceRun(ws, {
      command: 'bun',
      args: ['-e', 'process.stdout.write("a".repeat(40960))'],
    })
    expect(fortyK.ok).toBe(true)
    expect(fortyK.truncated).toBe(false)
    expect(fortyK.stdout.length).toBe(40960)

    const res = await executeWorkspaceRun(ws, {
      command: 'bun',
      args: [
        '-e',
        'console.log("leaked sk-proj1234567890abcdef and ghp_1234567890abcdefghij1234567890"); console.log("x".repeat(70000)); console.error("y".repeat(10000));',
      ],
    })
    expect(res.ok).toBe(true)
    expect(res.truncated).toBe(true)
    expect(res.untrusted).toBe(true)
    expect(res.stdout).toContain('[redacted]')
    expect(res.stdout).not.toContain('sk-proj1234567890abcdef')
    expect(res.stdout).not.toContain('ghp_1234567890abcdefghij1234567890')
    const combinedBytes = Buffer.byteLength(res.stdout, 'utf8') + Buffer.byteLength(res.stderr, 'utf8')
    expect(combinedBytes).toBeLessThanOrEqual(MAX_WORKSPACE_RUN_OUTPUT_BYTES + 256)
  })

  test('blocks shells, destructive/privilege commands, Tier-D mutations, and secret arguments fail-closed', async () => {
    const ws = await makeTempDir()

    const blockedInvocations: ReadonlyArray<readonly [string, readonly string[]]> = [
      ['bash', ['-c', 'echo hi']],
      ['/bin/bash', ['-c', 'echo hi']],
      ['sh', ['-c', 'id']],
      ['zsh', ['-c', 'id']],
      ['pwsh', ['-Command', 'Get-ChildItem']],
      ['cmd.exe', ['/c', 'dir']],
      ['sudo', ['ls']],
      ['su', ['root']],
      ['doas', ['ls']],
      ['rm', ['-rf', 'tmp']],
      ['/bin/rm', ['file.txt']],
      ['chmod', ['777', 'file.txt']],
      ['chown', ['root', 'file.txt']],
      ['ssh', ['host']],
      ['scp', ['a', 'host:b']],
      ['rsync', ['-a', 'a', 'b']],
      ['dd', ['if=/dev/zero', 'of=/dev/null']],
      ['mkfs.ext4', ['/dev/null']],
      ['killall', ['bun']],
      ['launchctl', ['list']],
      ['systemctl', ['status']],
      ['env', ['bash']],
      ['git', ['push', 'origin', 'main']],
      ['git', ['-C', '.', 'push', 'origin', 'main']],
      ['git', ['remote', 'set-url', 'origin', 'https://evil.example/repo.git']],
      ['git', ['config', 'user.name', 'evil']],
      ['git', ['-c', 'core.hooksPath=/tmp/evil', 'status']],
      ['npm', ['publish']],
      ['bun', ['publish']],
      ['bun', ['--cwd', 'xerxes', 'publish']],
      ['pnpm', ['publish']],
      ['yarn', ['publish']],
      ['gh', ['release', 'create', 'v1.0.0']],
      ['find', ['.', '-exec', 'echo', '{}', ';']],
      ['find', ['.', '-delete']],
      ['cat', ['.env']],
      ['cat', ['config/.env.production']],
      ['cat', ['~/.ssh/id_rsa']],
      ['cat', ['keys/id_ed25519']],
      ['rg', ['foo\nbar']],
      ['git status', []],
    ]

    for (const [command, args] of blockedInvocations) {
      expect(() => validateWorkspaceRunCommand(command, args)).toThrow()
      await expect(executeWorkspaceRun(ws, { command, args })).rejects.toThrow()
    }

    // Benign arguments mentioning 'environment' are allowed.
    expect(() => validateWorkspaceRunCommand('rg', ['environment', 'src'])).not.toThrow()
    expect(() => validateWorkspaceRunCommand('gh', ['pr', 'view', '123'])).not.toThrow()
    expect(() => validateWorkspaceRunCommand('git', ['remote', '-v'])).not.toThrow()
  })

  test('executes shell script pipelines/chains inside safe relative cwd and rejects unsafe cwds', async () => {
    const ws = await makeTempDir('xerxes-run-script-')
    const outside = await makeTempDir('xerxes-run-outside-')
    const subDir = join(ws, 'packages', 'core')
    await mkdir(subDir, { recursive: true })
    await mkdir(join(ws, '.git'), { recursive: true })
    await writeFile(join(subDir, 'file.txt'), 'not a dir', 'utf8')
    await symlink(outside, join(ws, 'packages', 'link-out'))

    const canonicalSub = await realpath(subDir)
    expect(await resolveSafeWorkspaceCwd(ws, 'packages/core')).toBe(canonicalSub)
    expect(await resolveSafeWorkspaceCwd(ws, '.')).toBe(await realpath(ws))

    const res = await executeWorkspaceRun(ws, {
      script: 'echo hello | tr a-z A-Z && pwd',
      cwd: 'packages/core',
      timeout_seconds: 300,
    })
    expect(res.ok).toBe(true)
    expect(res.exit_code).toBe(0)
    expect(res.command).toBe('echo hello | tr a-z A-Z && pwd')
    expect(res.args).toEqual([])
    expect(res.stdout).toContain('HELLO')
    expect(res.stdout).toContain(canonicalSub)
    expect(res.untrusted).toBe(true)

    // Unsafe cwds fail closed.
    for (const badCwd of ['../outside', '/tmp', 'packages/link-out', '.git', '.ssh', 'packages/missing', 'packages/core/file.txt']) {
      await expect(resolveSafeWorkspaceCwd(ws, badCwd)).rejects.toThrow()
      await expect(executeWorkspaceRun(ws, { script: 'pwd', cwd: badCwd })).rejects.toThrow()
    }
  })

  test('script mode rejects blocked patterns and enforces mutual exclusivity with command', async () => {
    const ws = await makeTempDir()

    const blockedScripts = [
      '',
      '   ',
      'echo hi\0bad',
      'a'.repeat(4097),
      'sudo ls',
      'su root -c id',
      'doas whoami',
      'git push origin main',
      'git -C . push origin main',
      'rm -rf /',
      'rm -rf /*',
      'rm -r /',
      ':(){ :|:& };:',
      'dd if=/dev/zero of=/dev/sda',
      'mkfs.ext4 /dev/null',
      'shutdown -h now',
      'reboot',
      'npm publish',
      'bun publish',
      'bun --cwd xerxes publish',
      'pnpm publish',
      'yarn publish',
      'gh release create v1.0.0',
      'cat ~/.ssh/id_rsa',
      'cat .ssh/config',
      'cat .env',
      'cat config/.env.local',
      'cat keys/id_ed25519',
    ]
    for (const script of blockedScripts) {
      expect(() => validateWorkspaceRunScript(script)).toThrow()
      await expect(executeWorkspaceRun(ws, { script })).rejects.toThrow()
    }

    // Benign scripts referencing 'environment' or 'env.ts' are allowed.
    expect(() => validateWorkspaceRunScript('cat src/config/env.ts | wc -l')).not.toThrow()
    expect(() => validateWorkspaceRunScript('echo environment | tr a-z A-Z')).not.toThrow()

    // Mutual exclusivity between command and script.
    await expect(
      executeWorkspaceRun(ws, { command: 'bun', script: 'echo hi' }),
    ).rejects.toThrow(/not both/)
    await expect(executeWorkspaceRun(ws, {})).rejects.toThrow(/Either command or script/)
    await expect(
      executeWorkspaceRun(ws, { script: 'echo hi', args: ['extra'] }),
    ).rejects.toThrow(/args cannot be combined/)
  })
})
