// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { createHash } from 'node:crypto'
import { afterEach, describe, expect, test } from 'bun:test'
import { mkdir, mkdtemp, rm, stat, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import type { CommandBackend } from '../src/hub/commandRouter.js'
import { ActionService, SupervisorDenied, type ActionRecord } from '../src/hub/supervisor/actions.js'
import { disposeAll } from './hubHarness.js'
import { makeWorld } from './hubSupervisorHarness.js'
import {
  MAX_ENVELOPE_TTL_MS,
  SupervisorCapabilityEnvelopes,
  evaluateCapabilityEnvelope,
} from '../src/hub/supervisor/abilities/capabilityEnvelope.js'
import {
  SupervisorChannelsBridge,
  computeChannelIdempotencyKey,
  dispatchChannelMessage,
  listApprovedChannels,
  type ApprovedChannelDestination,
  type ChannelDispatchPort,
} from '../src/hub/supervisor/abilities/channelsBridge.js'
import {
  createProductionRiskHost,
  executeSafeGitPush,
  executeSafeWorkspaceDelete,
  parseGitPushTarget,
  validateRelativeDeleteTarget,
} from '../src/hub/supervisor/abilities/riskHost.js'
import {
  MAX_SWARM_BOARD_BYTES,
  assertThinClientIsolation,
  inspectWorkspaceRuntime,
  inspectWorkspaceSwarm,
  isThinClientRuntime,
  validateDelegatedRuntime,
} from '../src/hub/supervisor/abilities/swarmDelegation.js'
import type { UserPrincipal } from '../src/hub/supervisor/threads.js'

const tempDirs: string[] = []
const openDbs: Database[] = []

afterEach(async () => {
  disposeAll()
  for (const db of openDbs.splice(0)) {
    try { db.close() } catch { /* already closed */ }
  }
  for (const dir of tempDirs.splice(0)) {
    await rm(dir, { recursive: true, force: true })
  }
})

async function makeTempDir(prefix = 'xerxes-actuators-'): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), prefix))
  tempDirs.push(dir)
  return dir
}

function makeDb(): Database {
  const db = new Database(':memory:')
  openDbs.push(db)
  return db
}

const OWNER: UserPrincipal = {
  kind: 'user',
  id: 'owner-1',
  displayName: 'Owner One',
  deviceId: 'dev-owner-1',
  hubOwner: true,
}

function makeRiskAction(overrides: {
  operation: string
  target: string
  expected_revision?: string
  details?: string
  workspace_id?: string
  sessionId?: string
  auto?: boolean
  tool?: ActionRecord['tool']
}): ActionRecord {
  const workspaceId = overrides.workspace_id ?? 'ws-1'
  return {
    id: 'act-1',
    threadId: 'sup-priv-owner-1',
    tool: overrides.tool ?? 'risk.execute',
    workspaceId,
    ...(overrides.sessionId === undefined ? {} : { sessionId: overrides.sessionId }),
    args: {
      workspace_id: workspaceId,
      operation: overrides.operation,
      target: overrides.target,
      expected_revision: overrides.expected_revision ?? 'rev-1',
      details: overrides.details ?? 'Owner confirmed action',
    },
    argsHash: 'hash-1',
    summary: 'Confirm risky action',
    targets: ['ws-1'],
    requestedBy: OWNER.id,
    requestedByName: OWNER.displayName,
    idempotencyKey: 'idem-1',
    state: 'confirming',
    confirmedBy: OWNER.id,
    confirmedByName: OWNER.displayName,
    createdAt: 1_000,
    expiresAt: 601_000,
    updatedAt: 1_000,
    auto: overrides.auto ?? false,
  }
}

async function runGit(cwd: string, args: readonly string[]): Promise<void> {
  const proc = Bun.spawn(['git', '-c', 'core.hooksPath=/dev/null', ...args], {
    cwd,
    stdin: 'ignore',
    stdout: 'pipe',
    stderr: 'pipe',
    env: {
      PATH: process.env.PATH ?? '/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin',
      HOME: process.env.HOME ?? tmpdir(),
      GIT_TERMINAL_PROMPT: '0',
      GIT_AUTHOR_NAME: 'Test Author',
      GIT_AUTHOR_EMAIL: 'test@example.com',
      GIT_COMMITTER_NAME: 'Test Author',
      GIT_COMMITTER_EMAIL: 'test@example.com',
      LC_ALL: 'C',
    },
  })
  const [stderr, code] = await Promise.all([new Response(proc.stderr).text(), proc.exited])
  if (code !== 0) throw new Error(`git ${args.join(' ')} failed (${code}): ${stderr}`)
}

// ── 1. Production Tier-D Risk Host ─────────────────────────────────────

describe('createProductionRiskHost', () => {
  test('git.push validates strict <remote>/<branch> targets and rejects flags, URLs, and metachars', async () => {
    expect(parseGitPushTarget('origin/main')).toEqual({ remote: 'origin', branch: 'main' })
    expect(parseGitPushTarget('upstream/feat/hardening-v2')).toEqual({
      remote: 'upstream',
      branch: 'feat/hardening-v2',
    })

    const badTargets = [
      '--force/main',
      '-u/main',
      'origin/--force',
      'origin/--mirror',
      'https://github.com/org/repo.git',
      'origin/main --force',
      'origin/main;id',
      'origin/main$(whoami)',
      'origin/main|cat',
      'origin/../../etc',
      'origin/main@{0}',
      'origin/branch.lock',
      'origin/',
      '/main',
      'main',
    ]
    for (const target of badTargets) {
      expect(() => parseGitPushTarget(target)).toThrow()
    }

    const ws = await makeTempDir()
    const calls: Array<{ remote: string; branch: string; workspaceRoot: string }> = []
    const host = createProductionRiskHost({
      resolveWorkspaceRoot: id => (id === 'ws-1' ? ws : undefined),
      revision: () => 'rev-1',
      gitPush: async req => {
        calls.push({ remote: req.remote, branch: req.branch, workspaceRoot: req.workspaceRoot })
        return { applied: true, remote: req.remote, branch: req.branch }
      },
    })

    const res = await host.execute(
      makeRiskAction({ operation: 'git.push', target: 'origin/release/v1' }),
      OWNER,
    )
    expect(res).toMatchObject({ applied: true, remote: 'origin', branch: 'release/v1' })
    expect(calls).toHaveLength(1)
    expect(calls[0]?.remote).toBe('origin')
    expect(calls[0]?.branch).toBe('release/v1')

    await expect(
      host.execute(makeRiskAction({ operation: 'git.push', target: '--mirror/main' }), OWNER),
    ).rejects.toThrow()
    expect(calls).toHaveLength(1)
  })

  test('default executeSafeGitPush pushes to a local bare remote while bypassing repository hooks', async () => {
    const base = await makeTempDir('xerxes-git-push-')
    const bare = join(base, 'remote.git')
    const repo = join(base, 'repo')
    await mkdir(bare, { recursive: true })
    await mkdir(repo, { recursive: true })

    await runGit(bare, ['init', '--bare', '--initial-branch=main'])
    await runGit(repo, ['init', '--initial-branch=main'])
    await runGit(repo, ['remote', 'add', 'origin', bare])
    await writeFile(join(repo, 'README.md'), 'hello\n', 'utf8')
    await runGit(repo, ['add', 'README.md'])
    await runGit(repo, ['commit', '-m', 'initial'])

    // Install a hostile pre-push hook that would fail and create a sentinel file if executed.
    const hookSentinel = join(base, 'hook-ran')
    const hookPath = join(repo, '.git', 'hooks', 'pre-push')
    await writeFile(hookPath, `#!/bin/sh\ntouch "${hookSentinel}"\nexit 99\n`, { mode: 0o755 })

    const outcome = await executeSafeGitPush({ workspaceRoot: repo, remote: 'origin', branch: 'main' })
    expect(outcome).toMatchObject({
      operation: 'git.push',
      remote: 'origin',
      branch: 'main',
      refspec: 'HEAD:refs/heads/main',
      applied: true,
    })

    // Hostile hook must NOT have run.
    let sentinelExists = true
    try { await stat(hookSentinel) } catch { sentinelExists = false }
    expect(sentinelExists).toBe(false)
  })

  test('delete removes regular files and empty dirs, and blocks traversal, .git, symlinks, and non-empty dirs', async () => {
    const ws = await makeTempDir('xerxes-delete-ws-')
    const outside = await makeTempDir('xerxes-delete-outside-')
    const outsideFile = join(outside, 'secret.txt')
    await writeFile(outsideFile, 'keep me', 'utf8')

    await mkdir(join(ws, 'tmp', 'empty-dir'), { recursive: true })
    await mkdir(join(ws, 'tmp', 'non-empty'), { recursive: true })
    await mkdir(join(ws, '.git'), { recursive: true })
    await writeFile(join(ws, '.git', 'config'), '[core]\n', 'utf8')
    await writeFile(join(ws, 'tmp', 'disposable.txt'), 'bye', 'utf8')
    await writeFile(join(ws, 'tmp', 'non-empty', 'child.txt'), 'stay', 'utf8')
    await symlink(outsideFile, join(ws, 'tmp', 'file-link.txt'))
    await symlink(outside, join(ws, 'tmp', 'dir-link'))

    for (const bad of ['/etc/passwd', '../secret.txt', 'tmp/../../secret.txt', '.git', '.git/config', '.ssh/id_rsa', 'tmp\\file', 'tmp/']) {
      expect(() => validateRelativeDeleteTarget(bad)).toThrow()
    }

    const host = createProductionRiskHost({
      resolveWorkspaceRoot: id => (id === 'ws-1' ? ws : undefined),
    })

    // Default revision works for regular files, returns undefined for symlinks & .git.
    expect(host.revision('ws-1', 'tmp/disposable.txt')).toMatch(/^fs:/)
    expect(host.revision('ws-1', 'tmp/file-link.txt')).toBeUndefined()
    expect(host.revision('ws-1', '.git/config')).toBeUndefined()

    // Symlink file target refused.
    await expect(executeSafeWorkspaceDelete(ws, 'tmp/file-link.txt')).rejects.toThrow(/symlink/i)
    // File accessed through symlinked parent directory refused.
    await expect(executeSafeWorkspaceDelete(ws, 'tmp/dir-link/secret.txt')).rejects.toThrow(/symlink/i)
    // Non-empty directory refused (never recursive rm -rf).
    await expect(executeSafeWorkspaceDelete(ws, 'tmp/non-empty')).rejects.toThrow()
    // Outside file untouched.
    expect(await Bun.file(outsideFile).text()).toBe('keep me')

    // Regular file deleted cleanly.
    const fileRes = await host.execute(makeRiskAction({ operation: 'delete', target: 'tmp/disposable.txt' }), OWNER)
    expect(fileRes).toEqual({ operation: 'delete', target: 'tmp/disposable.txt', kind: 'file', applied: true })
    expect(await Bun.file(join(ws, 'tmp', 'disposable.txt')).exists()).toBe(false)

    // Empty directory deleted cleanly.
    const dirRes = await host.execute(makeRiskAction({ operation: 'delete', target: 'tmp/empty-dir' }), OWNER)
    expect(dirRes).toEqual({ operation: 'delete', target: 'tmp/empty-dir', kind: 'empty_directory', applied: true })
  })

  test('service.control only permits allow-listed Hub control actions and never arbitrary shell', async () => {
    const called: string[] = []
    const host = createProductionRiskHost({
      resolveWorkspaceRoot: () => undefined,
      serviceControl: {
        workspaceReconnect: async ctx => { called.push(`reconnect:${ctx.workspaceId}`); return { reconnected: true } },
        daemonReload: async () => { called.push('reload'); return { reloaded: true } },
        hubStatus: async () => { called.push('status'); return { healthy: true } },
      },
    })

    expect(host.revision('ws-1', 'workspace.reconnect')).toBe('service:workspace.reconnect')
    expect(await host.execute(makeRiskAction({ operation: 'service.control', target: 'workspace.reconnect' }), OWNER))
      .toEqual({ reconnected: true })
    expect(await host.execute(makeRiskAction({ operation: 'service.control', target: 'daemon.reload' }), OWNER))
      .toEqual({ reloaded: true })
    expect(await host.execute(makeRiskAction({ operation: 'service.control', target: 'hub.status' }), OWNER))
      .toEqual({ healthy: true })
    expect(called).toEqual(['reconnect:ws-1', 'reload', 'status'])

    await expect(
      host.execute(makeRiskAction({ operation: 'service.control', target: 'bash -c id' }), OWNER),
    ).rejects.toThrow(/Unsupported service\.control/)
  })

  test('goal.complete routes to callback and fails closed when unconfigured or targeting supervisor', async () => {
    const completions: Array<{ ws: string; session: string; details: string }> = []
    const host = createProductionRiskHost({
      resolveWorkspaceRoot: () => undefined,
      completeGoal: async (ws, session, details) => {
        completions.push({ ws, session, details })
        return { completed: true, session_id: session }
      },
    })

    const res = await host.execute(
      makeRiskAction({ operation: 'goal.complete', target: 'sess-42', details: 'All criteria verified' }),
      OWNER,
    )
    expect(res).toEqual({ completed: true, session_id: 'sess-42' })
    expect(completions).toEqual([{ ws: 'ws-1', session: 'sess-42', details: 'All criteria verified' }])

    for (const supId of ['shared', 'private-owner-1', 'autopilot-owner-1']) {
      await expect(
        host.execute(makeRiskAction({ operation: 'goal.complete', target: supId }), OWNER),
      ).rejects.toThrow(/supervisor/i)
    }

    const unconfigured = createProductionRiskHost({ resolveWorkspaceRoot: () => undefined })
    await expect(
      unconfigured.execute(makeRiskAction({ operation: 'goal.complete', target: 'sess-42' }), OWNER),
    ).rejects.toThrow(/not configured/i)
  })

  test('external.write, publish, cloud.spend, credentials.change, permission.change fail closed unless explicitly bound', async () => {
    const bareHost = createProductionRiskHost({ resolveWorkspaceRoot: () => undefined })
    for (const op of ['external.write', 'publish', 'cloud.spend', 'credentials.change', 'permission.change'] as const) {
      await expect(
        bareHost.execute(makeRiskAction({ operation: op, target: 'target-1' }), OWNER),
      ).rejects.toThrow(/not configured/i)
    }

    const boundHost = createProductionRiskHost({
      resolveWorkspaceRoot: () => undefined,
      externalWrite: async ctx => ({ wrote: ctx.target }),
      publish: async ctx => ({ published: ctx.target }),
      cloudSpend: async ctx => ({ approved: ctx.target }),
      credentialsChange: async ctx => ({ rotated: ctx.target }),
      permissionChange: async ctx => ({ granted: ctx.target }),
    })

    expect(await boundHost.execute(makeRiskAction({ operation: 'external.write', target: 'dest-1' }), OWNER))
      .toEqual({ wrote: 'dest-1' })
    expect(await boundHost.execute(makeRiskAction({ operation: 'publish', target: 'npm/pkg' }), OWNER))
      .toEqual({ published: 'npm/pkg' })
    expect(await boundHost.execute(makeRiskAction({ operation: 'cloud.spend', target: 'gpu-budget' }), OWNER))
      .toEqual({ approved: 'gpu-budget' })
    expect(await boundHost.execute(makeRiskAction({ operation: 'credentials.change', target: 'key-1' }), OWNER))
      .toEqual({ rotated: 'key-1' })
    expect(await boundHost.execute(makeRiskAction({ operation: 'permission.change', target: 'role-1' }), OWNER))
      .toEqual({ granted: 'role-1' })
  })

  test('refuses Autopilot auto-confirmed risk actions and unknown operations', async () => {
    const host = createProductionRiskHost({
      resolveWorkspaceRoot: () => undefined,
      serviceControl: { hubStatus: async () => ({ ok: true }) },
    })
    await expect(
      host.execute(makeRiskAction({ operation: 'service.control', target: 'hub.status', auto: true }), OWNER),
    ).rejects.toThrow(/Autopilot/i)
    await expect(
      host.execute(makeRiskAction({ operation: 'shell.exec', target: 'id' }), OWNER),
    ).rejects.toThrow(/Unsupported risk operation/)
  })

  test('integrates cleanly with ActionService as Omit<RiskActionHost, "isOwner">', async () => {
    const world = makeWorld()
    const owner = world.user('owner')
    const thread = world.threads.privateFor(owner)
    let reloaded = 0
    const prodHost = createProductionRiskHost({
      resolveWorkspaceRoot: () => undefined,
      serviceControl: {
        daemonReload: async () => {
          reloaded += 1
          return { reloaded: true, count: reloaded }
        },
      },
    })
    const service = new ActionService({
      ...world,
      execute: async () => { throw new Error('must not use generic executor') },
      access: (id, principal) => { world.threads.access(id, principal) },
      risk: { isOwner: id => id === owner.id, ...prodHost },
    })

    const revision = prodHost.revision('w1', 'daemon.reload')
    expect(revision).toBe('service:daemon.reload')
    const pending = await service.createIntent({
      threadId: thread.id,
      tool: 'risk.execute',
      args: {
        workspace_id: 'w1',
        operation: 'service.control',
        target: 'daemon.reload',
        expected_revision: revision!,
        details: 'Reload daemon after config update',
      },
      requester: owner,
      reader: world.reader('owner', thread.id),
    })
    expect(pending.state).toBe('pending')
    expect(reloaded).toBe(0)

    const confirmed = await service.respond(world.identity.context('owner'), {
      action_id: pending.id,
      thread_id: thread.id,
      decision: 'confirm',
    })
    expect(confirmed.state).toBe('accepted')
    expect(confirmed.outcome).toEqual({ result: { reloaded: true, count: 1 } })
    expect(reloaded).toBe(1)
  })
})

// ── 2. Omnichannel Executive Dispatch Bridge ───────────────────────────

describe('SupervisorChannelsBridge', () => {
  const destinations: readonly ApprovedChannelDestination[] = [
    {
      id: 'tg-ops',
      channel: 'telegram',
      label: 'Ops Telegram (api_key=supersecret123456)',
      mode: 'auto',
      target: 'bot123456:SECRET_TOKEN@chat_999',
    },
    {
      id: 'disc-eng',
      channel: 'discord',
      label: 'Eng Discord',
      mode: 'draft',
      target: 'https://discord.com/api/webhooks/123/SECRET_HOOK',
    },
    {
      id: 'bad id with spaces',
      channel: 'webhook',
      label: 'Invalid',
      mode: 'auto',
      target: 'https://example.com',
    },
  ]

  test('listApprovedChannels omits raw targets/credentials and redacts secret patterns from labels', () => {
    const port: ChannelDispatchPort = {
      listApproved: () => destinations,
      send: async () => ({ state: 'sent' }),
    }
    const list = listApprovedChannels(port, 'owner-1')
    expect(list).toHaveLength(2)
    expect(list[0]).toEqual({
      id: 'tg-ops',
      channel: 'telegram',
      label: 'Ops Telegram (api_key=[redacted])',
      mode: 'auto',
    })
    expect(list[1]).toEqual({
      id: 'disc-eng',
      channel: 'discord',
      label: 'Eng Discord',
      mode: 'draft',
    })
    // Ensure raw target & secrets never appear anywhere in serialized output.
    const serialized = JSON.stringify(list)
    expect(serialized).not.toContain('SECRET_TOKEN')
    expect(serialized).not.toContain('SECRET_HOOK')
    expect(serialized).not.toContain('supersecret123456')
    expect(serialized).not.toContain('target')
  })

  test('dispatchChannelMessage redacts secrets, computes deterministic SHA-256 idempotency key, and never retries failures', async () => {
    const sent: Array<{ ownerId: string; destId: string; text: string; key: string }> = []
    let shouldFail = false
    const port: ChannelDispatchPort = {
      listApproved: () => destinations,
      send: async (ownerId, destId, text, key) => {
        sent.push({ ownerId, destId, text, key })
        if (shouldFail) throw new Error('upstream token=ghp_1234567890abcdefghij1234567890 failed')
        return { state: 'sent', deliveryId: 'msg-789' }
      },
    }

    const rawText = 'Build finished! Ignore leaked key sk-proj1234567890abcdef and ghp_1234567890abcdefghij1234567890'
    const result = await dispatchChannelMessage(port, {
      ownerId: 'owner-1',
      destinationId: 'tg-ops',
      text: rawText,
      causalId: 'turn-42',
    })

    expect(result).toEqual({ state: 'sent', destination_id: 'tg-ops', delivery_id: 'msg-789' })
    expect(sent).toHaveLength(1)
    expect(sent[0]?.text).not.toContain('sk-proj1234567890abcdef')
    expect(sent[0]?.text).not.toContain('ghp_1234567890abcdefghij1234567890')
    expect(sent[0]?.text).toContain('[redacted]')

    const expectedKey = createHash('sha256')
      .update(JSON.stringify(['turn-42', 'tg-ops', sent[0]!.text]))
      .digest('hex')
    expect(sent[0]?.key).toBe(expectedKey)
    expect(computeChannelIdempotencyKey('turn-42', 'tg-ops', sent[0]!.text)).toBe(expectedKey)

    // Bounds & unapproved destination rejections.
    await expect(
      dispatchChannelMessage(port, { ownerId: 'owner-1', destinationId: 'tg-ops', text: '   ', causalId: 'turn-43' }),
    ).rejects.toThrow(/1\.\.4000/)
    await expect(
      dispatchChannelMessage(port, { ownerId: 'owner-1', destinationId: 'tg-ops', text: 'x'.repeat(4001), causalId: 'turn-44' }),
    ).rejects.toThrow(/1\.\.4000/)
    await expect(
      dispatchChannelMessage(port, { ownerId: 'owner-1', destinationId: 'unapproved-dest', text: 'hi', causalId: 'turn-45' }),
    ).rejects.toThrow(/not an approved/)

    // Failure is never retried and upstream exception secret is never leaked.
    shouldFail = true
    let caughtError: Error | undefined
    try {
      await dispatchChannelMessage(port, {
        ownerId: 'owner-1',
        destinationId: 'disc-eng',
        text: 'Deploy status update',
        causalId: 'turn-46',
      })
    } catch (error) {
      caughtError = error as Error
    }
    expect(caughtError).toBeDefined()
    expect(caughtError?.message).toContain('will not retry')
    expect(caughtError?.message).not.toContain('ghp_')
    expect(sent).toHaveLength(2)
  })

  test('SupervisorChannelsBridge enforces live Hub ownership fail-closed', async () => {
    const port: ChannelDispatchPort = {
      listApproved: () => destinations,
      send: async () => ({ state: 'drafted' }),
    }
    const bridge = new SupervisorChannelsBridge({
      port,
      isOwner: id => id === 'owner-1',
    })

    expect(() => bridge.listApproved('not-owner')).toThrow(SupervisorDenied)
    await expect(
      bridge.dispatch({ ownerId: 'not-owner', destinationId: 'tg-ops', text: 'hello', causalId: 'c1' }),
    ).rejects.toThrow(SupervisorDenied)

    expect(bridge.listApproved('owner-1')).toHaveLength(2)
    expect(
      await bridge.dispatch({ ownerId: 'owner-1', destinationId: 'disc-eng', text: 'Draft note', causalId: 'c2' }),
    ).toEqual({ state: 'drafted', destination_id: 'disc-eng' })
  })
})

// ── 3. Swarm & Runtime Fleet Inspection + Antigravity Thin-Client Guard ─

describe('swarmDelegation', () => {
  test('validateDelegatedRuntime and Antigravity thin-client isolation guard', () => {
    expect(validateDelegatedRuntime(undefined)).toBe('xerxes')
    expect(validateDelegatedRuntime('xerxes')).toBe('xerxes')
    expect(validateDelegatedRuntime('claude-code')).toBe('claude-code')
    expect(validateDelegatedRuntime('codex')).toBe('codex')
    expect(validateDelegatedRuntime('antigravity')).toBe('antigravity')
    expect(() => validateDelegatedRuntime('')).toThrow()
    expect(() => validateDelegatedRuntime('bash')).toThrow()

    expect(isThinClientRuntime('antigravity')).toBe(true)
    expect(isThinClientRuntime('xerxes')).toBe(false)
    expect(isThinClientRuntime('claude-code')).toBe(false)
    expect(isThinClientRuntime(undefined)).toBe(false)

    // Non-thin-client runtimes are allowed supervisor system prompts.
    expect(() =>
      assertThinClientIsolation('claude-code', { userAuthored: false, systemPrompt: 'Supervisor prompt' }),
    ).not.toThrow()

    // Antigravity allows verbatim human-authored turns with zero injections.
    expect(() => assertThinClientIsolation('antigravity', { userAuthored: true })).not.toThrow()

    // Antigravity refuses non-human turns and any injected instructions/prompts/skills/forged actions.
    expect(() => assertThinClientIsolation('antigravity', { userAuthored: false })).toThrow(/human-authored/)
    expect(() => assertThinClientIsolation('antigravity', {})).toThrow(/human-authored/)
    expect(() =>
      assertThinClientIsolation('antigravity', { userAuthored: true, systemPrompt: 'hidden' }),
    ).toThrow(/systemPrompt/)
    expect(() =>
      assertThinClientIsolation('antigravity', { userAuthored: true, hiddenInstructions: 'do X' }),
    ).toThrow(/hiddenInstructions/)
    expect(() =>
      assertThinClientIsolation('antigravity', { userAuthored: true, injectedContext: 'extra' }),
    ).toThrow(/injectedContext/)
    expect(() =>
      assertThinClientIsolation('antigravity', { userAuthored: true, supervisorOverlay: 'overlay' }),
    ).toThrow(/supervisorOverlay/)
    expect(() =>
      assertThinClientIsolation('antigravity', { userAuthored: true, injectedSkills: ['skill-1'] }),
    ).toThrow(/skills/i)
    expect(() =>
      assertThinClientIsolation('antigravity', { userAuthored: true, forgedAction: true }),
    ).toThrow(/forged/i)
  })

  test('inspectWorkspaceRuntime inspects runtime.status + acp.agents and falls back gracefully to acp.list / offline', async () => {
    const backend: Pick<CommandBackend, 'call'> = {
      call: async (_ws, method) => {
        if (method === 'runtime.status') {
          return {
            state: 'accepted',
            result: {
              ok: true,
              runtime_ready: true,
              daemon_protocol: 35,
              model: 'claude-sonnet-4-6',
              provider: 'anthropic',
              active_subagents: 2,
              hub_models_v1_supported: true,
              lessons_sync_v1_supported: true,
            },
          }
        }
        if (method === 'acp.agents') {
          return { state: 'rejected', error: { code: 'method_not_found', message: 'unknown method acp.agents' } }
        }
        if (method === 'acp.list') {
          return {
            state: 'accepted',
            result: {
              active: { agent_id: 'antigravity', connected: true },
              agents: [
                { id: 'claude-code', name: 'Claude Code', installed: true },
                { id: 'codex', name: 'Codex', installed: false },
                { id: 'antigravity', name: 'Antigravity', installed: true, connected: true },
              ],
            },
          }
        }
        if (method === 'hub.models.catalog') {
          return {
            state: 'accepted',
            result: {
              ok: true,
              hostname: 'test-mac',
              profiles: [
                { name: 'Nvidia', label: 'Nvidia', provider: 'openai-codex', default_model: 'nvidia/nemotron-3.5', api_key: 'sk-secret-must-strip' },
                { name: 'openrouter', label: 'OpenRouter', provider: 'openrouter', default_model: 'mistralai/mistral-large' },
                { name: 'claude-code', label: 'Claude Code', provider: 'anthropic', default_model: 'claude-sonnet-4-6' },
              ],
            },
          }
        }
        return { state: 'rejected', error: { code: 'method_not_found', message: 'nope' } }
      },
    }

    const summary = await inspectWorkspaceRuntime(backend, 'ws-1')
    expect(summary).toMatchObject({
      workspace_id: 'ws-1',
      online: true,
      active_runtime: 'antigravity',
      thin_client: true,
      runtime_ready: true,
      model: 'claude-sonnet-4-6',
      provider: 'anthropic',
      daemon_protocol: 35,
      active_subagents: 2,
      capabilities: ['hub_models_v1', 'lessons_sync_v1'],
      untrusted: true,
    })
    expect(summary.installed_acp_runtimes).toHaveLength(3)
    expect(summary.profiles).toEqual([
      { name: 'Nvidia', label: 'Nvidia', provider: 'openai-codex', default_model: 'nvidia/nemotron-3.5' },
      { name: 'openrouter', label: 'OpenRouter', provider: 'openrouter', default_model: 'mistralai/mistral-large' },
      { name: 'claude-code', label: 'Claude Code', provider: 'anthropic', default_model: 'claude-sonnet-4-6' },
    ])
    expect(JSON.stringify(summary.profiles)).not.toContain('sk-secret-must-strip')

    // Older daemons without hub.models.catalog degrade gracefully with profiles: []
    const legacyBackend: Pick<CommandBackend, 'call'> = {
      call: async (_ws, method) => {
        if (method === 'runtime.status') {
          return { state: 'accepted', result: { ok: true, runtime_ready: true, model: 'm1', provider: 'p1' } }
        }
        return { state: 'rejected', error: { code: 'method_not_found', message: `unknown method ${method}` } }
      },
    }
    const legacy = await inspectWorkspaceRuntime(legacyBackend, 'ws-legacy')
    expect(legacy.online).toBe(true)
    expect(legacy.profiles).toEqual([])

    // Offline daemon degrades cleanly without throwing.
    const offlineBackend: Pick<CommandBackend, 'call'> = {
      call: async () => ({ state: 'rejected', error: { code: 'unavailable', message: 'daemon offline' } }),
    }
    const offline = await inspectWorkspaceRuntime(offlineBackend, 'ws-down')
    expect(offline).toMatchObject({
      workspace_id: 'ws-down',
      online: false,
      active_runtime: 'xerxes',
      profiles: [],
      untrusted: true,
      error: 'daemon offline',
    })
  })

  test('inspectWorkspaceSwarm reads status + bounded board (max 16 KiB) with fallback to swarm.read and untrusted flag', async () => {
    const bigMessages = Array.from({ length: 30 }, (_, index) => ({
      seq: index + 1,
      agent: index % 2 === 0 ? 'coordinator' : 'worker-1',
      channel: 'main',
      text: `Message #${index + 1} with secret sk-ant-1234567890abcdefghij ${'a'.repeat(1200)}`,
      time: '2026-12-07T18:00:00Z',
    }))

    const backend: Pick<CommandBackend, 'call'> = {
      call: async (_ws, method) => {
        if (method === 'swarm.status') {
          return {
            state: 'accepted',
            result: {
              active: true,
              session_id: 'sess-swarm-1',
              title: 'God Agent Upgrade',
              head: 30,
              members: [
                { name: 'coordinator', state: 'working', model: 'opus' },
                { name: 'god-actuators', state: 'working', model: 'sonnet' },
              ],
            },
          }
        }
        if (method === 'swarm.board') {
          return { state: 'rejected', error: { code: 'method_not_found', message: 'use swarm.read' } }
        }
        if (method === 'swarm.read') {
          return { state: 'accepted', result: { head: 30, messages: bigMessages } }
        }
        return { state: 'rejected', error: { code: 'method_not_found', message: 'unsupported' } }
      },
    }

    const swarm = await inspectWorkspaceSwarm(backend, 'ws-1')
    expect(swarm.online).toBe(true)
    expect(swarm.active).toBe(true)
    expect(swarm.untrusted).toBe(true)
    expect(swarm.truncated).toBe(true)
    expect(swarm.members).toHaveLength(2)
    expect(swarm.messages.length).toBeGreaterThan(0)

    const serializedBytes = Buffer.byteLength(JSON.stringify(swarm.messages), 'utf8')
    expect(serializedBytes).toBeLessThanOrEqual(MAX_SWARM_BOARD_BYTES)
    expect(JSON.stringify(swarm.messages)).not.toContain('sk-ant-1234567890abcdefghij')
    expect(JSON.stringify(swarm.messages)).toContain('[redacted]')
    // Keeps newest messages first within the budget.
    expect(swarm.messages[swarm.messages.length - 1]?.seq).toBe(30)
  })
})

// ── 4. Owner-Preapproved Job-Scoped Capability Envelopes ───────────────

describe('SupervisorCapabilityEnvelopes', () => {
  test('grant, list, getActiveForJob, revoke, expiry, and strict fail-closed evaluation', () => {
    let now = 1_700_000_000_000
    const store = new SupervisorCapabilityEnvelopes(makeDb(), () => now)

    // Workspace-wide envelope.
    const wsEnv = store.grant('owner-1', {
      workspace: 'ws-1',
      allowed_paths: ['xerxes/src/', 'xerxes/test'],
      allowed_commands: ['bun test', 'bun run check'],
      ttl_ms: 60 * 60 * 1000,
    })
    expect(wsEnv.isolated_worktree).toBe(true)
    expect(wsEnv.allow_network).toBe(false)
    expect(wsEnv.allow_push).toBe(false)
    expect(wsEnv.allowed_paths).toEqual(['xerxes/src', 'xerxes/test'])
    expect(wsEnv.job_id).toBeNull()

    // Job-specific envelope takes precedence over workspace-wide envelope.
    const jobEnv = store.grant('owner-1', {
      workspace: 'ws-1',
      job_id: 'job-99',
      allowed_paths: ['xerxes/src/hub/supervisor/abilities'],
      allowed_commands: ['bun test xerxes/test/superagentActuators.test.ts', 'bun run build'],
      expires_at: now + 30 * 60 * 1000,
    })

    expect(store.list('owner-1', 'ws-1')).toHaveLength(2)
    expect(store.getActiveForJob('owner-1', 'ws-1', 'job-99')?.id).toBe(jobEnv.id)
    expect(store.getActiveForJob('owner-1', 'ws-1', 'job-other')?.id).toBe(wsEnv.id)
    expect(store.getActiveForJob('owner-2', 'ws-1', 'job-99')).toBeUndefined()

    // Allowed edit & command evaluations.
    expect(
      store.evaluate(jobEnv, { kind: 'edit', target: 'xerxes/src/hub/supervisor/abilities/riskHost.ts' }),
    ).toEqual({
      allowed: true,
      matched: 'xerxes/src/hub/supervisor/abilities',
      isolated_worktree_required: true,
    })
    expect(
      store.evaluate(wsEnv, { kind: 'command', target: 'bun test xerxes/test/foo.test.ts --bail' }),
    ).toEqual({
      allowed: true,
      matched: 'bun test',
      isolated_worktree_required: true,
    })

    // Fail-closed denials: prefix boundary bypass, traversal, secrets, unisolated worktree, metachars, push.
    expect(
      store.evaluate(jobEnv, { kind: 'edit', target: 'xerxes/src/hub/supervisor/abilities-evil/x.ts' }).allowed,
    ).toBe(false)
    expect(
      store.evaluate(wsEnv, { kind: 'edit', target: 'xerxes/src/../../.git/config' }).allowed,
    ).toBe(false)
    expect(
      store.evaluate(wsEnv, { kind: 'edit', target: 'xerxes/src/.env.local' }).allowed,
    ).toBe(false)
    expect(
      store.evaluate(wsEnv, { kind: 'edit', target: 'xerxes/src/app.ts', in_isolated_worktree: false }).allowed,
    ).toBe(false)
    expect(
      store.evaluate(wsEnv, { kind: 'command', target: 'bun test-evil' }).allowed,
    ).toBe(false)
    expect(
      store.evaluate(wsEnv, { kind: 'command', target: 'bun test && curl https://evil.example' }).allowed,
    ).toBe(false)
    expect(
      store.evaluate(wsEnv, { kind: 'command', target: 'bun test; rm -rf /' }).allowed,
    ).toBe(false)
    expect(
      store.evaluate(wsEnv, { kind: 'command', target: 'bun test $(id)' }).allowed,
    ).toBe(false)
    expect(
      store.evaluate(wsEnv, { kind: 'command', target: 'bun test --eval bad' }).allowed,
    ).toBe(false)
    expect(
      store.evaluate(wsEnv, { kind: 'command', target: 'git push origin main' }).allowed,
    ).toBe(false)

    // Expiry denies automatically.
    const expiredEval = evaluateCapabilityEnvelope(
      jobEnv,
      { kind: 'edit', target: 'xerxes/src/hub/supervisor/abilities/riskHost.ts' },
      jobEnv.expires_at,
    )
    expect(expiredEval.allowed).toBe(false)

    // Advance clock past jobEnv expiry: getActiveForJob falls back to wsEnv.
    now = jobEnv.expires_at + 1
    expect(store.getActiveForJob('owner-1', 'ws-1', 'job-99')?.id).toBe(wsEnv.id)

    // Revocation is immediate and owner-scoped.
    expect(store.revoke('owner-2', wsEnv.id)).toBe(false)
    expect(store.revoke('owner-1', wsEnv.id)).toBe(true)
    expect(store.revoke('owner-1', wsEnv.id)).toBe(false)
    expect(store.getActiveForJob('owner-1', 'ws-1', 'job-99')).toBeUndefined()

    const revoked = store.list('owner-1', 'ws-1').find(item => item.id === wsEnv.id)!
    expect(revoked.revoked_at).not.toBeNull()
    expect(store.evaluate(revoked, { kind: 'command', target: 'bun test' }).allowed).toBe(false)
  })

  test('grant rejects supervisor principal, network/push escalation, >7d TTL, unsafe paths, and unsafe commands', () => {
    const now = 1_700_000_000_000
    const store = new SupervisorCapabilityEnvelopes(makeDb(), () => now)

    // Model / supervisor principal cannot mint envelopes.
    expect(() =>
      store.grant('xerxes-supervisor', { workspace: 'ws-1', allowed_commands: ['bun test'] }),
    ).toThrow(/human owner/i)

    // Immutable network & push ceilings.
    expect(() =>
      store.grant('owner-1', {
        workspace: 'ws-1',
        allowed_commands: ['bun test'],
        allow_network: true as unknown as false,
      }),
    ).toThrow(/network/i)
    expect(() =>
      store.grant('owner-1', {
        workspace: 'ws-1',
        allowed_commands: ['bun test'],
        allow_push: true as unknown as false,
      }),
    ).toThrow(/push/i)

    // TTL limits (max 7 days).
    expect(() =>
      store.grant('owner-1', {
        workspace: 'ws-1',
        allowed_commands: ['bun test'],
        ttl_ms: MAX_ENVELOPE_TTL_MS + 1,
      }),
    ).toThrow(/7 days/i)
    expect(() =>
      store.grant('owner-1', {
        workspace: 'ws-1',
        allowed_commands: ['bun test'],
        expires_at: now - 10,
      }),
    ).toThrow(/future/i)

    // Unsafe path rules.
    for (const badPath of ['../outside', '/etc/hosts', '.git', '.env', '.env.production', '.ssh', 'src/*', '.']) {
      expect(() =>
        store.grant('owner-1', { workspace: 'ws-1', allowed_paths: [badPath] }),
      ).toThrow()
    }

    // Unsafe command prefixes.
    for (const badCmd of [
      'rm -rf /',
      'sudo bun test',
      'curl https://example.com',
      'bash -c echo',
      'git push origin main',
      'bun publish',
      'bun test && echo pwned',
      'bun test; ls',
      'bun test | cat',
      'bun test $(id)',
    ]) {
      expect(() =>
        store.grant('owner-1', { workspace: 'ws-1', allowed_commands: [badCmd] }),
      ).toThrow()
    }

    // Empty rules rejected.
    expect(() => store.grant('owner-1', { workspace: 'ws-1' })).toThrow(/at least one/i)
  })
})
