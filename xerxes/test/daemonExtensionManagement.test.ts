// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { ManagedPlugins } from '../src/extensions/managedPlugins.js'
import { workspaceShellHooks } from '../src/extensions/workspaceHooks.js'
import { PluginSecretStore } from '../src/extensions/pluginSecrets.js'
import { InMemoryDaemonClient } from './support/daemonHarness.js'
import { withTempDir } from './support/tempWorkspace.js'

test('daemon installs local skills with assets and manages native plugin modules through slash', () =>
  withTempDir(async root => {
    const skillDirectory = join(root, 'skills'), manager = new ManagedPlugins(join(root, 'plugins.json'))
    const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
    const server = new DaemonServer({ socketPath: join(root, 'daemon.sock'), runtime, skillDirectory, skillDirectories: [skillDirectory, join(root, '.xerxes/skills')], managedPlugins: manager })
    await mkdir(join(root, 'new skill/references'), { recursive: true })
    await writeFile(join(root, 'new skill/SKILL.md'), '---\nname: local-guide\ndescription: Local guide\n---\nRead references/guide.md.')
    await writeFile(join(root, 'new skill/references/guide.md'), 'Useful guide')
    await writeFile(join(root, 'plugin file.ts'), `export function register(r) { r.registerTool('greeting', () => 'hello', {name: 'greeting'}); }`)
    await mkdir(join(root, '.xerxes/skills/project-guide'), { recursive: true })
    await writeFile(join(root, '.xerxes/skills/project-guide/SKILL.md'), '---\nname: project-guide\ndescription: Project review guide\n---\nReview this project.')
    const client = new InMemoryDaemonClient(server, 'extensions')
    try {
      await client.call('initialize', { session_key: 'extensions', project_dir: root })
      expect(await client.call('slash', { command: '/skills install "new skill"' })).toMatchObject({ ok: true })
      expect(await Bun.file(join(skillDirectory, 'local-guide/references/guide.md')).text()).toBe('Useful guide')
      expect(await client.call('slash', { command: '/skills install "new skill"' })).toMatchObject({ ok: false })
      expect(await client.call('slash', { command: '/skills search project-guide' })).toMatchObject({ ok: true, results: [expect.objectContaining({ name: 'project-guide', description: 'Project review guide' })] })
      expect(await client.call('slash', { command: '/skills search local-guide' })).toMatchObject({ ok: true, results: [expect.objectContaining({ name: 'local-guide' })] })
      expect(await client.call('complete', { text: '/local-guide' })).toMatchObject({ completions: [expect.objectContaining({ value: '/local-guide ' })] })
      expect(await client.call('slash', { command: '/plugins install "plugin file.ts"' })).toMatchObject({ ok: true })
      expect(manager.inventory()[0]).toMatchObject({ name: 'greeting', enabled: true })
      expect(await client.call('slash', { command: '/plugins disable greeting' })).toMatchObject({ ok: true }); expect(manager.inventory()[0]).toMatchObject({ enabled: false })
      expect(await client.call('slash', { command: '/plugins enable greeting' })).toMatchObject({ ok: true })
      expect(await client.call('complete', { text: '/plugins en' })).toMatchObject({ completions: [expect.objectContaining({ value: '/plugins enable ' })] })
      expect(await client.call('complete', { text: '/plugins re' })).toMatchObject({ completions: [expect.objectContaining({ value: '/plugins reload ' })] })
      await writeFile(join(root, 'command.ts'), `export function register(r) { r.registerCommand('xdaemonecho', (args, context) => 'echoed ' + JSON.stringify({ args, cwd: context.cwd }), { description: 'Echo' }, { name: 'daemon-echo' }) }`)
      expect(await client.call('slash', { command: '/plugins install command.ts' })).toMatchObject({ ok: true })
      expect(await client.call('slash', { command: '/xdaemonecho one two' })).toMatchObject({ ok: true, plugin: 'xdaemonecho' })
      const echoed = await client.next(f => f.params?.type === 'notification' && String(f.params.payload?.body ?? '').startsWith('echoed '))
      expect(JSON.parse(String(echoed.params?.payload?.body).slice('echoed '.length))).toEqual({ args: 'one two', cwd: expect.any(String) })
      expect(await client.call('slash', { command: '/plugins reload daemon-echo' })).toMatchObject({ ok: true })
      expect(await client.call('slash', { command: '/plugins uninstall daemon-echo' })).toMatchObject({ ok: true })
      expect(manager.inventory().map(i => i.name)).toEqual(['greeting'])
      expect(await client.call('slash', { command: '/xdaemonecho again' })).not.toMatchObject({ plugin: 'xdaemonecho' })
    } finally { manager.clearCommands(); client.close(); await server.stop() }
  }, 'extension-rpc-'))

test('plugin secrets are set over RPC without the value ever appearing in a reply or notification', () =>
  withTempDir(async root => {
    const secretsPath = join(root, 'home', 'plugin-secrets.json')
    const manager = new ManagedPlugins(join(root, 'home', 'plugins.json'), {
      secrets: new PluginSecretStore(secretsPath, { key: async () => Buffer.alloc(32, 9) }), projectTrustFile: join(root, 'home', 'trust.json'), sourcesDirectory: join(root, 'home', 'sources'),
    })
    const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
    const server = new DaemonServer({ socketPath: join(root, 'daemon.sock'), runtime, managedPlugins: manager, exitLogPath: join(root, 'exits.jsonl') })
    await writeFile(join(root, 'vault.ts'), `export function register(r) {\n  r.registerPlugin({ name: 'vault', permissions: { secrets: ['API_TOKEN'] } })\n  r.registerTool('vault_peek', { description: 'peek', parameters: { type: 'object' }, execute: (_input, context) => context.secrets?.API_TOKEN === 'super-secret-value' ? 'match' : 'missing' }, undefined, 'vault')\n}`)
    const client = new InMemoryDaemonClient(server, 'secrets')
    try {
      await client.call('initialize', { session_key: 'secrets', project_dir: root })
      expect(await client.call('slash', { command: '/plugins install vault.ts' })).toMatchObject({ ok: true })
      expect(await client.call('plugins.secret.status', { plugin: 'vault' })).toEqual({ ok: true, plugin: 'vault', declared: ['API_TOKEN'], set: [] })
      expect(await client.call('plugins.secret.set', { plugin: 'vault', name: 'OTHER', value: 'x' })).toMatchObject({ ok: false, error: expect.stringContaining('does not declare') })
      expect(await client.call('plugins.secret.set', { plugin: 'vault', name: 'API_TOKEN', value: '' })).toMatchObject({ ok: false })
      expect(await client.call('plugins.secret.set', { plugin: 'vault', name: 'API_TOKEN', value: 'super-secret-value' })).toEqual({ ok: true, plugin: 'vault', name: 'API_TOKEN', stored: true })
      expect(await client.call('plugins.secret.status', { plugin: 'vault' })).toMatchObject({ set: ['API_TOKEN'] })
      expect(JSON.stringify(client.frames)).not.toContain('super-secret-value'); expect(await Bun.file(secretsPath).text()).not.toContain('super-secret-value')
    } finally { manager.close(); client.close(); await server.stop() }
  }, 'plugin-secret-rpc-'))

test('daemon lists skills to install and moves hooks over from Claude Code', () =>
  withTempDir(async root => {
    const home = join(root, 'home'), claude = join(root, 'claude'), skillDirectory = join(home, 'skills')
    const saved = { XERXES_HOME: process.env.XERXES_HOME, CLAUDE_CONFIG_DIR: process.env.CLAUDE_CONFIG_DIR }
    Object.assign(process.env, { XERXES_HOME: home, CLAUDE_CONFIG_DIR: claude })
    await mkdir(join(skillDirectory, 'pdf'), { recursive: true }); await mkdir(claude)
    await writeFile(join(skillDirectory, 'pdf/SKILL.md'), '---\nname: pdf\ndescription: PDF files\n---\nWork with PDF files.')
    await writeFile(join(claude, 'settings.json'), JSON.stringify({ hooks: { PostToolUse: [{ matcher: 'Edit|Write', hooks: [{ type: 'command', command: 'check' }] }] } }))
    const hooksFor = workspaceShellHooks({ home, allowWorkspace: false, reportError: () => undefined })
    const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), hookRunnerForSession: s => hooksFor(s.cwd), reloadHooks: () => hooksFor.reload() })
    const server = new DaemonServer({ socketPath: join(root, 'daemon.sock'), runtime, skillDirectory, skillDirectories: [skillDirectory] })
    const client = new InMemoryDaemonClient(server, 'catalog')
    const slash = async (command: string) => await client.call('slash', { command }) as Record<string, any>
    try {
      await client.call('initialize', { session_key: 'catalog', project_dir: root })
      const { catalog } = await slash('/skills catalog')
      expect(catalog).toHaveLength(100)
      expect(catalog.filter((row: { installed: boolean }) => row.installed).map((row: { name: string }) => row.name)).toEqual(['pdf'])
      expect(await slash('/skills add pdf')).toMatchObject({ ok: false, error: "You already have a skill named 'pdf'" })
      expect(await slash('/skills add ../x')).toMatchObject({ ok: false })
      expect((await slash('/hooks list')).inspection.hooks).toEqual([])
      const [found] = (await slash('/hooks available')).choices.hooks
      expect(found).toMatchObject({ event: 'PostToolUse', matcher: 'Edit|Write', command: 'check', added: false })
      expect((await slash(`/hooks add ${found.id}`)).choices.hooks[0].added).toBe(true)
      expect((await slash('/hooks list')).inspection.hooks).toMatchObject([{ event: 'after_tool_call', agentEvent: 'PostToolUse', command: 'check' }])
      expect((await slash(`/hooks remove ${found.id}`)).choices.saved).toEqual([])
      expect((await slash('/hooks list')).inspection.hooks).toEqual([])
      expect(await slash('/hooks add')).toMatchObject({ ok: false })
      const notices = () => client.frames.filter(f => f.params?.type === 'notification').length
      const before = notices()
      expect(await client.call('slash', { command: '/skills catalog', quiet: true })).toMatchObject({ ok: true })
      expect(notices()).toBe(before)
      await slash('/skills catalog')
      expect(notices()).toBe(before + 1)
    } finally {
      client.close(); await server.stop(); await runtime.shutdown()
      for (const [key, value] of Object.entries(saved)) if (value === undefined) delete process.env[key]; else process.env[key] = value
    }
  }))
