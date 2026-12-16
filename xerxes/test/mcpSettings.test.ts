// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, readFile, rm, stat, symlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { loadMcpConfig } from '../src/mcp/config.js'
import { MCPManager } from '../src/mcp/manager.js'
import { McpSettingsStore, replaceMcpSettings } from '../src/mcp/settingsStore.js'
import type { MCPServerConfig } from '../src/mcp/types.js'
import { withTempDir } from './support/tempWorkspace.js'

const stubClient = (config: MCPServerConfig, hooks: { connect?: () => Promise<void>; disconnect?: () => Promise<void> }) => ({
  config, tools: [], resources: [], prompts: [],
  connect: hooks.connect ?? (async () => {}),
  disconnect: hooks.disconnect ?? (async () => {}),
  callTool: async () => ({ content: [] }),
  readResource: async () => ({ contents: [] }),
  getPrompt: async () => ({ messages: [] }),
})

test('MCP settings save preserves siblings and rejects stale, malformed and linked files', () => withTempDir(async dir => {
  const path = join(dir, 'mcp.json'), store = new McpSettingsStore(path)
  await writeFile(path, JSON.stringify({ alpha: { command: 'old' }, beta: { command: 'other', env: { TOKEN: 'secret' } } }))
  const first = store.read()
  const saved = store.replace({ name: 'alpha', command: 'new' }, first.revision)
  expect(saved.revision).not.toBe(first.revision)
  expect(store.read()).toEqual(saved)
  expect(saved.servers[1]?.env).toEqual({ TOKEN: 'secret' })
  expect((await stat(path)).mode & 0o777).toBe(0o600)
  expect(() => store.replace({ name: 'alpha', command: 'stale' }, first.revision)).toThrow('changed')
  expect(() => store.replace({ name: 'alpha', enabled: 'false' }, saved.revision)).toThrow()
  expect(store.read()).toEqual(saved)
  await writeFile(path, '{"bad":false}')
  expect(() => store.read()).toThrow('invalid entries')
  await rm(path); await symlink(join(dir, 'target'), path)
  expect(() => store.read()).toThrow()
}))

test.each(['success', 'connection', 'stale', 'locked', 'cancel'] as const)('MCP settings coordinate disk and live state on %s', mode => withTempDir(async dir => {
  const path = join(dir, 'mcp.json'), store = new McpSettingsStore(path), controller = new AbortController(), disconnected: string[] = []
  const manager = new MCPManager({
    clientFactory: config => stubClient(config, {
      async connect() {
        if (config.command !== 'new') return
        if (mode === 'connection') throw new Error('private-token')
        if (mode === 'stale') await writeFile(path, JSON.stringify({ alpha: { command: 'external' } }))
        if (mode === 'locked') await writeFile(`${path}.settings-lock`, 'owned by another writer')
        if (mode === 'cancel') controller.abort('private-token')
      },
      async disconnect() { disconnected.push(config.command!) },
    }),
  })
  try {
    await writeFile(path, JSON.stringify({ alpha: { command: 'old' } }))
    const settings = store.read()
    await manager.addServer(settings.servers[0]!, true)
    const previous = manager.getServer('alpha')
    const updating = replaceMcpSettings(manager, store, { name: 'alpha', command: 'new', env: { TOKEN: 'private-token' } }, settings.revision, controller.signal)
    if (mode === 'success') {
      const saved = await updating
      expect(store.read()).toEqual(saved)
      expect(manager.getServer('alpha')?.config.command).toBe('new')
      expect(disconnected).toEqual(['old'])
    } else {
      await expect(updating).rejects.not.toThrow('private-token')
      expect(manager.getServer('alpha')).toBe(previous)
      expect(store.read().servers[0]?.command).toBe(mode === 'stale' ? 'external' : 'old')
      expect(disconnected).toEqual(['new'])
      if (mode === 'locked') expect(await readFile(`${path}.settings-lock`, 'utf8')).toBe('owned by another writer')
    }
  } finally { await manager.disconnectAll() }
}))

test.each(['success', 'connection', 'shutdown', 'collision'] as const)('new MCP settings creation handles %s without partial publication', mode => withTempDir(async dir => {
  const store = new McpSettingsStore(join(dir, 'mcp.json'))
  let manager: MCPManager, cleaned = 0
  manager = new MCPManager({
    clientFactory: config => stubClient(config, {
      async connect() {
        if (mode === 'connection') throw new Error('Cannot connect')
        if (mode === 'shutdown') await manager.disconnectAll()
      },
      async disconnect() { cleaned++ },
    }),
  })
  try {
    const empty = store.read()
    expect(empty.servers).toEqual([])
    if (mode === 'collision') await manager.addServer({ name: 'new', command: 'project', enabled: false })
    const pending = replaceMcpSettings(manager, store, { name: 'new', command: 'bun' }, empty.revision, undefined, true)
    if (mode === 'success') {
      const result = await pending
      expect(store.read()).toEqual(result)
      expect(manager.getServer('new')?.config.command).toBe('bun')
      expect((await stat(store.path)).nlink).toBe(1)
      expect((await stat(store.path)).mode & 0o777).toBe(0o600)
      await expect(replaceMcpSettings(manager, store, { name: 'new', command: 'other' }, result.revision, undefined, true)).rejects.toThrow('already exists')
    } else {
      await expect(pending).rejects.toThrow()
      expect(store.read()).toEqual(empty)
      expect(manager.getServer('new')).toBeUndefined()
      expect(cleaned).toBe(mode === 'collision' ? 0 : 1)
    }
  } finally { await manager.disconnectAll() }
}))

test.skipIf(process.platform === 'win32').each(['absolute', 'home argument', 'home executable'] as const)('MCP settings create discovers stdio tools with %s paths', mode => withTempDir(async dir => {
  const store = new McpSettingsStore(join(dir, 'mcp.json'))
  const bin = join(dir, 'Bun Runtime'), script = join(dir, 'MCP Fixture', 'cli.js')
  const literalArgs = ['~', '~other/file', '~\\other', 'text ~/embedded', '$HOME/example', '*', 'one two']
  const expectedArgs = [`${dir}/MCP Fixture/../other path`, ...literalArgs]
  const env = { HOME: join(dir, 'Child Home'), MCP_FIXTURE_TOKEN: '~/literal fake token $HOME' }
  const config = {
    name: 'local', command: mode === 'home executable' ? '~/Bun Runtime' : bin, timeoutMs: 2_000, env,
    args: mode === 'home argument' ? ['~/MCP Fixture/cli.js', '~/MCP Fixture/../other path', ...literalArgs] : [script, ...expectedArgs],
  }
  await symlink(process.execPath, bin)
  await mkdir(join(dir, 'MCP Fixture'))
  await writeFile(script, String.raw`
    const expectedArgs = ${JSON.stringify(expectedArgs)};
    if (JSON.stringify(process.argv.slice(2)) !== JSON.stringify(expectedArgs) ||
        process.env.HOME !== ${JSON.stringify(env.HOME)} || process.env.MCP_FIXTURE_TOKEN !== ${JSON.stringify(env.MCP_FIXTURE_TOKEN)}) process.exit(1);
    let initialized = false;
    let buffer = '';
    const decoder = new TextDecoder();
    for await (const chunk of Bun.stdin.stream()) {
      buffer += decoder.decode(chunk, { stream: true });
      for (let nl; (nl = buffer.indexOf('\n')) >= 0;) {
        const line = buffer.slice(0, nl);
        buffer = buffer.slice(nl + 1);
        handle(line);
      }
    }
    function handle(line) {
      const { id, method } = JSON.parse(line);
      if (method === 'notifications/initialized') initialized = true;
      if (id === undefined) return;
      const result = method === 'initialize'
        ? { protocolVersion: '2024-11-05', capabilities: { tools: {} }, serverInfo: { name: 'fixture', version: '1' } }
        : method === 'tools/list' && initialized ? { tools: [{ name: 'verified', inputSchema: { type: 'object' } }] } : null;
      console.log(JSON.stringify({ jsonrpc: '2.0', id, ...(result ? { result } : { error: { code: -32601, message: 'Unavailable' } }) }));
    }
  `)
  // Give the execution host its own HOME and stdio outside the Bun test runner.
  const check = `
    import assert from 'node:assert/strict';
    import { MCPManager } from ${JSON.stringify(new URL('../src/mcp/manager.ts', import.meta.url).href)};
    import { McpSettingsStore, replaceMcpSettings } from ${JSON.stringify(new URL('../src/mcp/settingsStore.ts', import.meta.url).href)};
    const config = ${JSON.stringify(config)};
    const store = new McpSettingsStore(${JSON.stringify(store.path)});
    const manager = new MCPManager();
    try {
      const result = await replaceMcpSettings(manager, store, config, store.read().revision, undefined, true);
      assert.deepEqual(manager.getServer('local')?.tools.map(tool => tool.name), ['verified']);
      assert.deepEqual(manager.getServer('local')?.config, config);
      assert.deepEqual(result.servers, [config]);
      assert.deepEqual(store.read(), result);
    } finally { await manager.disconnectAll(); }
  `
  const driver = Bun.spawn([process.execPath, '-e', check], {
    cwd: dir, env: { HOME: dir, XERXES_HOME: dir }, stdin: 'ignore', stdout: 'inherit', stderr: 'inherit',
  })
  expect(await driver.exited).toBe(0)
  expect(store.read().servers).toEqual([config])
}))

test.skipIf(process.platform === 'win32').each(['editor', 'startup'] as const)('MCP %s rejects a FIFO without waiting for a writer', mode => withTempDir(async dir => {
  let child: ReturnType<typeof Bun.spawn> | undefined, timer: ReturnType<typeof setTimeout> | undefined
  try {
    const path = join(dir, 'mcp.json')
    expect(await Bun.spawn(['mkfifo', path], { stdout: 'pipe', stderr: 'pipe' }).exited).toBe(0)
    const script = mode === 'startup'
      ? `import { loadMcpConfig } from ${JSON.stringify(new URL('../src/mcp/config.ts', import.meta.url).pathname)}; const r = loadMcpConfig(process.argv[1]); if (r.servers.length || r.warnings.length !== 1) process.exit(2)`
      : `import { McpSettingsStore } from ${JSON.stringify(new URL('../src/mcp/settingsStore.ts', import.meta.url).pathname)}; try { new McpSettingsStore(process.argv[1]).read(); process.exit(2) } catch (e) { if (!String(e).includes('regular file')) throw e }`
    child = Bun.spawn([process.execPath, '-e', script, path], { stdout: 'pipe', stderr: 'pipe' })
    let timedOut = false
    timer = setTimeout(() => { timedOut = true; child?.kill('SIGKILL') }, 2000)
    const code = await child.exited
    expect(timedOut).toBe(false)
    expect(code).toBe(0)
  } finally {
    if (timer) clearTimeout(timer)
    if (child) { child.kill(); await child.exited }
  }
}))

test('MCP settings enforce the byte limit and reject invalid UTF-8', () => withTempDir(async dir => {
  const path = join(dir, 'mcp.json'), store = new McpSettingsStore(path), source = '{"servers":[]}'
  await writeFile(path, source.padEnd(1_048_576))
  expect(store.read().servers).toEqual([])
  await writeFile(path, source.padEnd(1_048_577))
  expect(() => store.read()).toThrow('1 MiB')
  expect(loadMcpConfig(path).warnings).toHaveLength(1)
  expect(loadMcpConfig(path).servers).toEqual([])
  await writeFile(path, Buffer.concat([Buffer.from('{"alpha":{"command":"'), Buffer.from([0xff]), Buffer.from('"}}')]))
  expect(() => store.read()).toThrow('UTF-8')
  expect(loadMcpConfig(path).warnings).toHaveLength(1)
  expect(loadMcpConfig(path).servers).toEqual([])
}))

test('MCP startup retains linked-file support while settings editing rejects links', () => withTempDir(async dir => {
  const target = join(dir, 'shared.json'), path = join(dir, 'mcp.json')
  await writeFile(target, JSON.stringify({ alpha: { command: 'bun', enabled: false } }))
  await symlink(target, path)
  expect(loadMcpConfig(path).warnings).toEqual([])
  expect(loadMcpConfig(path).servers[0]?.command).toBe('bun')
  expect(() => new McpSettingsStore(path).read()).toThrow()
}))

test.each(['array', 'wrapped', 'map'])('atomic edits preserve opaque metadata and original %s shape through removal', shape => withTempDir(async dir => {
  const store = new McpSettingsStore(join(dir, 'mcp.json'))
  const alpha = { command: 'fake', future: { nested: [1, false] }, clientInfo: { name: 'client', version: 'v', opaque: 'keep' } }
  const beta = { command: 'other', future: { sibling: true } }
  const document = (first?: typeof alpha & { enabled?: boolean }) => {
    const servers = [...(first ? [{ name: 'alpha', ...first }] : []), { name: 'beta', ...beta }]
    return shape === 'array' ? servers : shape === 'wrapped' ? { servers, schema: 12 } : { ...(first ? { alpha: first } : {}), beta }
  }
  await writeFile(store.path, JSON.stringify(document(alpha)))
  const original = store.read()
  const changed = store.replace({ ...original.servers[0], enabled: false }, original.revision)
  expect(await Bun.file(store.path).json()).toEqual(document({ ...alpha, enabled: false }))
  expect(() => store.remove('alpha', original.revision)).toThrow('changed')
  expect(store.read()).toEqual(changed)
  store.remove('alpha', changed.revision)
  expect(await Bun.file(store.path).json()).toEqual(document())
  expect((await stat(store.path)).mode & 0o777).toBe(0o600)
}))
