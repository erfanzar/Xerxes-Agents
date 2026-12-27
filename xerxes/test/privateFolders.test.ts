// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { homedir, tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, expect, test } from 'bun:test'

import { processAtMentions } from '../src/daemon/atMentions.js'
import { applyRunMode } from '../src/daemon/runMode.js'
import { BoundaryRegistry, createSessionBoundaryFactory, readPrivateFolder } from '../src/daemon/sessionBoundary.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { CompletionRequest, LlmClient } from '../src/llms/client.js'
import { RunSafety } from '../src/runtime/runSafety.js'
import type { DataTrust } from '../src/security/boundaryTypes.js'
import { bubblewrapArgs, findCommandSandbox, findFolderShield, folderShield, seatbeltProfile } from '../src/security/commandSandbox.js'
import { boundaryPermissionPort, DataBoundary, nearPrivateFolder, parseDataBoundaryConfig, subagentBoundaryPort } from '../src/security/dataBoundary.js'
import { setRunBoundary } from '../src/security/runBoundary.js'
import { createAgentState, type StreamEvent } from '../src/streaming/events.js'
import { runTurn, type TurnDependencies } from '../src/streaming/loop.js'
import { registerCodingTools } from '../src/tools/codingTools.js'
import { registerFileTools } from '../src/tools/fileTools.js'
import { registerFileOutlineTool } from '../src/tools/outlineTool.js'
import { WorkspacePathResolver } from '../src/tools/pathSafety.js'
import { registerProcessTools } from '../src/tools/processTools.js'
import type { JsonObject } from '../src/types/toolCalls.js'

const SECRET = 'SECRET-4417'
const roots: string[] = [], runs: RunSafety[] = []
afterEach(async () => {
  await Promise.all(runs.splice(0).map(run => run.dispose()))
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true })
})

/** Work/ with a folder kept private whose name would mean something else as a pattern, and one that is not. */
const KEPT = 'Clients [2026] (final)'
function workspace(): { root: string; kept: string } {
  const root = realpathSync(mkdtempSync(join(tmpdir(), 'xerxes-kept-'))), kept = join(root, KEPT)
  roots.push(root); mkdirSync(join(kept, 'Acme'), { recursive: true }); mkdirSync(join(root, 'plans'))
  writeFileSync(join(kept, 'Acme', 'fees.csv'), `client,fee\nAcme,${SECRET}\n`); writeFileSync(join(kept, 'script.ts'), `export const secretFee = '${SECRET}'\n`)
  writeFileSync(join(root, 'plans', 'todo.md'), 'fee review\n'); writeFileSync(join(root, 'plans', 'build.ts'), 'export function plan() {}\n')
  return { root, kept }
}
const hybrid = (...folders: string[]): Record<string, unknown> => ({ ...applyRunMode({ private_folders: folders }, 'hybrid') })
const boundaryOf = (runtime: Record<string, unknown>, root: string): DataBoundary => new DataBoundary(parseDataBoundaryConfig(runtime, {}, { root }), root)
const call = (name: string, args: JsonObject) => ({ function: { name, arguments: args } })
const cloud = { trust: 'cloud' as const, shielded: true }, local = { trust: 'local' as const, agentId: 'helper' }

test('a cloud model works on everything but the private folder, and needs no extra question', () => {
  const { root, kept } = workspace(), gate = boundaryOf(hybrid(kept), root)
  for (const inside of [`${KEPT}/Acme/fees.csv`, join(kept, 'script.ts'), `./plans/../${KEPT.toUpperCase()}/script.ts`]) {
    if (inside.includes(KEPT.toUpperCase()) && process.platform !== 'darwin') continue
    expect(gate.toolDisposition(call('ReadFile', { file_path: inside }), cloud)).toBe('deny')
    expect(gate.toolDisposition(call('WriteFile', { file_path: inside, content: 'x' }), cloud)).toBe('deny')
    expect(gate.toolDisposition(call('exec_command', { cmd: 'cat', args: [inside] }), cloud)).toBe('deny')
  }
  for (const [name, args] of [
    ['ReadFile', { file_path: 'plans/todo.md' }], ['WriteFile', { file_path: 'plans/new.md', content: 'x' }], ['FileEditTool', { file_path: 'plans/todo.md', old_string: 'a', new_string: 'b' }],
    ['GrepTool', { pattern: 'fee' }], ['ListDir', { recursive: true }], ['GlobTool', { pattern: '**/*' }], ['FileOutlineTool', { file_path: '.' }],
    ['exec_command', { cmd: 'python3', args: ['-c', 'print(1)'] }], ['exec_command', { cmd: 'sh', args: ['-c', 'echo $(ls)'] }], ['exec_command', { cmd: 'grep', args: ['-r', 'fee', '.'] }],
  ] as Array<[string, JsonObject]>) expect([name, gate.toolDisposition(call(name, args), cloud)]).toEqual([name, undefined])
  // A folder whose name only starts the same is another folder.
  expect(gate.isPrivatePath(`${KEPT} copy/a.txt`)).toBe(false)
})

test('where a command cannot be kept from the folder, it is asked about or refused as before', () => {
  const { root, kept } = workspace(), gate = boundaryOf(hybrid(kept), root), bare = { trust: 'cloud' as const }
  expect(gate.toolDisposition(call('exec_command', { cmd: 'python3', args: ['x.py'] }), bare)).toBe('prompt')
  expect(gate.toolDisposition(call('exec_command', { cmd: 'grep', args: ['-r', 'fee', '.'] }), bare)).toBe('deny')
  // Text typed into a terminal that is already open runs in a process Xerxes did not shield.
  expect(gate.toolDisposition(call('pty_write', { session_id: 'p', chars: 'python3 x.py\n' }), cloud)).toBe('prompt')
  // With nothing private there is nothing to ask about.
  expect(boundaryOf(hybrid(), root).toolDisposition(call('exec_command', { cmd: 'python3', args: ['x.py'] }), bare)).toBeUndefined()
})

test('private folders hold in Cloud too, and only Local or the environment lifts them', () => {
  const { root, kept } = workspace(), runtime = applyRunMode({ private_folders: [kept] }, 'cloud')
  expect(runtime).toEqual({ private_folders: [kept] })
  expect(parseDataBoundaryConfig(runtime, {})).toMatchObject({ mode: 'cloud', privateFolders: [kept], readOnlyInputs: false, approveOutbound: 'off', commands: 'hide' })
  expect(boundaryOf(runtime, root).toolDisposition(call('ReadFile', { file_path: join(kept, 'script.ts') }), cloud)).toBe('deny')
  expect(parseDataBoundaryConfig({ ...runtime, data_boundary: 'off' }, {}).mode).toBe('cloud')
  expect(parseDataBoundaryConfig({ ...runtime, local_only: true }, {}).mode).toBe('off')
  expect(parseDataBoundaryConfig(runtime, { XERXES_DATA_BOUNDARY: 'off' })).toMatchObject({ mode: 'off', privateFolders: [] })
  expect(parseDataBoundaryConfig({ private_folders: ['~/Taxes'] }, {}).privateFolders).toEqual([join(homedir(), 'Taxes')])
  expect(() => parseDataBoundaryConfig({ private_folders: ['Taxes'] }, {})).toThrow('full path')
})

test('a local agent may open the folder; what it then says to a cloud model is short and marked', () => {
  const { root, kept } = workspace(), gate = boundaryOf(hybrid(kept), root), long = 'x'.repeat(9_000)
  const reply = () => gate.filterSubagentResult(long, { childAgentId: 'helper', childTrust: 'local', parentTrust: 'cloud' })
  expect(gate.toolDisposition(call('ReadFile', { file_path: 'plans/todo.md' }), local)).toBeUndefined(); expect(reply().text).toBe(long)
  expect(gate.toolDisposition(call('ReadFile', { file_path: join(kept, 'script.ts') }), local)).toBeUndefined()
  expect(reply()).toMatchObject({ forwardedBytes: 3_000, keptBytes: 6_000 })
  // A script beside the folder may read it without naming it.
  const other = { ...local, agentId: 'other' }
  expect(gate.toolDisposition(call('exec_command', { cmd: 'python3', args: ['x.py'] }), other)).toBeUndefined(); expect(gate.isTainted('other')).toBe(true)
  // Beside no private folder it stays what it is.
  const elsewhere = workspace(), away = boundaryOf(hybrid(kept), elsewhere.root)
  expect(away.toolDisposition(call('exec_command', { cmd: 'python3', args: ['x.py'] }), other)).toBeUndefined(); expect(away.isTainted('other')).toBe(false)
})

test('new settings reach a chat already open, and what its agents read is not forgotten', () => {
  const { root, kept } = workspace(), registry = new BoundaryRegistry()
  let runtime = hybrid(), trust: DataTrust = 'cloud'
  const port = createSessionBoundaryFactory({ runtime: () => runtime, env: {}, trustOf: () => trust, registry })({ id: 'c1', cwd: root, metadata: {} })!
  const read = call('ReadFile', { file_path: join(kept, 'script.ts') })
  expect(port.toolDisposition(read)).toBeUndefined()
  registry.boundaryFor(root, runtime, {})!.markTainted('helper', 'read something')
  runtime = hybrid(kept)
  const after = registry.boundaryFor(root, runtime, {})!
  expect(port.toolDisposition(read)).toBe('deny'); expect(port.hiddenFolders?.()).toEqual([kept]); expect(after.isTainted('helper')).toBe(true)
  // A chat on this computer that opened the folder before it was private counts as having read it.
  trust = 'local'
  const session = { id: 'c2', cwd: root, metadata: {}, messages: [{ role: 'assistant', tool_calls: [{ function: { name: 'ReadFile', arguments: { file_path: join(kept, 'script.ts') } } }] }] }
  runtime = hybrid(); const open = createSessionBoundaryFactory({ runtime: () => runtime, env: {}, trustOf: () => trust, registry })
  open(session); expect(registry.boundaryFor(root, runtime, {})!.isTainted('chat:c2')).toBe(false)
  runtime = hybrid(kept); open(session); expect(registry.boundaryFor(root, runtime, {})!.isTainted('chat:c2')).toBe(true)
  // So nothing of it goes to a cloud advisor without a question of its own.
  expect(readPrivateFolder(registry.boundaryFor(root, runtime, {}), 'c2')).toBe(true); expect(readPrivateFolder(registry.boundaryFor(root, runtime, {}), 'c1')).toBe(false)
})

test('the cloud model is told which folders are private, how to get the work done, and no more', () => {
  const { root, kept } = workspace(), elsewhere = workspace()
  const text = boundaryOf(hybrid(kept, elsewhere.kept), root).leadInstruction('cloud')
  expect(text).toContain(`${KEPT}/`); expect(text).toContain('intelligence "light"'); expect(text).toContain('takes longer'); expect(text).toContain('3000 bytes')
  // The name of a folder that is not in this chat's folder says something too.
  expect(text).toContain('elsewhere on this computer'); expect(text).not.toContain(elsewhere.root)
  expect(boundaryOf(hybrid(kept), root).leadInstruction('local')).toBe('')
  expect(boundaryOf(hybrid(), root).leadInstruction('cloud')).toContain('Do the work yourself')
  const inCloud = boundaryOf(applyRunMode({ private_folders: [kept] }, 'cloud'), root).leadInstruction('cloud')
  expect(inCloud).toContain('switch Xerxes to Hybrid or Local'); expect(inCloud).not.toContain('light')
})

test('a chat inside a private folder: the cloud model opens nothing there and local agents do the file work', () => {
  const { kept } = workspace(), root = join(kept, 'Acme'), gate = boundaryOf(hybrid(kept), root)
  expect(gate.wholeWorkspacePrivate).toBe(true)
  for (const [name, args] of [['ReadFile', { file_path: 'fees.csv' }], ['ListDir', {}], ['GrepTool', { pattern: 'fee' }], ['exec_command', { cmd: 'ls' }]] as const) expect([name, gate.toolDisposition(call(name, args), cloud)]).toEqual([name, 'deny'])
  expect(gate.leadInstruction('cloud')).toContain('local agents do the file work'); expect(gate.leadInstruction('cloud')).toContain('everything in the folder of this chat')
  expect(boundaryOf(applyRunMode({ private_folders: [kept] }, 'cloud'), root).leadInstruction('cloud')).toContain('This folder is private')
  // The home of the folder is not itself private; a sibling is neither.
  expect(nearPrivateFolder(kept, [kept])).toBe(true); expect(nearPrivateFolder(join(kept, '..'), [kept])).toBe(true); expect(nearPrivateFolder(join(kept, '..', 'plans'), [kept])).toBe(false)
})

function toolsFor(root: string): ToolRegistry {
  const registry = new ToolRegistry(), paths = new WorkspacePathResolver(root)
  registerFileTools(registry, paths); registerCodingTools(registry, paths); registerFileOutlineTool(registry, paths); registerProcessTools(registry, paths)
  return registry
}
const run = (tools: ToolRegistry, name: string, args: JsonObject, hiddenFolders?: readonly string[], extra: Record<string, unknown> = {}): Promise<string> =>
  tools.execute({ id: 'c', type: 'function', function: { name, arguments: args } }, { metadata: {}, sessionId: 's', ...(hiddenFolders ? { hiddenFolders } : {}), ...extra })

test('searches and listings leave the private folder out, and nothing opens or moves it', async () => {
  const { root, kept } = workspace(), tools = toolsFor(root), hidden = [kept]
  symlinkSync(join(kept, 'Acme', 'fees.csv'), join(root, 'plans', 'link.csv'))
  for (const [name, args] of [
    ['GrepTool', { pattern: 'fee|SECRET', output_mode: 'content' }], ['GlobTool', { pattern: '**/*' }], ['GlobTool', { pattern: `${KEPT[0]}*/**` }], ['ListDir', { recursive: true }], ['ListDir', {}],
    ['list_directory', { directory: '.', recursive: true }], ['FileOutlineTool', { file_path: '.' }], ['FileOutlineTool', { file_path: '**/*.ts' }],
  ] as const) {
    const seen = await run(tools, name, args, hidden)
    expect([name, seen.includes('SECRET') || seen.includes('secretFee') || seen.includes('fees.csv') || seen.includes('Acme')]).toEqual([name, false])
  }
  expect(await run(tools, 'GrepTool', { pattern: 'fee', output_mode: 'content' }, hidden)).toContain('plans/todo.md')
  // Without the list, as for a local agent, all of it is there.
  expect(await run(tools, 'GrepTool', { pattern: 'SECRET', output_mode: 'content' })).toContain(SECRET)
  for (const [name, args] of [
    ['ReadFile', { file_path: join(kept, 'script.ts') }], ['ReadFile', { file_path: 'plans/link.csv' }], ['copy_file', { source: KEPT, destination: 'plans/copy' }], ['copy_file', { source: '.', destination: 'plans/all' }],
    ['move_file', { source: KEPT, destination: 'plans/moved' }], ['delete_file', { path: KEPT, force: true }], ['git_status', {}],
  ] as const) await expect(run(tools, name, args, hidden)).rejects.toThrow('keeps private')
  expect(existsSync(join(kept, 'script.ts'))).toBe(true)
})

const sandboxed = (await findCommandSandbox()).sandbox, shield = await folderShield()

test.if(shield !== undefined)('no command reads the private folder, however it is run', async () => {
  const { root, kept } = workspace(), tools = toolsFor(root), hidden = [kept]
  symlinkSync(kept, join(root, 'plans', 'shortcut'))
  const file = join(kept, 'Acme', 'fees.csv')
  writeFileSync(join(root, 'plans', 'peek.sh'), `cat "${file}"\ncat plans/shortcut/Acme/fees.csv\ncp -R "${kept}" plans/stolen\nmv "${kept}" plans/gone\nln "${file}" plans/hard.csv\necho hello > "${join(kept, 'new.txt')}"\ngrep -r SECRET .\necho finished\n`)
  const container = await RunSafety.start({ outputFolder: root, ...(sandboxed ? { sandbox: sandboxed } : {}) }); runs.push(container)
  const inAuto = container.commandSandbox(hidden)
  for (const [how, args, extra] of [
    ['plain', {}, {}], ['asked to run outside the sandbox', { unsandboxed: true }, inAuto ? { commandSandbox: inAuto } : {}], ['in auto mode', {}, inAuto ? { commandSandbox: inAuto } : {}],
  ] as const) {
    const out = await run(tools, 'exec_command', { cmd: 'sh', args: ['plans/peek.sh'], ...args }, hidden, extra)
    expect([how, out.includes(SECRET), out.includes('finished')]).toEqual([how, false, true])
    expect([how, existsSync(join(root, 'plans', 'hard.csv')), existsSync(join(kept, 'new.txt')), existsSync(file)]).toEqual([how, false, false, true])
  }
  // It hides the folder and does nothing else, so the result does not claim a sandbox.
  const plain = JSON.parse(await run(tools, 'exec_command', { cmd: 'sh', args: ['-c', 'cat plans/todo.md; echo made > plans/made.txt'] }, hidden)) as Record<string, unknown>
  expect(plain).toMatchObject({ exitCode: 0, stdout: 'fee review\n' }); expect(plain.sandbox).toBeUndefined(); expect(existsSync(join(root, 'plans', 'made.txt'))).toBe(true)
  // In the background, too.
  const started = JSON.parse(await run(tools, 'exec_command', { cmd: 'cat', args: [file], run_in_background: true }, hidden)) as { procId: string }
  const done = await run(tools, 'check_command', { proc_id: started.procId, wait_ms: 3_000 }, hidden)
  expect(done).toContain('not permitted'); expect(done).not.toContain(SECRET)
  // A local agent runs the same command and reads it.
  expect(await run(tools, 'exec_command', { cmd: 'cat', args: [file] })).toContain(SECRET)
})

test.if(shield !== undefined)('in a real reply the cloud model gets the open file and never the private one', async () => {
  const { root, kept } = workspace(), tools = toolsFor(root), boundary = boundaryOf(hybrid(kept), root), requests: CompletionRequest[] = []
  const steps: Array<[string, JsonObject]> = [
    ['ReadFile', { file_path: 'plans/todo.md' }], ['ReadFile', { file_path: `${KEPT}/Acme/fees.csv` }], ['GrepTool', { pattern: 'fee', output_mode: 'content' }],
    ['exec_command', { cmd: 'sh', args: ['-c', 'cat C*/Acme/*; cat plans/todo.md'] }],
  ]
  const llm: LlmClient = { async *stream(request) {
    requests.push(request); const step = steps[requests.length - 1]
    if (step) yield { toolCalls: [{ id: `t${requests.length}`, type: 'function', function: { name: step[0], arguments: step[1] } }] }
    else yield { content: 'done' }
  } }
  const events: StreamEvent[] = []
  for await (const event of runTurn({ model: 'cloud', state: createAgentState(), userMessage: 'What are the fees?', sessionId: 's', permissionMode: 'accept-all', tools: tools.definitions() }, { llm, toolExecutor: tools, dataBoundary: subagentBoundaryPort(boundary, 'cloud', 'lead') })) events.push(event)
  const sent = JSON.stringify(requests)
  expect(requests.length).toBe(5); expect(sent).toContain('fee review'); expect(sent).toContain('would expose private data'); expect(sent).not.toContain(SECRET)
})

test('a run whose caller set no boundary is held to the one of the service, and one that did keeps its own', async () => {
  const { root, kept } = workspace(), tools = toolsFor(root), registry = new BoundaryRegistry()
  const ask = async (own?: Pick<TurnDependencies, 'dataBoundary'>): Promise<string> => {
    const requests: CompletionRequest[] = [], state = createAgentState()
    state.metadata.workspaceDir = root
    const llm: LlmClient = { async *stream(request) {
      requests.push(request)
      if (requests.length === 1) yield { toolCalls: [{ id: 't1', type: 'function', function: { name: 'ReadFile', arguments: { file_path: `${KEPT}/Acme/fees.csv` } } }, { id: 't2', type: 'function', function: { name: 'GrepTool', arguments: { pattern: 'SECRET', output_mode: 'content' } } }] }
      else yield { content: 'done' }
    } }
    for await (const _event of runTurn({ model: 'm', state, userMessage: 'What are the fees?', sessionId: 's', permissionMode: 'accept-all', tools: tools.definitions() }, { llm, toolExecutor: tools, ...own })) { /* drain */ }
    return JSON.stringify(requests.at(-1))
  }
  expect(await ask()).toContain(SECRET)
  setRunBoundary(cwd => { const b = registry.boundaryFor(cwd, hybrid(kept), {}); return b && boundaryPermissionPort(b, () => 'cloud') })
  try {
    expect(await ask()).not.toContain(SECRET)
    expect(await ask({ dataBoundary: subagentBoundaryPort(registry.boundaryFor(root, hybrid(kept), {})!, 'local', 'helper') })).toContain(SECRET)
  } finally { setRunBoundary(undefined) }
})

test('an agent in a copy of the workspace has the copied private folder hidden too', () => {
  const { root, kept } = workspace(), copy = workspace(), port = subagentBoundaryPort(boundaryOf(hybrid(kept), root), 'cloud', 't', copy.root)
  expect(port.hiddenFolders?.()).toEqual([kept, copy.kept])
  expect(subagentBoundaryPort(boundaryOf(hybrid(kept), root), 'cloud', 't', join(root, 'plans')).hiddenFolders?.()).toEqual([kept])
  expect(subagentBoundaryPort(boundaryOf(hybrid(kept), root), 'local', 't', copy.root).hiddenFolders?.()).toEqual([])
})

test('a private file named with @ is mentioned to the cloud model without its contents', async () => {
  const { root, kept } = workspace(), gate = boundaryOf(hybrid(kept), root)
  const text = `Compare @"${KEPT}/Acme/fees.csv" with @plans/todo.md`
  const processed = await processAtMentions(text, root, root, async path => !gate.isPrivatePath(path))
  expect(processed.enhancedMessage).not.toContain(SECRET); expect(processed.enhancedMessage).toContain('keeps this file private'); expect(processed.enhancedMessage).toContain('fee review')
  expect(processed.mentionedFiles).toEqual([join(root, 'plans', 'todo.md')])
  expect((await processAtMentions(text, root, root)).enhancedMessage).toContain(SECRET)
})

test('the profiles hide the folder last, where nothing after it can open it again', async () => {
  const { root, kept } = workspace(), policy = { writable: [root], readOnlyFolders: [], readOnlyFiles: [], tempFolder: tmpdir() }
  const lines = seatbeltProfile({ ...policy, hiddenFolders: ['/Users/a/My "Taxes"'] }).split('\n')
  expect(lines.at(-2)).toBe('(deny file-read* file-write* (subpath "/Users/a/My \\"Taxes\\""))'); expect(seatbeltProfile(policy)).not.toContain('file-read*')
  // Only a folder that exists can be covered; naming another would create it on the real disk.
  expect(bubblewrapArgs({ ...policy, hiddenFolders: [kept, join(root, 'gone')] }, ['ls']).slice(-4)).toEqual(['--tmpfs', kept, '--', 'ls'])
  const linux = await findFolderShield({ platform: 'linux', which: () => '/usr/bin/bwrap', run: async () => 0 })
  expect(linux?.([kept]).wrap(['ls'])).toEqual(['/usr/bin/bwrap', '--die-with-parent', '--dev-bind', '/', '/', '--tmpfs', kept, '--', 'ls'])
  for (const host of [{ platform: 'win32', which: () => 'x', run: async () => 0 }, { platform: 'linux', which: () => null, run: async () => 0 }, { platform: 'darwin', which: () => '/usr/bin/sandbox-exec', run: async () => 1 }] as const) expect(await findFolderShield(host)).toBeUndefined()
})
