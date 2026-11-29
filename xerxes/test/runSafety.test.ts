// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, expect, test } from 'bun:test'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { LlmClient, LlmDelta } from '../src/llms/client.js'
import { buildLeanSystemPrompt } from '../src/runtime/leanPrompt.js'
import { MAX_LOCKED_INPUTS, RunSafety } from '../src/runtime/runSafety.js'
import { bubblewrapArgs, findCommandSandbox, seatbeltProfile, type CommandSandbox, type CommandSandboxHost } from '../src/security/commandSandbox.js'
import { createAgentState, type StreamEvent } from '../src/streaming/events.js'
import { runTurn } from '../src/streaming/loop.js'
import { permissionDisposition, type PermissionMode } from '../src/streaming/permissions.js'
import { WorkspacePathResolver } from '../src/tools/pathSafety.js'
import { executeCommand, registerProcessTools, type ProcessResult } from '../src/tools/processTools.js'
import type { JsonObject, ToolCall, ToolDefinition } from '../src/types/toolCalls.js'
import { scriptedLlm, toolCall } from './support/mockProvider.js'

const folders: string[] = []; const runs: RunSafety[] = []
afterEach(async () => {
  await Promise.all(runs.splice(0).map(r => r.dispose()))
  for (const f of folders.splice(0)) rmSync(f, { recursive: true, force: true })
})

const taskFolder = (): string => {
  const f = realpathSync(mkdtempSync(join(tmpdir(), 'xerxes-run-safety-')))
  folders.push(f); writeFileSync(join(f, 'data.csv'), 'region,units\nnorth,3\n'); return f
}
const start = async (folder: string, sandbox?: CommandSandbox): Promise<RunSafety> => {
  const run = await RunSafety.start({ outputFolder: folder, ...(sandbox ? { sandbox } : { sandboxUnavailable: 'none in this test' }) })
  runs.push(run); return run
}
const call = (name: string, inputs: JsonObject): ToolCall => toolCall(name, inputs)
const fakeSandbox: CommandSandbox = { runner: 'seatbelt', bind: p => ({ runner: 'seatbelt', env: { TMPDIR: p.tempFolder }, wrap: argv => ['sandboxed', ...argv] }) }
const disp = (run: RunSafety, target: ToolCall, mode: PermissionMode = 'auto') => permissionDisposition(target, mode, undefined, undefined, { runSafety: run })
const gitFolder = (): string => {
  const f = realpathSync(mkdtempSync(join(tmpdir(), 'xerxes-run-safety-git-')))
  folders.push(f)
  const git = (...args: string[]) => { const r = Bun.spawnSync(['git', '-c', 'core.hooksPath=/dev/null', ...args], { cwd: f, stdout: 'ignore', stderr: 'pipe' }); if (r.exitCode !== 0) throw new Error(`git ${args.join(' ')} failed: ${r.stderr.toString()}`) }
  git('init', '-q'); writeFileSync(join(f, 'app.ts'), 'a\n'); mkdirSync(join(f, 'src')); writeFileSync(join(f, 'src/lib.ts'), 'b\n'); git('add', 'app.ts', 'src/lib.ts'); writeFileSync(join(f, 'notes.txt'), 'private\n')
  return f
}

test('auto asks before a write outside the output folder or to an input, and not for a new output file', async () => {
  const run = await start(taskFolder())
  expect(run.inputs()).toEqual(['data.csv'])
  const cases: Array<[ToolCall, 'allow' | 'prompt']> = [
    [call('WriteFile', { file_path: 'region_revenue.csv' }), 'allow'], [call('XlsxWriter', { path: 'out/report.xlsx' }), 'allow'],
    [call('WriteFile', { file_path: 'data.csv' }), 'prompt'], [call('FileEditTool', { file_path: 'data.csv' }), 'prompt'],
    [call('WriteFile', { file_path: '../elsewhere.csv' }), 'prompt'], [call('WriteFile', { file_path: '/etc/hosts' }), 'prompt'],
    [call('CSVProcessor', { operation: 'read', file_path: 'data.csv' }), 'allow'], [call('CSVProcessor', { operation: 'write', file_path: 'data.csv', overwrite: true }), 'prompt'],
    [call('CSVProcessor', { operation: 'write', file_path: 'clean.csv' }), 'allow'], [call('JSONProcessor', { operation: 'save', file_path: 'clean.json', data: {} }), 'allow'],
    [call('JSONProcessor', { operation: 'save', file_path: 'data.csv', data: {}, overwrite: true }), 'prompt'],
    [call('XlsxConvert', { path: 'data.csv', output_path: 'out/data.xlsx' }), 'allow'], [call('XlsxConvert', { path: 'out/data.xlsx', output_path: 'data.csv', overwrite: true }), 'prompt'],
    [call('find_and_replace', { file_path: 'notes.md', search: 'a', replace: 'b' }), 'allow'], [call('find_and_replace', { file_path: 'data.csv', search: 'a', replace: 'b' }), 'prompt'],
    [call('copy_file', { source: 'data.csv', destination: 'out/copy.csv' }), 'allow'], [call('copy_file', { source: 'out/copy.csv', destination: 'data.csv', overwrite: true }), 'prompt'],
    [call('copy_file', { source: 'data.csv', destination: 'out/fresh.csv', overwrite: true }), 'prompt'], [call('copy_file', { source: 'data.csv', destination: '../elsewhere.csv' }), 'prompt'],
    [call('ApplyPatchTool', { patch: '*** Begin Patch\n*** Add File: out/new.py\n+print(1)\n*** End Patch\n' }), 'allow'],
    [call('ApplyPatchTool', { patch: '*** Begin Patch\n*** Add File: out/new2.py\n+x\n*** Update File: data.csv\n@@\n-north,3\n+north,4\n*** End Patch\n' }), 'prompt'],
    [call('ApplyPatchTool', { patch: '*** Begin Patch\n*** Update File: data.csv\n*** Move to: out/data.csv\n@@\n-north,3\n+north,3\n*** End Patch\n' }), 'prompt'],
    [call('ApplyPatchTool', { patch: '' }), 'prompt'],
    [call('NotebookEditTool', { notebook_path: 'out/analysis.ipynb', new_source: 'x' }), 'allow'], [call('NotebookEditTool', { notebook_path: '../nb.ipynb', new_source: 'x' }), 'prompt'],
  ]
  for (const [tc, expected] of cases) expect(disp(run, tc)).toBe(expected)
})

test('without a sandbox a command that is not read-only still asks; with one it runs unless it asks to leave it', async () => {
  const folder = taskFolder(); const py = call('exec_command', { cmd: 'python3', args: ['-'], stdin: 'print(1)' })
  expect(disp(await start(folder), py)).toBe('prompt')
  const sb = await start(folder, fakeSandbox)
  expect(disp(sb, py)).toBe('allow')
  expect(disp(sb, call('exec_command', { cmd: 'curl', args: ['https://example.com'], unsandboxed: true }))).toBe('prompt')
})

test('explicit accept-all and manual keep their meaning; the floor only acts in auto', async () => {
  const run = await start(taskFolder(), fakeSandbox)
  const overwrite = call('WriteFile', { file_path: 'data.csv' })
  // Without the floor accept-all allows everything; the loop hands accept-all
  // the floor only in Private mode, and then only an input write asks.
  expect(permissionDisposition(overwrite, 'accept-all')).toBe('allow')
  expect(disp(run, overwrite, 'accept-all')).toBe('prompt')
  expect(disp(run, call('FileEditTool', { file_path: 'data.csv' }), 'accept-all')).toBe('prompt')
  expect(disp(run, call('WriteFile', { file_path: 'new.csv' }), 'accept-all')).toBe('allow')
  expect(disp(run, call('exec_command', { cmd: 'python3', args: ['x.py'] }), 'accept-all')).toBe('allow')
  expect(disp(run, call('WriteFile', { file_path: 'new.csv' }), 'manual')).toBe('prompt')
  expect(disp(run, call('exec_command', { cmd: 'python3', args: ['x.py'] }), 'plan')).toBe('prompt')
})

test('a symlink inside the folder cannot carry a write outside it', async () => {
  const folder = taskFolder(); const outside = realpathSync(mkdtempSync(join(tmpdir(), 'xerxes-outside-')))
  folders.push(outside); symlinkSync(outside, join(folder, 'link'))
  const run = await start(folder)
  expect(run.isOutputWrite('link/escape.csv')).toBe(false); expect(run.isOutputWrite('fresh/new.csv')).toBe(true)
})

test('an approved write releases that input, and a changed input is reported once', async () => {
  const folder = taskFolder(); writeFileSync(join(folder, 'notes.txt'), 'keep me')
  const run = await start(folder, fakeSandbox)
  expect(run.commandSandbox()?.wrap(['python3'])).toEqual(['sandboxed', 'python3'])
  run.approved(call('FileEditTool', { file_path: 'notes.txt' }))
  expect(disp(run, call('WriteFile', { file_path: 'notes.txt' }))).toBe('allow')
  writeFileSync(join(folder, 'notes.txt'), 'edited with approval')
  writeFileSync(join(folder, 'data.csv'), 'region,units\nnorth,4\n')
  expect(await run.inputFindings()).toEqual([expect.objectContaining({ code: 'input_modified', severity: 'error', path: 'data.csv' })])
  expect(await run.inputFindings()).toEqual([])
  rmSync(join(folder, 'data.csv'))
  expect((await run.inputFindings()).map(f => f.message)).toEqual(['An input file was deleted; inputs stay read-only.'])
})

test('an approved patch or notebook edit releases every input it writes', async () => {
  const folder = taskFolder(); writeFileSync(join(folder, 'notes.txt'), 'keep me'); writeFileSync(join(folder, 'book.ipynb'), '{"cells":[]}')
  const run = await start(folder, fakeSandbox)
  expect(run.isOutputWrite('notes.txt')).toBe(false); expect(run.isOutputWrite('book.ipynb')).toBe(false)
  run.approved(call('ApplyPatchTool', { patch: '*** Begin Patch\n*** Update File: notes.txt\n@@\n-keep me\n+edited\n*** End Patch\n' }))
  expect(run.isOutputWrite('notes.txt')).toBe(true)
  run.approved(call('NotebookEditTool', { notebook_path: 'book.ipynb', cell_index: 0, new_source: 'x' }))
  expect(run.isOutputWrite('book.ipynb')).toBe(true)
  writeFileSync(join(folder, 'notes.txt'), 'edited'); writeFileSync(join(folder, 'book.ipynb'), '{"cells":[{}]}')
  const paths = (await run.inputFindings()).map(f => f.path)
  expect(paths).not.toContain('notes.txt'); expect(paths).not.toContain('book.ipynb')
})

test('approved coding file tools release the inputs they change', async () => {
  const folder = taskFolder(); const names = ['gone.txt', 'moved.txt', 'target.txt', 'edited.txt']
  for (const n of names) writeFileSync(join(folder, n), 'x')
  const run = await start(folder, fakeSandbox)
  run.approved(call('delete_file', { path: 'gone.txt' }))
  run.approved(call('move_file', { source: 'moved.txt', destination: 'elsewhere.txt' }))
  run.approved(call('copy_file', { source: 'gone.txt', destination: 'target.txt', overwrite: true }))
  run.approved(call('find_and_replace', { file_path: 'edited.txt', search: 'x', replace: 'y' }))
  for (const n of names) expect(run.isOutputWrite(n)).toBe(true)
  rmSync(join(folder, 'gone.txt')); rmSync(join(folder, 'moved.txt'))
  writeFileSync(join(folder, 'target.txt'), 'copied'); writeFileSync(join(folder, 'edited.txt'), 'y')
  const shown = (await run.inputFindings()).map(f => f.path)
  for (const n of names) expect(shown).not.toContain(n)
})

test('.git and node_modules are never written without asking, and a huge folder gets no sandbox', async () => {
  const folder = taskFolder(); mkdirSync(join(folder, '.git')); writeFileSync(join(folder, '.git/HEAD'), 'ref: refs/heads/main\n')
  const run = await start(folder, fakeSandbox)
  expect(run.inputs()).toEqual(['data.csv']); expect(run.isOutputWrite('.git/HEAD')).toBe(false); expect(run.isOutputWrite('.git/new-object')).toBe(false)
  const big = taskFolder(); for (let i = 0; i <= MAX_LOCKED_INPUTS; i += 1) writeFileSync(join(big, `f${i}.txt`), '')
  const unlocked = await start(big, fakeSandbox)
  expect(unlocked.commandSandbox()).toBeUndefined(); expect(unlocked.sandboxUnavailable).toContain('more than 2,000 files')
  expect(disp(unlocked, call('exec_command', { cmd: 'python3', args: ['x.py'] }))).toBe('prompt')
})

test('the Seatbelt profile and bubblewrap arguments put the read-only rules after the writable ones', () => {
  const policy = { writable: ['/work', '/tmp/run'], readOnlyFolders: ['/work/.git'], readOnlyFiles: ['/work/data "1".csv'], tempFolder: '/tmp/run' }
  const profile = seatbeltProfile(policy).split('\n')
  expect(profile.slice(0, 4)).toEqual(['(version 1)', '(allow default)', '(deny network*)', '(deny mach-lookup)'])
  const allowWrites = profile.findIndex(l => l.startsWith('(allow file-write*'))
  expect(profile[allowWrites]).toContain('(subpath "/work")')
  expect(profile.findIndex(l => l.includes('(subpath "/work/.git")'))).toBeGreaterThan(allowWrites)
  expect(profile.at(-1)).toBe('(deny file-write* (literal "/work/data \\"1\\".csv"))')
  expect(profile.join('\n')).not.toContain('launchservicesd')
  const args = bubblewrapArgs(policy, ['python3', '-'])
  expect(args.slice(0, 4)).toEqual(['--die-with-parent', '--unshare-net', '--ro-bind', '/'])
  expect(args.indexOf('/work/data "1".csv')).toBeGreaterThan(args.indexOf('/tmp/run'))
  expect(args.slice(-3)).toEqual(['--', 'python3', '-'])
})

test('finding a sandbox needs a runner that really starts a command', async () => {
  const host = (platform: NodeJS.Platform, found: string | null, exit: number): CommandSandboxHost => ({ platform, which: () => found, run: async () => exit })
  expect((await findCommandSandbox(host('darwin', '/usr/bin/sandbox-exec', 0))).sandbox?.runner).toBe('seatbelt')
  expect(await findCommandSandbox(host('linux', null, 0))).toEqual({ reason: expect.stringContaining('bubblewrap (bwrap) is not installed') })
  expect(await findCommandSandbox(host('linux', '/usr/bin/bwrap', 1))).toEqual({ reason: expect.stringContaining('user namespaces') })
  expect((await findCommandSandbox(host('linux', '/usr/bin/bwrap', 0))).sandbox?.runner).toBe('bubblewrap')
  expect(await findCommandSandbox(host('win32', null, 0))).toEqual({ reason: 'no command sandbox is supported on win32' })
})

const onMac = process.platform === 'darwin' ? test : test.skip

onMac('a sandboxed Python step writes new files but not inputs, nothing outside the folder, and no network', async () => {
  const folder = taskFolder(); const found = await findCommandSandbox(); if (!found.sandbox) throw new Error(found.reason)
  const sandbox = (await start(folder, found.sandbox)).commandSandbox()!
  const outside = join(tmpdir(), `xerxes-outside-${crypto.randomUUID()}.txt`)
  const script = `import socket, tempfile\nopen('region_revenue.csv', 'w').write('north,9\\n')\nresults = []\nfor name, action in [('input', lambda: open('data.csv', 'w').write('x')), ('outside', lambda: open(${JSON.stringify(outside)}, 'w').write('x')), ('network', lambda: socket.create_connection(('1.1.1.1', 443), timeout=3)), ('temp', lambda: tempfile.NamedTemporaryFile().write(b'x'))]:\n    try: action(); results.append(name + ":ok")\n    except Exception as error: results.append(name + ":" + type(error).__name__)\nprint(' '.join(results))`
  const res = await executeCommand({ cmd: 'python3', args: ['-'], stdin: script }, new WorkspacePathResolver(folder), undefined, undefined, undefined, undefined, sandbox) as ProcessResult
  expect(res.sandbox).toBe('seatbelt'); expect(res.stdout.trim()).toBe('input:PermissionError outside:PermissionError network:PermissionError temp:ok')
  expect(readFileSync(join(folder, 'region_revenue.csv'), 'utf8')).toBe('north,9\n'); expect(readFileSync(join(folder, 'data.csv'), 'utf8')).toBe('region,units\nnorth,3\n'); expect(existsSync(outside)).toBe(false)
}, 30_000)

onMac('in auto mode the loop runs exec_command in the sandbox without asking', async () => {
  const folder = taskFolder(); const found = await findCommandSandbox(); if (!found.sandbox) throw new Error(found.reason)
  const run = await start(folder, found.sandbox); const reg = new ToolRegistry(); registerProcessTools(reg, new WorkspacePathResolver(folder))
  const llm = scriptedLlm([{ toolCalls: [call('exec_command', { cmd: 'python3', args: ['-'], stdin: "open('data.csv','w').write('x')" })] }, { text: 'done' }])
  const state = createAgentState(); const events: StreamEvent[] = []
  for await (const ev of runTurn({ model: 'test', state, userMessage: 'overwrite the input', sessionId: 'run-safety', permissionMode: 'auto', tools: reg.definitions() }, { llm, toolExecutor: reg, runSafety: run })) events.push(ev)
  expect(events.some(e => e.type === 'permission_request')).toBe(false)
  const exec = state.toolExecutions.at(-1)!
  expect(exec.permitted).toBe(true); expect(JSON.parse(exec.result)).toMatchObject({ sandbox: 'seatbelt', exitCode: 1 })
  expect(readFileSync(join(folder, 'data.csv'), 'utf8')).toBe('region,units\nnorth,3\n')
}, 30_000)

test('the lean prompt tells the model about the sandbox only when commands run in one', () => {
  const base = { cwd: '/work', model: 'ternary-bonsai-2-27b-mlx', date: '2026-11-07', toolNames: ['exec_command', 'WriteFile'] }
  expect(buildLeanSystemPrompt({ ...base, commandSandbox: true })).toContain('set unsandboxed: true; the user is asked first.')
  expect(buildLeanSystemPrompt(base)).not.toContain('unsandboxed')
})

test('in a git repo auto edits tracked files and creates new ones, but untracked files, .git, deletes and moves still ask', async () => {
  const run = await start(gitFolder(), fakeSandbox)
  expect(run.gitMode).toBe(true); expect(run.inputs()).toEqual(['notes.txt'])
  const cases: Array<[ToolCall, 'allow' | 'prompt']> = [
    [call('FileEditTool', { file_path: 'app.ts', old_string: 'a', new_string: 'c' }), 'allow'],
    [call('find_and_replace', { file_path: 'src/lib.ts', search: 'b', replace: 'd' }), 'allow'],
    [call('WriteFile', { file_path: 'src/new.ts', content: 'x' }), 'allow'],
    [call('FileEditTool', { file_path: 'notes.txt', old_string: 'p', new_string: 'q' }), 'prompt'],
    [call('WriteFile', { file_path: '.git/config', content: 'x' }), 'prompt'],
    [call('WriteFile', { file_path: '../outside.ts', content: 'x' }), 'prompt'],
    [call('ApplyPatchTool', { patch: '*** Begin Patch\n*** Update File: app.ts\n@@\n-a\n+b\n*** End Patch\n' }), 'allow'],
    [call('ApplyPatchTool', { patch: '*** Begin Patch\n*** Delete File: src/lib.ts\n*** End Patch\n' }), 'prompt'],
    [call('ApplyPatchTool', { patch: '*** Begin Patch\n*** Update File: app.ts\n*** Move to: app2.ts\n@@\n-a\n+a\n*** End Patch\n' }), 'prompt'],
    [call('delete_file', { path: 'app.ts' }), 'prompt'], [call('move_file', { source: 'app.ts', destination: 'b.ts' }), 'prompt'],
    [call('exec_command', { cmd: 'bun', args: ['test'] }), 'allow'],
  ]
  for (const [tc, expected] of cases) expect(disp(run, tc)).toBe(expected)
  run.approved(call('FileEditTool', { file_path: 'notes.txt' }))
  expect(disp(run, call('FileEditTool', { file_path: 'notes.txt', old_string: 'p', new_string: 'q' }))).toBe('allow')
})

test('git mode reports new untracked files as outputs and checks only untracked inputs; git:false keeps the full lock', async () => {
  const folder = gitFolder(); const run = await start(folder, fakeSandbox)
  writeFileSync(join(folder, 'app.ts'), 'edited\n'); writeFileSync(join(folder, 'report.md'), 'new\n')
  expect((await run.outputs())?.map(o => o.path)).toEqual(['report.md'])
  expect(await run.inputFindings()).toEqual([])
  writeFileSync(join(folder, 'notes.txt'), 'changed\n')
  expect((await run.inputFindings()).map(f => f.path)).toEqual(['notes.txt'])
  const locked = await RunSafety.start({ outputFolder: folder, git: false, sandboxUnavailable: 'none in this test' })
  runs.push(locked); expect(locked.gitMode).toBe(false)
  expect(disp(locked, call('FileEditTool', { file_path: 'app.ts', old_string: 'e', new_string: 'f' }))).toBe('prompt')
})

test('under the accept-all default, Private mode asks before a file tool overwrites an input; other modes do not', async () => {
  const { enableLocalOnly } = await import('../src/runtime/localOnly.js')
  const WRITE: ToolDefinition = {
    type: 'function',
    function: { name: 'WriteFile', description: 'Write a file.', parameters: { type: 'object', properties: { file_path: { type: 'string' }, content: { type: 'string' } } } },
  }
  const overwriteInput = async (answer: 'approve' | 'reject') => {
    const folder = taskFolder()
    const run = await start(folder, fakeSandbox)
    let calls = 0
    const llm: LlmClient = {
      async *stream(): AsyncGenerator<LlmDelta> {
        calls += 1
        if (calls === 1) {
          yield { toolCalls: [call('WriteFile', { file_path: 'data.csv', content: 'overwritten' })] }
          return
        }
        yield { content: 'done' }
      },
    }
    const asked: string[] = []
    const events: StreamEvent[] = []
    for await (const event of runTurn(
      { model: 'test', state: createAgentState(), userMessage: 'clean the data', sessionId: 'private-accept-all', permissionMode: 'accept-all', tools: [WRITE] },
      {
        llm,
        toolExecutor: { execute: async target => { writeFileSync(join(folder, String(target.function.arguments.file_path)), String(target.function.arguments.content)); return 'written' } },
        runSafety: run,
        permissionBroker: { request: async request => { asked.push(request.toolCall.function.name); return answer } },
      },
    )) events.push(event)
    return { asked, content: readFileSync(join(folder, 'data.csv'), 'utf8') }
  }

  // Cloud and Hybrid: accept-all means what it says.
  expect(await overwriteInput('reject')).toEqual({ asked: [], content: 'overwritten' })

  const restore = enableLocalOnly({})
  try {
    // Private: the original survives unless the person says yes.
    expect(await overwriteInput('reject')).toEqual({ asked: ['WriteFile'], content: 'region,units\nnorth,3\n' })
    expect(await overwriteInput('approve')).toEqual({ asked: ['WriteFile'], content: 'overwritten' })
  } finally {
    restore()
  }
})
