// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { chmodSync, utimesSync } from 'node:fs'
import { lstat, mkdir, readdir } from 'node:fs/promises'
import { join } from 'node:path'

import { afterEach, expect, test } from 'bun:test'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import {
  analyzeCodeStructure,
  applyDiff,
  copyFile,
  createDiff,
  deleteFile,
  detectLanguage,
  findAndReplace,
  gitAdd,
  gitApplyPatch,
  gitDiff,
  gitLog,
  gitStatus,
  listDirectory,
  moveFile,
  readFile,
  registerCodingTools,
  runGit,
  writeFile,
} from '../src/tools/codingTools.js'
import { fileStateTracker } from '../src/tools/fileState.js'
import { DEFAULT_MAX_READ_FILE_BYTES, MAX_READ_WINDOW_CHARS } from '../src/tools/fileTools.js'
import { WorkspacePathResolver } from '../src/tools/pathSafety.js'
import { toolCall } from './support/mockProvider.js'
import { withTempDir, withTempGitRepo, withTempWorkspace } from './support/tempWorkspace.js'

const inWs = (run: (ws: string, paths: WorkspacePathResolver) => Promise<void>) =>
  withTempWorkspace(({ dir, paths }) => run(dir, paths), 'xerxes-coding-tools-')

async function withStubGit(script: string, run: (ws: string, stub: string) => Promise<void>): Promise<void> {
  await withTempDir(async ws => withTempDir(async stubDir => {
    const stub = join(stubDir, 'git')
    await Bun.write(stub, `#!/bin/sh\n${script}`)
    chmodSync(stub, 0o755)
    await run(ws, stub)
  }, 'xerxes-stub-git-'), 'xerxes-run-git-')
}

afterEach(() => { fileStateTracker.clear() })

test('coding file operations stay in the workspace and preserve useful edit output', () => inWs(async (_ws, paths) => {
  const write = await writeFile({ content: 'one\ntwo\nthree\n', file_path: 'src/example.txt' }, paths)
  expect(write).toContain('Successfully wrote'); expect(write).toContain('@@')
  const chunk = await readFile({ end_line: 2, file_path: 'src/example.txt', start_line: 2 }, paths)
  expect(chunk).toContain('     2 | two'); expect(chunk).toContain('Continue with start_line=3')
  expect(await listDirectory({ directory: '.', pattern: '**/*.txt', recursive: true }, paths)).toContain('src/example.txt')
  expect(await copyFile({ destination: 'copy.txt', source: 'src/example.txt' }, paths)).toContain('Successfully copied')
  expect(await moveFile({ destination: 'moved.txt', source: 'copy.txt' }, paths)).toContain('Successfully moved')
  expect(await findAndReplace({ backup: true, file_path: 'moved.txt', replace: 'TWO', search: 'two' }, paths)).toContain('Replaced 1')
  expect(await Bun.file(await paths.resolve('moved.txt.bak')).text()).toContain('two')
  expect(await deleteFile({ path: 'moved.txt' }, paths)).toContain('Successfully deleted')
  await expect(readFile({ file_path: '../outside.txt' }, paths)).rejects.toThrow()
}))

test('unified diff creation round-trips additions, removals, and no-final-newline files', () => {
  const original = 'alpha\nbeta\ngamma'; const modified = 'alpha\nBETA\ngamma\ndelta\n'
  const diff = createDiff({ file_name: 'sample.txt', modified, original })
  expect(diff).toContain('--- a/sample.txt'); expect(diff).toContain('+++ b/sample.txt'); expect(diff).toContain('\\ No newline at end of file')
  expect(applyDiff({ diff, original })).toBe(modified)
  const many = Array.from({ length: 20 }, (_, i) => 'line-' + i).join('\n') + '\n'
  const changed = many.replace('line-1', 'changed-1').replace('line-18', 'changed-18')
  const sep = createDiff({ modified: changed, original: many })
  expect(sep.match(/^@@/gm)).toHaveLength(2); expect(applyDiff({ diff: sep, original: many })).toBe(changed)
})

test('find/replace and code analysis expose the legacy coding surface', () => inWs(async (_ws, paths) => {
  await Bun.write(await paths.resolve('module.ts'), 'import { value } from "./value.js"\n\n// public model\nexport class Worker {\n  run(): void {}\n}\nexport const convert = (value: string) => value.toUpperCase()\n')
  const analysis = await analyzeCodeStructure({ file_path: 'module.ts' }, paths)
  expect(analysis).toContain('Language: TypeScript'); expect(analysis).toContain('Worker'); expect(analysis).toContain('convert')
  expect(detectLanguage('test.py')).toBe('Python'); expect(detectLanguage('.xyz')).toBe('Unknown')
}))

test('git status, add, diff, and log run with direct argv inside a contained repository', () => withTempGitRepo(async ({ dir, git }) => {
  const paths = new WorkspacePathResolver(dir)
  await git('config', 'core.autocrlf', 'false')
  await Bun.write(join(dir, 'tracked.txt'), 'before\n')
  expect(await gitAdd({ files: ['tracked.txt'] }, paths)).toContain('Successfully staged')
  await git('commit', '-m', 'initial')
  const patch = createDiff({ from_file: 'tracked.txt', modified: 'patched\n', original: 'before\n', to_file: 'tracked.txt' })
  expect(await gitApplyPatch({ check_only: true, patch_content: patch }, paths)).toBe('Patch can be applied cleanly')
  expect(await gitApplyPatch({ patch_content: patch }, paths)).toBe('Patch applied successfully')
  expect(await Bun.file(join(dir, 'tracked.txt')).text()).toBe('patched\n')
  await Bun.write(join(dir, 'tracked.txt'), 'after\n')
  expect(await gitStatus({}, paths)).toContain('Modified (unstaged)')
  expect(await gitDiff({ context_lines: 0 }, paths)).toContain('-before')
  expect(await gitLog({ max_commits: 1 }, paths)).toContain('initial')
}, { prefix: 'xerxes-coding-git-' }))

test('lower-case coding schemas register independently from the newer camel-case file tools', () => inWs(async (_ws, paths) => {
  const reg = new ToolRegistry(); registerCodingTools(reg, paths)
  expect(reg.definitions().map(d => d.function.name)).toContain('analyze_code_structure')
  expect(await reg.execute(toolCall('write_file', { content: 'registered\n', file_path: 'registered.txt' }), { metadata: {} })).toContain('Successfully wrote')
}))

test('write_file defaults to no overwrite and skips the diff preview for oversized inputs but still writes', () => inWs(async (ws, paths) => {
  const original = Array.from({ length: 1_100 }, (_, i) => 'old-line-' + i).join('\n') + '\n'
  const modified = Array.from({ length: 1_100 }, (_, i) => 'new-line-' + i).join('\n') + '\n'
  await Bun.write(join(ws, 'large.txt'), original)
  await expect(writeFile({ content: modified, file_path: 'large.txt' }, paths)).rejects.toThrow('overwrite=true')
  const written = await writeFile({ content: modified, file_path: 'large.txt', overwrite: true }, paths)
  expect(written).toContain('Successfully wrote'); expect(written).toContain('diff skipped'); expect(written).not.toContain('@@')
  expect(await Bun.file(join(ws, 'large.txt')).text()).toBe(modified)
  expect(() => createDiff({ modified, original })).toThrow('diff limit')
}))

test('read_file refuses a whole-file read past the cap but reads a window of the same file', () => inWs(async (ws, paths) => {
  const body = Array.from({ length: 12_000 }, (_, i) => `line ${i} ${'x'.repeat(20)}`).join('\n')
  expect(body.length).toBeGreaterThan(DEFAULT_MAX_READ_FILE_BYTES)
  await Bun.write(join(ws, 'huge.txt'), body)
  await expect(readFile({ file_path: 'huge.txt', end_line: -1 }, paths)).rejects.toThrow(String(DEFAULT_MAX_READ_FILE_BYTES) + '-byte limit for a whole-file read_file read; read it in windows (start_line and end_line)')
  expect(await readFile({ file_path: 'huge.txt', start_line: 9_001, end_line: 9_002 }, paths)).toContain('line 9000 ')
}))

test('read_file refuses a window over the character ceiling instead of dumping a generated file', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'bundle.min.js'), 'a'.repeat(MAX_READ_WINDOW_CHARS + 1))
  const minified = readFile({ file_path: 'bundle.min.js' }, paths)
  await expect(minified).rejects.toThrow(String(MAX_READ_WINDOW_CHARS) + '-character read_file window ceiling')
  await expect(minified).rejects.toThrow('GrepTool')
  await Bun.write(join(ws, 'wide.txt'), ('y'.repeat(49) + '\n').repeat(2_000))
  await expect(readFile({ end_line: -1, file_path: 'wide.txt', start_line: 101 }, paths)).rejects.toThrow('retry with end_line=')
  expect(await readFile({ file_path: 'wide.txt' }, paths)).toContain('Continue with start_line=401')
}))

test('find_and_replace validates the regex before writing a backup and keeps $ sequences literal', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'target.txt'), 'alpha beta\n')
  await expect(findAndReplace({ file_path: 'target.txt', regex: true, replace: 'x', search: '([' }, paths)).rejects.toThrow('valid JavaScript regular expression')
  expect(await Bun.file(join(ws, 'target.txt.bak')).exists()).toBeFalse()
  expect(await Bun.file(join(ws, 'target.txt')).text()).toBe('alpha beta\n')
  expect(await findAndReplace({ backup: false, file_path: 'target.txt', regex: true, replace: '[$&][$1]', search: 'beta' }, paths)).toContain('Replaced 1')
  expect(await Bun.file(join(ws, 'target.txt')).text()).toBe('alpha [$&][$1]\n')
}))

test('find_and_replace refuses regex mode beyond the subject-size cap but allows literal mode', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'subject.txt'), 'x'.repeat(1_000_001))
  await expect(findAndReplace({ backup: false, file_path: 'subject.txt', regex: true, replace: 'y', search: 'x+' }, paths)).rejects.toThrow('regex subject limit')
  expect(await findAndReplace({ backup: false, file_path: 'subject.txt', replace: 'yyy', search: 'xxx' }, paths)).toContain('Replaced')
}))

test('the coding surface enforces the same read-before-write rule as the upper-case tools', () => inWs(async (ws, paths) => {
  const path = join(ws, 'module.ts'); await Bun.write(path, 'export const value = 1\n'); const ctx = { sessionId: 'session-coding' }
  await expect(findAndReplace({ backup: false, file_path: 'module.ts', replace: '2', search: '1' }, paths, ctx)).rejects.toThrow('requires reading "module.ts" first')
  expect(await Bun.file(path).text()).toBe('export const value = 1\n')
  await readFile({ file_path: 'module.ts' }, paths, ctx)
  expect(await findAndReplace({ backup: false, file_path: 'module.ts', replace: '2', search: '1' }, paths, ctx)).toContain('Replaced 1 occurrence(s)')
  await Bun.write(path, 'export const value = 99\nexport const extra = true\n')
  const future = new Date(Date.now() + 5_000); utimesSync(path, future, future)
  await expect(writeFile({ content: 'export const value = 3\n', file_path: 'module.ts', overwrite: true }, paths, ctx)).rejects.toThrow('a whole-file write would discard those changes')
  expect(await Bun.file(path).text()).toContain('export const extra = true')
}))

test('runGit collects output even when a hook keeps the pipe open after git exits', () =>
  withStubGit('(sleep 30) &\necho hook-output\nexit 0\n', async (ws, stub) => {
    const t0 = Date.now()
    const out = await runGit(ws, ['status'], undefined, undefined, stub)
    expect(Date.now() - t0).toBeLessThan(10_000)
    expect(out).toContain('hook-output')
  }))

// These stubs ignore SIGTERM, so they also watch the test runner: an interrupted run must not leave one spinning forever.
test('runGit rejects with the timeout error instead of hanging when the child ignores SIGTERM', () =>
  withStubGit("trap '' TERM\n(sleep 3) &\necho out\nwhile kill -0 $PPID 2>/dev/null; do :; done\n", async (ws, stub) => {
    const t0 = Date.now()
    await expect(runGit(ws, [stub], undefined, 800, '/bin/sh')).rejects.toThrow('command timed out after 800ms')
    const elapsed = Date.now() - t0; expect(elapsed).toBeGreaterThan(700); expect(elapsed).toBeLessThan(15_000)
  }))

test('move_file refuses an existing destination without overwrite and never leaves residue', () => inWs(async (ws, paths) => {
  await Bun.write(join(ws, 'src.txt'), 'source\n'); await Bun.write(join(ws, 'dst.txt'), 'destination\n')
  await expect(moveFile({ destination: 'dst.txt', source: 'src.txt' }, paths)).rejects.toThrow('already exists; pass overwrite=true to replace it')
  expect(await Bun.file(join(ws, 'src.txt')).text()).toBe('source\n'); expect(await Bun.file(join(ws, 'dst.txt')).text()).toBe('destination\n')
  expect(await moveFile({ destination: 'dst.txt', overwrite: true, source: 'src.txt' }, paths)).toContain('Successfully moved')
  expect(await Bun.file(join(ws, 'dst.txt')).text()).toBe('source\n'); expect(await Bun.file(join(ws, 'src.txt')).exists()).toBeFalse()
  expect(await Array.fromAsync(new Bun.Glob('*.tmp').scan({ cwd: ws }))).toEqual([])
}))

test('move_file moves a directory to a fresh destination with overwrite=false', () => inWs(async (ws, paths) => {
  await mkdir(join(ws, 'project/nested'), { recursive: true }); await Bun.write(join(ws, 'project/nested/leaf.txt'), 'inside\n')
  expect(await moveFile({ destination: 'moved/project', source: 'project' }, paths)).toContain('Successfully moved')
  expect(await Bun.file(join(ws, 'moved/project/nested/leaf.txt')).text()).toBe('inside\n')
  expect(await Bun.file(join(ws, 'project/nested/leaf.txt')).exists()).toBeFalse()
  expect((await lstat(join(ws, 'moved/project'))).isDirectory()).toBeTrue()
  expect(await readdir(join(ws, 'moved'))).toEqual(['project'])
}))

test('move_file still refuses an existing destination for directories without overwrite', () => inWs(async (ws, paths) => {
  await mkdir(join(ws, 'src'), { recursive: true }); await mkdir(join(ws, 'dst'), { recursive: true }); await Bun.write(join(ws, 'src/a.txt'), 'a\n')
  await expect(moveFile({ destination: 'dst', source: 'src' }, paths)).rejects.toThrow('already exists; pass overwrite=true to replace it')
  expect(await Bun.file(join(ws, 'src/a.txt')).text()).toBe('a\n'); expect(await readdir(join(ws, 'dst'))).toEqual([])
}))

test.skipIf(process.platform === 'win32')('runGit takes down a hook helper forked during the kill window', () => withTempDir(async ws => {
  const logPath = join(ws, 'ticks.log')
  await withTempDir(async stubDir => {
    const stub = join(stubDir, 'git')
    await Bun.write(stub, `#!/bin/sh\ntrap '(while kill -0 $PPID 2>/dev/null; do echo tick >> "${logPath}"; sleep 0.05; done) &' TERM\necho out\nwhile kill -0 $PPID 2>/dev/null; do :; done\n`)
    chmodSync(stub, 0o755)
    const t0 = Date.now()
    await expect(runGit(ws, [stub], undefined, 800, '/bin/sh')).rejects.toThrow('command timed out after 800ms')
    const elapsed = Date.now() - t0; expect(elapsed).toBeGreaterThan(2_500); expect(elapsed).toBeLessThan(15_000)
    await Bun.sleep(200)
    const file = Bun.file(logPath)
    const before = (await file.exists()) ? (await file.text()).length : -1
    expect(before).toBeGreaterThan(0)
    await Bun.sleep(300)
    expect((await file.exists()) ? (await file.text()).length : -1).toBe(before)
  }, 'xerxes-stub-git-')
}, 'xerxes-run-git-late-fork-'))
