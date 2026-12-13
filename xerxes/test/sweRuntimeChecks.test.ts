// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile, stat, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { describe, expect, test } from 'bun:test'

import { loadBuiltinAgentDefinitions } from '../src/agents/definitions.js'
import type { ToolExecutor } from '../src/executors/toolRegistry.js'
import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'
import {
  MUTATING_TOOL_NAMES, READ_ONLY_INSPECTION_TOOL_NAMES, WorkspaceCheckpointManager, cascadeStep,
  extractMutatedToolPaths, isReadOnlyInspectionTool, runCascadingTurn, turnResultFindings, type CascadeStep,
} from '../src/runtime/cascade.js'
import { EscalationController, parseEscalationConfig } from '../src/runtime/escalationPolicy.js'
import { LEAN_CORE_TOOL_NAMES, LEAN_SWE_TOOL_NAMES, buildLeanSystemPrompt, selectLeanTools } from '../src/runtime/leanPrompt.js'
import { inspectObjectiveResponse, isReadOnlyObjectiveTool } from '../src/runtime/objectiveGuard.js'
import { captureCodeCheckBaseline, extractPatchTargetPaths, findingFingerprint, runResultChecks } from '../src/runtime/resultChecks.js'
import { createAgentState } from '../src/streaming/events.js'
import { fileStateTracker } from '../src/tools/fileState.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'
import { toolCall } from './support/mockProvider.js'
import { withTempDir, withTempGitRepo, withTempWorkspace } from './support/tempWorkspace.js'

const PATCH_EXEC = { name: 'ApplyPatchTool', inputs: { patch: '*** Begin Patch\n*** End Patch' }, permitted: true, result: 'Applied' }
const BUN_TEST_OK = { name: 'exec_command', inputs: { cmd: 'bun', args: ['test'] }, permitted: true, result: JSON.stringify({ exitCode: 0 }) }
const td = (name: string, description: string, props: Record<string, unknown> = {}, required?: string[]): ToolDefinition => ({
  type: 'function', function: { name, description, parameters: { type: 'object', properties: props, ...(required ? { required } : {}) } },
})

describe('code-aware resultChecks: conflict_markers and syntax_error', () => {
  test('detects unresolved Git merge conflict markers in code/config files while ignoring Markdown fenced examples and setext headings', () =>
    withTempWorkspace(async ({ dir, write }) => {
      await write('conflict.ts', 'export function compute(x: number): number {\n<<<<<<< HEAD\n  return x + 1\n=======\n  return x * 2\n>>>>>>> feature/branch\n}')
      await write('guide.md', 'Merge Guide\n=======\n\nExample conflict block inside fenced code:\n```diff\n<<<<<<< HEAD\nfoo\n=======\nbar\n>>>>>>> main\n```\n\n~~~ts\n<<<<<<< stash\n=======\n>>>>>>> theirs\n~~~')
      await write('conflicted-doc.md', '# Notes\n<<<<<<< HEAD\nOurs prose\n=======\nTheirs prose\n>>>>>>> origin/main')
      const findings = await runResultChecks({ workspaceRoot: dir, changedFiles: ['conflict.ts', 'guide.md', 'conflicted-doc.md'] })
      expect(findings.map(f => [f.path, f.code, f.severity])).toEqual([['conflict.ts', 'conflict_markers', 'error'], ['conflicted-doc.md', 'conflict_markers', 'error']])
      for (const ln of ['line 2', 'line 4', 'line 6']) expect(findings[0]?.message).toContain(ln)
    }, 'xerxes-swe-checks-'))

  test('validates TS/TSX/MTS/CTS/JS/JSX/MJS/CJS via Bun.Transpiler and JSON/JSONC with exact line and column coordinates', () =>
    withTempWorkspace(async ({ dir, write }) => {
      const okFiles: Record<string, string> = {
        'valid.ts': 'export interface Opts { readonly count?: number }\nexport const run = async <const T>(v: T): Promise<T> => v satisfies T;\n',
        'valid.tsx': 'export function Badge({ label }: { label: string }) { return <span className="tag">{label}</span> }\n',
        'valid.mts': 'export const value = await Promise.resolve(42);\n', 'valid.cjs': 'module.exports = { ok: true };\n',
        'valid.json': '{\n  "name": "xerxes",\n  "version": 1\n}\n', 'tsconfig.json': '{\n  // JSONC comment allowed in tsconfig\n  "compilerOptions": { "strict": true }\n}\n',
      }
      for (const [k, v] of Object.entries(okFiles)) await write(k, v)
      expect(await runResultChecks({ workspaceRoot: dir, changedFiles: Object.keys(okFiles) })).toEqual([])
      const badFiles: Array<[string, string, RegExp]> = [
        ['broken.ts', 'const ok = 1;\nexport const bad: number = ;\n', /line 2, column \d+/u],
        ['broken.tsx', 'export const View = () => (\n  <div>\n    <span>\n  </div>\n);\n', /line 4, column \d+/u],
        ['broken.mjs', 'export function f(a) {\n  return a +\n}\n', /line 3, column \d+/u],
        ['broken.json', '{\n  "alpha": 1,\n  "beta": \n}\n', /line 4, column 1/u],
      ]
      for (const [k, v] of badFiles) await write(k, v)
      const findings = await runResultChecks({ workspaceRoot: dir, changedFiles: badFiles.map(([k]) => k) })
      expect(findings.map(f => [f.path, f.code, f.severity])).toEqual(badFiles.map(([k]) => [k, 'syntax_error', 'error']))
      badFiles.forEach(([, , re], i) => expect(findings[i]?.message).toMatch(re))
    }, 'xerxes-swe-checks-'))

  test('filters pre-existing baseline code findings (including line-shifted ones) while reporting newly introduced errors', () =>
    withTempWorkspace(async ({ dir, write }) => {
      await write('legacy.ts', 'export const existingBroken = ;\n'); await write('clean.ts', 'export const clean = 1;\n')
      const baseline = await captureCodeCheckBaseline(dir, ['legacy.ts', 'clean.ts']); expect(baseline.size).toBe(1)
      await write('legacy.ts', 'import type { Foo } from "./foo.js";\n\nexport const existingBroken = ;\n')
      expect(await runResultChecks({ workspaceRoot: dir, changedFiles: ['legacy.ts', 'clean.ts'], baselineFindings: baseline })).toEqual([])
      await write('legacy.ts', 'export function newlyBroken( {\nexport const existingBroken = ;\n')
      const fresh = await runResultChecks({ workspaceRoot: dir, changedFiles: ['legacy.ts'], baselineFindings: baseline })
      expect(fresh).toHaveLength(1); expect(fresh[0]?.code).toBe('syntax_error'); expect(baseline.has(findingFingerprint(dir, fresh[0]!))).toBe(false)
    }, 'xerxes-swe-checks-'))
})

describe('ApplyPatchTool and FileOutlineTool tracking in cascade and objectiveGuard', () => {
  test('extracts V4A and unified diff patch targets for ApplyPatchTool and treats FileOutlineTool as read-only', async () => {
    const v4aPatch = '*** Begin Patch\n*** Update File: src/alpha.ts\n@@\n-export const a = 1\n+export const a = 2\n*** Add File: src/beta.json\n+{"bad": }\n*** Update File: src/old.ts\n*** Move to: src/renamed.ts\n*** End Patch'
    expect(extractPatchTargetPaths(v4aPatch)).toEqual(['src/alpha.ts', 'src/beta.json', 'src/old.ts', 'src/renamed.ts'])
    expect(extractPatchTargetPaths('diff --git a/pkg/one.ts b/pkg/one.ts\n--- a/pkg/one.ts\n+++ b/pkg/one.ts\n@@ -1 +1 @@\n-export const one = 1\n+export const one = ;')).toEqual(['pkg/one.ts'])
    expect(MUTATING_TOOL_NAMES.has('ApplyPatchTool')).toBe(true); expect(READ_ONLY_INSPECTION_TOOL_NAMES.has('FileOutlineTool')).toBe(true); expect(isReadOnlyInspectionTool('FileOutlineTool')).toBe(true)
    expect(extractMutatedToolPaths('FileOutlineTool', { file_path: 'src/alpha.ts' })).toEqual([])
    expect(extractMutatedToolPaths('JSONProcessor', { operation: 'save', file_path: 'out/result.json', data: {} })).toEqual(['out/result.json'])
    expect(extractMutatedToolPaths('JSONProcessor', { operation: 'query', data: {}, query: 'a' })).toEqual([])
    expect(extractMutatedToolPaths('CSVProcessor', { operation: 'read', file_path: 'in.csv' })).toEqual([])
    expect(MUTATING_TOOL_NAMES.has('find_and_replace')).toBe(true)
    expect(extractMutatedToolPaths('find_and_replace', { file_path: 'src/alpha.ts', search: 'a', replace: 'b' })).toEqual(['src/alpha.ts'])
    await withTempWorkspace(async ({ dir, write }) => {
      await write('src/alpha.ts', 'export const a = 2;\n'); await write('src/beta.json', '{"bad": }\n'); await write('src/untouchedBroken.ts', 'export const untouched = ;\n')
      const state = createAgentState()
      state.toolExecutions.push(
        { toolCallId: 'outline-1', durationMs: 1, name: 'FileOutlineTool', inputs: { file_path: 'src/untouchedBroken.ts' }, permitted: true, result: 'symbols...' },
        { toolCallId: 'patch-1', durationMs: 2, name: 'ApplyPatchTool', inputs: { patch: v4aPatch }, permitted: true, result: 'Applied patch cleanly.' },
      )
      state.messages.push({ role: 'assistant', content: 'Updated files.' })
      expect((await turnResultFindings(state, 0, dir)).map(f => [f.path, f.code])).toEqual([['src/beta.json', 'syntax_error']])
    }, 'xerxes-swe-checks-')
  })

  test('a background test run finished through check_command counts as verification (argv-array command)', () =>
    withTempWorkspace(async ({ dir, write }) => {
      await write('src/ok.ts', 'export const ok = 1;\n')
      const state = createAgentState()
      state.toolExecutions.push(
        { toolCallId: 'w1', durationMs: 1, name: 'WriteFile', inputs: { file_path: 'src/ok.ts', content: 'export const ok = 1;\n' }, permitted: true, result: 'Wrote src/ok.ts' },
        { toolCallId: 'e1', durationMs: 1, name: 'exec_command', inputs: { cmd: 'bun', args: ['test', 'test/ok.test.ts'], run_in_background: true }, permitted: true, result: JSON.stringify({ procId: 'p1', running: true, command: ['bun', 'test', 'test/ok.test.ts'] }) },
        { toolCallId: 'c1', durationMs: 1, name: 'check_command', inputs: { proc_id: 'p1' }, permitted: true, result: JSON.stringify({ procId: 'p1', running: false, exitCode: 0, command: ['bun', 'test', 'test/ok.test.ts'], stdout: '1 pass', stderr: '' }) },
      )
      state.messages.push({ role: 'assistant', content: 'Validated.' })
      expect((await turnResultFindings(state, 0, dir)).map(f => f.code)).not.toContain('unverified_claim')
    }, 'xerxes-swe-checks-'))

  test('objectiveGuard requires post-edit verification after ApplyPatchTool and treats FileOutlineTool as read-only', () => {
    const inspect = (toolExecutions: NonNullable<NonNullable<Parameters<typeof inspectObjectiveResponse>[1]['evidence']>['toolExecutions']>) =>
      inspectObjectiveResponse('All tests pass.', { mode: 'objective', evidence: { toolExecutions } })
    const outline = { name: 'FileOutlineTool', inputs: { file_path: 'src/a.ts' }, permitted: true, result: 'outline' }
    expect(isReadOnlyObjectiveTool('FileOutlineTool')).toBe(true); expect(isReadOnlyObjectiveTool('ApplyPatchTool')).toBe(false)
    expect(inspect([PATCH_EXEC]).shouldContinue).toBe(true); expect(inspect([PATCH_EXEC, outline]).shouldContinue).toBe(true); expect(inspect([PATCH_EXEC, BUN_TEST_OK, outline]).shouldContinue).toBe(false)
    const bgRun = (exitCode: number) => inspect([
      PATCH_EXEC,
      { name: 'exec_command', inputs: { cmd: 'bun', args: ['test'], run_in_background: true }, permitted: true, result: JSON.stringify({ procId: 'p1', running: true, command: ['bun', 'test'] }) },
      { name: 'check_command', inputs: { proc_id: 'p1' }, permitted: true, result: JSON.stringify({ procId: 'p1', running: false, exitCode, command: ['bun', 'test'] }) },
    ])
    expect(bgRun(0).shouldContinue).toBe(false); expect(bgRun(1).shouldContinue).toBe(true)
    const afterPty = (chars: string) => inspect([BUN_TEST_OK, { name: 'pty_write', inputs: { session_id: 's1', chars }, permitted: true, result: 'ok' }])
    expect(afterPty("sed -i '' s/a/b/ src/a.ts\n").shouldContinue).toBe(true); expect(afterPty('').shouldContinue).toBe(false)
    for (const w of ['XlsxWriter', 'XlsxConvert', 'generate_image']) expect(inspect([BUN_TEST_OK, { name: w, inputs: { path: 'out.xlsx', output_path: 'out.xlsx' }, permitted: true, result: 'ok' }]).shouldContinue).toBe(true)
    const afterRun = (cmd: string, args: string[]) => inspect([PATCH_EXEC, { name: 'exec_command', inputs: { cmd, args }, permitted: true, result: JSON.stringify({ exitCode: 0 }) }])
    for (const [cmd, args] of [['rspec', []], ['phpunit', []], ['ctest', []], ['tox', []], ['nox', ['-s', 'tests']], ['swift', ['test']], ['mix', ['test']], ['go', ['vet', './...']], ['bundle', ['exec', 'rspec']]] as const) {
      expect(afterRun(cmd, [...args]).shouldContinue).toBe(false)
    }
    expect(afterRun('swift', ['build']).shouldContinue).toBe(true); expect(afterRun('bundle', ['install']).shouldContinue).toBe(true)
  })
})

describe('cascade workspace checkpoint & best-attempt rollback', () => {
  const PATCH_TOOL = td('ApplyPatchTool', 'Apply an atomic patch.', { patch: { type: 'string' } }, ['patch'])
  const WRITE_TOOL = td('WriteFile', 'Write a file.', { file_path: { type: 'string' }, content: { type: 'string' } }, ['file_path', 'content'])

  test('restores touched files to best prior attempt on regression without touching .git/index or pre-existing dirty user files', () =>
    withTempGitRepo(async ({ dir: ws, write }) => {
      await write('src/user-wip.ts', '// uncommitted user WIP with pre-existing syntax issue\nexport const wip = ;\n')
      await write('src/untouched-dirty.ts', 'export const dirtyBeforeTurn = "keep-me-exact";\n')
      const idxStat = await stat(join(ws, '.git/index')); const idxBytes = new Uint8Array(await readFile(join(ws, '.git/index')))
      const sessionId = 'cascade-rollback-session'; const mathAbs = join(ws, 'src/math.ts'); const ms = await stat(mathAbs)
      fileStateTracker.record(sessionId, mathAbs, await readFile(mathAbs, 'utf8'), { mtimeMs: ms.mtimeMs, partialView: false, size: ms.size })
      const requests: CompletionRequest[] = []; let stepNum = 0
      const llm: LlmClient = {
        async *stream(request): AsyncGenerator<LlmDelta> {
          requests.push(request); stepNum += 1
          if (stepNum === 1) { yield { toolCalls: [toolCall('WriteFile', { file_path: 'src/math.ts', content: 'export const add = (a: number, b: number): number => a + ;\n' })] }; return }
          if (stepNum === 2) { yield { content: 'Attempt 1 complete.' }; return }
          if (stepNum === 3) {
            yield { toolCalls: [
              toolCall('WriteFile', { file_path: 'src/math.ts', content: '<<<<<<< HEAD\nbad\n=======\nworse\n>>>>>>> main\n' }),
              toolCall('WriteFile', { file_path: 'src/helper.ts', content: 'export const factor = ;\n' }),
              toolCall('WriteFile', { file_path: 'src/extra.json', content: '{"broken": }\n' }),
            ] }; return
          }
          if (stepNum === 4) { yield { content: 'Attempt 2 complete.' }; return }
          if (stepNum === 5) {
            expect(await readFile(join(ws, 'src/math.ts'), 'utf8')).toBe('export const add = (a: number, b: number): number => a + ;\n')
            expect(await readFile(join(ws, 'src/helper.ts'), 'utf8')).toBe('export const factor = 2;\n')
            expect(await Bun.file(join(ws, 'src/extra.json')).exists()).toBe(false)
            yield { toolCalls: [toolCall('ApplyPatchTool', { patch: '*** Begin Patch\n*** Update File: src/math.ts\n@@\n-export const add = (a: number, b: number): number => a + ;\n+export const add = (a: number, b: number): number => a + b + 0;\n*** End Patch' })] }; return
          }
          yield { content: 'Fixed src/math.ts cleanly.' }
        },
      }
      const toolExecutor: ToolExecutor = {
        async execute(call) {
          if (call.function.name === 'WriteFile') {
            const target = join(ws, String(call.function.arguments['file_path'])); const content = String(call.function.arguments['content'])
            await writeFile(target, content); const s = await stat(target)
            fileStateTracker.record(sessionId, target, content, { mtimeMs: s.mtimeMs, partialView: false, size: s.size }); return 'written'
          }
          if (call.function.name === 'ApplyPatchTool') { await writeFile(join(ws, 'src/math.ts'), 'export const add = (a: number, b: number): number => a + b + 0;\n'); return 'patched' }
          return 'ok'
        },
      }
      const controller = new EscalationController({ config: parseEscalationConfig({ escalation: { mode: 'on', max_local_retries: 3, max_advisor_calls: 1 } }, {}), boundaryMode: 'off', touchesPrivate: false, advisorAvailable: false, alternateModelAvailable: false })
      const steps: CascadeStep[] = []
      for await (const _ of runCascadingTurn(
        { sessionId, model: 'bonsai-local', permissionMode: 'accept-all', state: createAgentState(), tools: [WRITE_TOOL, PATCH_TOOL], userMessage: 'Fix add in src/math.ts' },
        { llm, toolExecutor },
        {
          projectRoot: ws, rollbackOnRegression: true, onStep: s => steps.push(s),
          hooks: { checks: () => 'enforce', escalate: f => { const s = controller.next({ findings: f }); return s.action === 'accept' ? undefined : s.action === 'retry_local' ? { action: 'retry_local', level: 'info', message: 'retry', feedback: s.feedback } : { action: 'stop', level: 'warning', message: 'stop' } } },
        },
      )) { /* drain */ }
      expect(steps).toHaveLength(3); expect(steps[0]?.findings).toHaveLength(1); expect(steps[0]?.rollback).toBeUndefined(); expect(steps[1]?.findings).toHaveLength(3)
      expect(steps[1]?.rollback).toMatchObject({ restoredAttempt: 1, bestErrors: 1, lastErrors: 3, revertedPaths: ['src/extra.json', 'src/helper.ts', 'src/math.ts'] })
      expect(steps[1]?.feedback).toContain('[harness] Workspace restored to best prior attempt (had 1 error(s) vs 3 in last attempt; reverted src/extra.json, src/helper.ts, src/math.ts)')
      expect(steps[2]?.findings).toEqual([])
      expect(await readFile(join(ws, 'src/user-wip.ts'), 'utf8')).toBe('// uncommitted user WIP with pre-existing syntax issue\nexport const wip = ;\n')
      expect(await readFile(join(ws, 'src/untouched-dirty.ts'), 'utf8')).toBe('export const dirtyBeforeTurn = "keep-me-exact";\n')
      expect((await stat(join(ws, '.git/index'))).mtimeMs).toBe(idxStat.mtimeMs); expect(new Uint8Array(await readFile(join(ws, '.git/index')))).toEqual(idxBytes)
    }, { files: { 'src/math.ts': 'export const add = (a: number, b: number): number => a + b;\n', 'src/helper.ts': 'export const factor = 2;\n' }, commitMessage: 'initial', prefix: 'xerxes-swe-checks-' }))

  test('restores workspace and forwards rollback notice when escalating to advisor from a worse attempt, and respects rollbackOnRegression: false', () =>
    withTempDir(async ws => {
      const target = join(ws, 'app.ts'), second = join(ws, 'second.json')
      await writeFile(target, 'export const v = 1;\n')
      const checkpoints = new WorkspaceCheckpointManager(ws)
      await checkpoints.noteBeforeToolExecution('WriteFile', { file_path: 'app.ts' }); await writeFile(target, 'export const v = ;\n')
      expect(await checkpoints.recordAttemptAndMaybeRollback(await runResultChecks({ workspaceRoot: ws, changedFiles: ['app.ts'] }), { escalationAction: 'retry_local' })).toBeUndefined()
      await checkpoints.noteBeforeToolExecution('WriteFile', { file_path: 'second.json' }); await writeFile(second, '{"bad": }\n')
      const attempt2 = await runResultChecks({ workspaceRoot: ws, changedFiles: ['app.ts', 'second.json'] }); expect(attempt2).toHaveLength(2)
      const consulted: string[] = [], state = createAgentState()
      state.toolExecutions.push(
        { toolCallId: 'w1', durationMs: 1, name: 'WriteFile', inputs: { file_path: 'app.ts' }, permitted: true, result: 'ok' },
        { toolCallId: 'w2', durationMs: 1, name: 'WriteFile', inputs: { file_path: 'second.json' }, permitted: true, result: 'ok' },
      )
      const step = await cascadeStep(state, 0, ws, {
        checks: () => 'enforce', checkpoints, rollbackOnRegression: true,
        escalate: () => ({ action: 'ask_advisor', level: 'info', message: 'Consulting advisor', advisorRequest: { question: 'How to fix?', context: '2 check failures.' } }),
        consultAdvisor: async req => { consulted.push(req.context); return 'Restore valid initializer.' },
      }, new AbortController().signal)
      const notice = '[harness] Workspace restored to best prior attempt (had 1 error(s) vs 2 in last attempt; reverted second.json)'
      expect(step.rollback?.revertedPaths).toEqual(['second.json']); expect(await Bun.file(second).exists()).toBe(false)
      expect(consulted[0]).toContain(notice); expect(step.feedback).toContain(notice)
      await checkpoints.noteBeforeToolExecution('WriteFile', { file_path: 'second.json' }); await writeFile(second, '{"bad": }\n')
      expect(await checkpoints.recordAttemptAndMaybeRollback(attempt2, { escalationAction: 'retry_local', rollbackEnabled: false })).toBeUndefined()
      expect(await Bun.file(second).exists()).toBe(true)
    }, 'xerxes-swe-checks-'))
})

describe('SWE specialist agent YAMLs, system.md, and leanPrompt compatibility', () => {
  test('built-in agent profiles wire ApplyPatchTool and FileOutlineTool with SWE execution discipline', () => {
    const b = loadBuiltinAgentDefinitions()
    const [def, coder, researcher, reviewer, tester] = ['default', 'coder', 'researcher', 'reviewer', 'tester'].map(k => b.get(k)!)
    expect(def!.tools).toEqual(expect.arrayContaining(['ApplyPatchTool', 'FileOutlineTool']))
    expect(coder!.allowedTools).toEqual(expect.arrayContaining(['ApplyPatchTool', 'FileOutlineTool', 'XlsxReader', 'XlsxWriter', 'XlsxConvert']))
    for (const a of [researcher!, reviewer!, tester!]) expect(a.allowedTools).toContain('FileOutlineTool')
    for (const a of [researcher!, reviewer!]) expect(a.excludeTools).toContain('ApplyPatchTool')
    for (const prompt of [coder!.systemPrompt, def!.systemPrompt]) {
      for (const token of ['FileOutlineTool', 'GrepTool', 'LSP', 'ApplyPatchTool', 'FileEditTool', 'git diff']) expect(prompt).toContain(token)
      expect(prompt.toLowerCase()).toContain('reproduce')
    }
  })

  test('selectLeanTools supports includeSweTools while keeping default LEAN_CORE_TOOL_NAMES untouched', () => {
    expect(LEAN_SWE_TOOL_NAMES).toEqual(['ApplyPatchTool', 'FileOutlineTool'])
    expect(LEAN_CORE_TOOL_NAMES).not.toContain('ApplyPatchTool'); expect(LEAN_CORE_TOOL_NAMES).not.toContain('FileOutlineTool')
    const defs = [td('ReadFile', 'Read a file.'), td('ApplyPatchTool', 'Apply an atomic multi-file patch.', { patch: { type: 'string' } }), td('FileOutlineTool', 'Outline symbols in a source file.', { file_path: { type: 'string' } })]
    expect(selectLeanTools(defs).map(t => t.function.name)).toEqual(['ReadFile'])
    expect(selectLeanTools(defs, { includeSweTools: true }).map(t => t.function.name)).toEqual(['ReadFile', 'ApplyPatchTool', 'FileOutlineTool'])
    const prompt = buildLeanSystemPrompt({ cwd: '/work/repo', model: 'bonsai-8b', date: '2026-11-21', toolNames: ['ReadFile', 'FileOutlineTool', 'ApplyPatchTool'] })
    expect(prompt).toContain('FileOutlineTool'); expect(prompt).toContain('ApplyPatchTool')
  })
})
