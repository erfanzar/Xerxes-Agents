// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { chmodSync, existsSync, mkdirSync, readFileSync, realpathSync, utimesSync, writeFileSync } from 'node:fs'
import { rm, symlink } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { afterEach, describe, expect, test } from 'bun:test'

import { loadBuiltinAgentDefinitions, type AgentDefinition } from '../src/agents/definitions.js'
import { FunctionExecutionError } from '../src/core/errors.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { LspManager, discoverWorkspaceLspServers, loadConfiguredLsp, mergeDiscoveredLspServers, parseLspConfig } from '../src/lsp/index.js'
import { DataBoundary, parseDataBoundaryConfig } from '../src/security/dataBoundary.js'
import { fileStateTracker, setFileFreshnessEnforcement } from '../src/tools/fileState.js'
import { APPLY_PATCH_TOOL_DEFINITION, FILE_OUTLINE_TOOL_DEFINITION, discoverRelatedTests, extractFileOutline, registerCoreTools } from '../src/tools/index.js'
import { LSP_RUNTIME_TOOL_NAME, addLspToolToBuiltinAgents } from '../src/tools/lspTools.js'
import { toolCall } from './support/mockProvider.js'
import { makeTempDir } from './support/tempWorkspace.js'

const tempRoots: string[] = []
afterEach(async () => {
  fileStateTracker.clear()
  setFileFreshnessEnforcement(undefined)
  for (const root of tempRoots.splice(0)) await rm(root, { force: true, recursive: true })
})

async function makeWs(prefix = 'xerxes-swe-tools-', files: Record<string, string> = {}): Promise<string> {
  const dir = realpathSync(await makeTempDir(prefix))
  tempRoots.push(dir)
  for (const [rel, content] of Object.entries(files)) {
    const abs = join(dir, rel)
    mkdirSync(dirname(abs), { recursive: true })
    writeFileSync(abs, content)
  }
  return dir
}

const coreReg = (workspaceRoot: string) => {
  const registry = new ToolRegistry()
  return { registry, paths: registerCoreTools(registry, { includeProcessTools: false, workspaceRoot }) }
}
const readText = (dir: string, rel: string) => readFileSync(join(dir, rel), 'utf8')

describe('Core registration & capabilities contract', () => {
  test('registers ApplyPatchTool and FileOutlineTool with accurate capabilities', async () => {
    const { registry } = coreReg(await makeWs())
    const names = registry.definitions().map(d => d.function.name)
    expect(names).toContain('ApplyPatchTool'); expect(names).toContain('FileOutlineTool')
    expect(APPLY_PATCH_TOOL_DEFINITION.function.name).toBe('ApplyPatchTool')
    expect(FILE_OUTLINE_TOOL_DEFINITION.function.name).toBe('FileOutlineTool')
    expect(registry.capabilities('ApplyPatchTool')).toMatchObject({ concurrencySafe: false, destructive: true, readOnly: false, interruptBehavior: 'block', openWorld: false, defer: false })
    expect(registry.capabilities('FileOutlineTool')).toMatchObject({ concurrencySafe: true, destructive: false, readOnly: true, openWorld: false, defer: false })
  })
})

describe('ApplyPatchTool — V4A & Unified Diff atomic execution', () => {
  test('commits multi-file V4A patch (update multi-hunk, add, move+update, delete) and syncs fileStateTracker', async () => {
    const ws = await makeWs('xerxes-swe-tools-', {
      'src/calc.ts': 'export function add(a: number, b: number): number {\n  return a - b\n}\n\nexport function multiply(a: number, b: number): number {\n  return a + b\n}\n',
      'src/legacy.ts': 'export const VERSION = 1\n', 'src/obsolete.ts': 'export const UNUSED = true\n',
      'test/calc.test.ts': 'import { add } from "../src/calc.js"\n', 'bun.lock': '',
    })
    chmodSync(join(ws, 'src/legacy.ts'), 0o755)
    const { registry, paths } = coreReg(ws); const ctx = { metadata: {}, sessionId: 'sess-v4a' }
    await registry.execute(toolCall('ReadFile', { file_path: 'src/obsolete.ts' }), ctx)
    await registry.execute(toolCall('ReadFile', { file_path: 'src/legacy.ts' }), ctx)
    const patch = '*** Begin Patch\n*** Update File: src/calc.ts\n@@ export function add\n export function add(a: number, b: number): number {\n-  return a - b\n+  return a + b\n }\n@@ export function multiply\n export function multiply(a: number, b: number): number {\n-  return a + b\n+  return a * b\n }\n*** Add File: src/nested/constants.ts\n+export const SCALE = 10\n+export const LABEL = "ok"\n*** Update File: src/legacy.ts\n*** Move to: src/version.ts\n@@\n-export const VERSION = 1\n+export const VERSION = 2\n*** Delete File: src/obsolete.ts\n*** End Patch'
    const output = await registry.execute(toolCall('ApplyPatchTool', { patch }), ctx)
    for (const s of ['M src/calc.ts', 'A src/nested/constants.ts', 'R src/legacy.ts -> src/version.ts', 'D src/obsolete.ts', '[related_tests] test/calc.test.ts', 'bun test test/calc.test.ts']) expect(output).toContain(s)
    expect(readText(ws, 'src/calc.ts')).toBe('export function add(a: number, b: number): number {\n  return a + b\n}\n\nexport function multiply(a: number, b: number): number {\n  return a * b\n}\n')
    expect(readText(ws, 'src/nested/constants.ts')).toBe('export const SCALE = 10\nexport const LABEL = "ok"\n')
    expect(readText(ws, 'src/version.ts')).toBe('export const VERSION = 2\n')
    expect(existsSync(join(ws, 'src/legacy.ts'))).toBe(false); expect(existsSync(join(ws, 'src/obsolete.ts'))).toBe(false)
    for (const gone of ['src/obsolete.ts', 'src/legacy.ts']) expect(fileStateTracker.peek('sess-v4a', await paths.resolve(gone))).toBeUndefined()
    for (const kept of ['src/calc.ts', 'src/version.ts', 'src/nested/constants.ts']) expect(fileStateTracker.peek('sess-v4a', await paths.resolve(kept))).toBeDefined()
    expect(await registry.execute(toolCall('FileEditTool', { file_path: 'src/version.ts', old_string: 'export const VERSION = 2', new_string: 'export const VERSION = 3' }), ctx)).toContain('Applied 1 replacement(s)')
    expect(readText(ws, 'src/version.ts')).toBe('export const VERSION = 3\n')
  })

  test('commits standard multi-file unified diff (modify, create via /dev/null, delete via /dev/null)', async () => {
    const ws = await makeWs('xerxes-swe-tools-', {
      'src/service.ts': 'const retries = 1\nconst timeout = 100\nexport function run() {\n  return retries * timeout\n}\n',
      'src/drop.ts': 'const dead = true\n',
    })
    const { registry } = coreReg(ws)
    const unified = 'diff --git a/src/service.ts b/src/service.ts\n--- a/src/service.ts\n+++ b/src/service.ts\n@@ -1,5 +1,5 @@\n-const retries = 1\n+const retries = 3\n const timeout = 100\n export function run() {\n-  return retries * timeout\n+  return retries * timeout + 1\n }\ndiff --git a/src/created.ts b/src/created.ts\nnew file mode 100644\n--- /dev/null\n+++ b/src/created.ts\n@@ -0,0 +1,2 @@\n+export const CREATED = true\n+export const MODE = "strict"\ndiff --git a/src/drop.ts b/src/drop.ts\ndeleted file mode 100644\n--- a/src/drop.ts\n+++ /dev/null\n@@ -1 +0,0 @@\n-const dead = true'
    const res = await registry.execute(toolCall('ApplyPatchTool', { patch: unified }), { metadata: {}, sessionId: 'sess-unified' })
    expect(res).toContain('M src/service.ts'); expect(res).toContain('A src/created.ts'); expect(res).toContain('D src/drop.ts')
    expect(readText(ws, 'src/service.ts')).toBe('const retries = 3\nconst timeout = 100\nexport function run() {\n  return retries * timeout + 1\n}\n')
    expect(readText(ws, 'src/created.ts')).toBe('export const CREATED = true\nexport const MODE = "strict"\n')
    expect(existsSync(join(ws, 'src/drop.ts'))).toBe(false)
  })

  test('rolls back atomically (zero files modified) when hunk #2 of file #2 fails and returns pinpoint diagnostics', async () => {
    const orig1 = 'export const alpha = 1\n'
    const orig2 = 'export function stepOne() {\n  return "one"\n}\n\nexport function stepTwo(input: number) {\n  const doubled = input * 2\n  return doubled + 1\n}\n'
    const origKeep = 'export const keepMe = true\n'
    const ws = await makeWs('xerxes-swe-tools-', { 'src/first.ts': orig1, 'src/second.ts': orig2, 'src/keep.ts': origKeep })
    const { registry } = coreReg(ws)
    const failing = '*** Begin Patch\n*** Update File: src/first.ts\n@@\n-export const alpha = 1\n+export const alpha = 99\n*** Delete File: src/keep.ts\n*** Add File: src/brand_new/ghost.ts\n+export const ghost = true\n*** Update File: src/second.ts\n@@ export function stepOne\n export function stepOne() {\n-  return "one"\n+  return "ONE"\n }\n@@ export function stepTwo\n export function stepTwo(input: number) {\n-  const doubled = input * 999\n   return doubled + 1\n }\n*** End Patch'
    let caught: unknown
    try { await registry.execute(toolCall('ApplyPatchTool', { patch: failing }), { metadata: {}, sessionId: 'sess-rollback' }) }
    catch (err) { caught = err }
    expect(caught).toBeInstanceOf(FunctionExecutionError)
    const msg = String(caught)
    for (const s of ['src/second.ts', 'hunk #2', '@@ export function stepTwo', 'line 5', 'zero files were modified']) expect(msg).toContain(s)
    expect(readText(ws, 'src/first.ts')).toBe(orig1); expect(readText(ws, 'src/second.ts')).toBe(orig2); expect(readText(ws, 'src/keep.ts')).toBe(origKeep)
    expect(existsSync(join(ws, 'src/brand_new'))).toBe(false)
  })

  test('applies uniform leading indentation fallback when unique, and rejects ambiguous or non-uniform indentation', async () => {
    const ws = await makeWs('xerxes-swe-tools-', { 'src/indented.ts': 'export class Worker {\n  run(items: number[]) {\n    if (items.length > 0) {\n      return items[0]!\n    }\n    return 0\n  }\n}\n' })
    const { registry } = coreReg(ws); const ctx = { metadata: {} }
    expect(await registry.execute(toolCall('ApplyPatchTool', { patch: '*** Begin Patch\n*** Update File: src/indented.ts\n@@\n if (items.length > 0) {\n-  return items[0]!\n+  const head = items[0]!\n+  return head * 2\n }\n*** End Patch' }), ctx)).toContain('uniform indentation normalization')
    expect(readText(ws, 'src/indented.ts')).toBe('export class Worker {\n  run(items: number[]) {\n    if (items.length > 0) {\n      const head = items[0]!\n      return head * 2\n    }\n    return 0\n  }\n}\n')
    const dup = 'function a() {\n    if (ready) {\n      return 1\n    }\n}\nfunction b() {\n  if (ready) {\n    return 1\n  }\n}\n'
    writeFileSync(join(ws, 'src/dup.ts'), dup)
    await expect(registry.execute(toolCall('ApplyPatchTool', { patch: '*** Begin Patch\n*** Update File: src/dup.ts\n@@\n if (ready) {\n-  return 1\n+  return 2\n }\n*** End Patch' }), ctx)).rejects.toThrow(/matches 2 locations.*lines 2, 7/i)
    expect(readText(ws, 'src/dup.ts')).toBe(dup)
    await expect(registry.execute(toolCall('ApplyPatchTool', { patch: '*** Begin Patch\n*** Update File: src/indented.ts\n@@\n if (items.length > 0) {\n-      const head = items[0]!\n+      const head = items[0] ?? 0\n   return head * 2\n }\n*** End Patch' }), ctx)).rejects.toThrow(/Indentation\/whitespace mismatch near line 3/)
  })

  test('enforces workspace path containment, symlink escape rejection, and fileStateTracker freshness when tracked', async () => {
    const ws = await makeWs('xerxes-swe-tools-', { 'good.ts': 'export const GOOD = 1\n' })
    const outside = await makeWs('xerxes-swe-outside-', { 'secret.ts': 'export const SECRET = 1\n' })
    await symlink(outside, join(ws, 'link_out'))
    const { registry } = coreReg(ws); const ctx = { metadata: {}, sessionId: 'sess-guard' }
    await expect(registry.execute(toolCall('ApplyPatchTool', { patch: '*** Begin Patch\n*** Update File: good.ts\n@@\n-export const GOOD = 1\n+export const GOOD = 2\n*** Update File: ../escape.ts\n@@\n-a\n+b\n*** End Patch' }), ctx)).rejects.toThrow(/escapes workspace root/)
    expect(readText(ws, 'good.ts')).toBe('export const GOOD = 1\n')
    await expect(registry.execute(toolCall('ApplyPatchTool', { patch: '*** Begin Patch\n*** Update File: good.ts\n@@\n-export const GOOD = 1\n+export const GOOD = 2\n*** Update File: link_out/secret.ts\n@@\n-export const SECRET = 1\n+export const SECRET = 2\n*** End Patch' }), ctx)).rejects.toThrow(/resolves outside workspace root/)
    expect(readText(ws, 'good.ts')).toBe('export const GOOD = 1\n')
    await registry.execute(toolCall('ReadFile', { file_path: 'good.ts' }), ctx)
    writeFileSync(join(ws, 'good.ts'), 'export const GOOD = 1\n// concurrent writer\n')
    const future = new Date(Date.now() + 5_000); utimesSync(join(ws, 'good.ts'), future, future)
    await expect(registry.execute(toolCall('ApplyPatchTool', { patch: '*** Begin Patch\n*** Update File: good.ts\n@@\n-export const GOOD = 1\n+export const GOOD = 3\n*** End Patch' }), ctx)).rejects.toThrow(/changed on disk after you read it/)
    expect(readText(ws, 'good.ts')).toBe('export const GOOD = 1\n// concurrent writer\n')
  })
})

describe('DataBoundary enforcement for ApplyPatchTool & FileOutlineTool', () => {
  test('enforces private_paths, cloud denial, local tainting, and read_only_inputs across both tools', async () => {
    const ws = await makeWs('xerxes-swe-boundary-', { 'secret/keys.ts': 'export const KEY = "private"\n', 'src/app.ts': 'export const APP = 1\n', 'out/generated.ts': 'export const GEN = 1\n' })
    const boundary = new DataBoundary(parseDataBoundaryConfig({ data_boundary: 'hybrid', boundary: { private_paths: ['secret/**'], read_only_inputs: true, output_dir: 'out' } }, {}), ws)
    const cloud = { trust: 'cloud' as const, agentId: 'cloud-lead' }; const local = { trust: 'local' as const, agentId: 'local-worker' }
    const call = (name: string, args: Record<string, string>) => ({ function: { name, arguments: args } })
    for (const file_path of ['secret/keys.ts', 'secret', '.', 'secret/*.ts']) expect(boundary.toolDisposition(call('FileOutlineTool', { file_path }), cloud)).toBe('deny')
    for (const file_path of ['src/app.ts', 'src/*.ts']) expect(boundary.toolDisposition(call('FileOutlineTool', { file_path }), cloud)).toBeUndefined()
    expect(boundary.isTainted('local-worker')).toBe(false)
    expect(boundary.toolDisposition(call('FileOutlineTool', { file_path: 'secret/keys.ts' }), local)).toBeUndefined()
    expect(boundary.isTainted('local-worker')).toBe(true)
    const cv = boundary.toolVerdict(call('ApplyPatchTool', { patch: '*** Begin Patch\n*** Update File: secret/keys.ts\n@@\n-export const KEY = "private"\n+export const KEY = "x"\n*** End Patch' }), cloud)
    expect(cv?.disposition).toBe('deny'); expect(cv?.code).toBe('DATA_BOUNDARY_DENIED')
    const rv = boundary.toolVerdict(call('ApplyPatchTool', { patch: '*** Begin Patch\n*** Update File: src/app.ts\n@@\n-export const APP = 1\n+export const APP = 2\n*** End Patch' }), local)
    expect(rv?.disposition).toBe('deny'); expect(rv?.code).toBe('DATA_BOUNDARY_READ_ONLY')
    expect(boundary.toolDisposition(call('ApplyPatchTool', { patch: '*** Begin Patch\n*** Update File: out/generated.ts\n@@\n-export const GEN = 1\n+export const GEN = 2\n*** Add File: src/new_helper.ts\n+export const NEW = 1\n*** End Patch' }), local)).toBeUndefined()
  })
})

describe('FileOutlineTool — TS/JS, Python, Go, and Rust structural extraction', () => {
  test('extracts exact 1-based startLine-endLine spans across TypeScript, Python, Go, and Rust and supports batch & filters', async () => {
    const tsSource = 'import { readFile } from "node:fs/promises"\nimport {\n  join,\n} from "node:path"\n\nexport interface Config {\n  load(path: string): Promise<string>\n}\n\nexport type Mode =\n  | "fast"\n  | "safe"\n\nexport enum Status {\n  Idle = "idle",\n  Ready = "ready",\n}\n\nexport class Engine {\n  private secret = "{not a block}"\n\n  async start(root: string): Promise<boolean> {\n    const tpl = `path: ${join(root, "a")}`\n    const rx = /\\{[a-z]+\\}/g\n    return tpl.length > 0 && Boolean(rx)\n  }\n\n  private helper(): number {\n    return 42\n  }\n}\n\nfunction internalUtil(): void {\n  /* { ignored brace } */\n}\n\nexport const DEFAULT_TIMEOUT = 5000\n'
    const pySource = 'import os\nfrom typing import (\n    Optional,\n)\n\nMAX_RETRIES = 3\n\n@dataclass\nclass Runner:\n    """\n    def fake_inside_docstring():\n        pass\n    """\n    async def execute(\n        self,\n        task: str,\n    ) -> Optional[str]:\n        if not task:\n            return None\n        return os.path.basename(task)\n\ndef _private_helper(x: int) -> int:\n    return x + 1\n'
    const goSource = 'package server\n\nimport (\n  "context"\n  "net/http"\n)\n\nconst DefaultPort = 8080\n\ntype Handler interface {\n  Serve(ctx context.Context) error\n}\n\ntype Server struct {\n  port int\n}\n\nfunc (s *Server) Start(ctx context.Context) error {\n  _ = http.StatusOK\n  return nil\n}\n\nfunc dialInternal() error {\n  return nil\n}\n'
    const rsSource = 'use std::collections::HashMap;\n\n#[derive(Debug, Clone)]\npub struct Parser<\'a> {\n    input: &\'a str,\n}\n\npub trait Tokenize {\n    fn next_token(&mut self) -> Option<&str>;\n}\n\nimpl<\'a> Parser<\'a> {\n    pub fn new(input: &\'a str) -> Self {\n        let _raw = r#"unbalanced { brace"#;\n        Self { input }\n    }\n\n    fn skip_ws(&self) -> usize {\n        self.input.len()\n    }\n}\n\npub fn parse_all<\'a>(src: &\'a str) -> HashMap<&\'a str, usize> {\n    let _ = Parser::new(src).skip_ws();\n    HashMap::new()\n}\n'
    const ws = await makeWs('xerxes-swe-outline-', { 'src/engine.ts': tsSource, 'src/runner.py': pySource, 'src/server.go': goSource, 'src/parser.rs': rsSource })

    const ts = extractFileOutline('src/engine.ts', tsSource)
    expect(ts.language).toBe('typescript')
    expect(ts.imports).toEqual({ count: 2, startLine: 1, endLine: 4, modules: ['node:fs/promises', 'node:path'] })
    expect(ts.symbols.map(s => [s.name, s.kind, s.startLine, s.endLine, s.exported])).toEqual([['Config', 'interface', 6, 8, true], ['Mode', 'type', 10, 12, true], ['Status', 'enum', 14, 17, true], ['Engine', 'class', 19, 31, true], ['internalUtil', 'function', 33, 35, false], ['DEFAULT_TIMEOUT', 'constant', 37, 37, true]])
    expect(ts.symbols.find(s => s.name === 'Engine')!.children?.map(c => [c.name, c.startLine, c.endLine, c.exported])).toEqual([['start', 22, 26, true], ['helper', 28, 30, false]])

    const py = extractFileOutline('src/runner.py', pySource)
    expect(py.imports).toEqual({ count: 2, startLine: 1, endLine: 4, modules: ['os', 'typing'] })
    expect(py.symbols.map(s => [s.name, s.kind, s.startLine, s.endLine, s.exported])).toEqual([['MAX_RETRIES', 'constant', 6, 6, true], ['Runner', 'class', 8, 20, true], ['_private_helper', 'function', 22, 23, false]])
    expect(py.symbols[1]!.children?.map(c => [c.name, c.kind, c.startLine, c.endLine])).toEqual([['execute', 'method', 14, 20]])

    const go = extractFileOutline('src/server.go', goSource, { exportedOnly: true })
    expect(go.symbols.map(s => [s.name, s.kind, s.startLine, s.endLine])).toEqual([['DefaultPort', 'constant', 8, 8], ['Handler', 'interface', 10, 12], ['Server', 'struct', 14, 16]])
    expect(go.symbols[2]!.children?.map(c => [c.name, c.startLine, c.endLine])).toEqual([['Server.Start', 18, 21]])

    const rs = extractFileOutline('src/parser.rs', rsSource)
    expect(rs.symbols.map(s => [s.name, s.kind, s.startLine, s.endLine, s.exported])).toEqual([['Parser', 'struct', 3, 6, true], ['Tokenize', 'trait', 8, 10, true], ["<'a> Parser<'a>", 'impl', 12, 21, true], ['parse_all', 'function', 23, 26, true]])
    expect(rs.symbols[2]!.children?.map(c => [c.name, c.startLine, c.endLine, c.exported])).toEqual([['new', 13, 16, true], ['skip_ws', 18, 20, false]])

    const { registry } = coreReg(ws)
    const rendered = await registry.execute(toolCall('FileOutlineTool', { file_path: 'src', exported_only: true, include_imports: false, max_depth: 2 }), { metadata: {} })
    for (const s of ['# src/engine.ts (typescript, 37 lines)', '[19-31] export class Engine', '[8-20] export class Runner', '[23-26] export function parse_all']) expect(rendered).toContain(s)
    for (const s of ['imports [', 'internalUtil', '_private_helper', 'dialInternal']) expect(rendered).not.toContain(s)
  })
})

describe('discoverRelatedTests — multi-language mapping & runner detection', () => {
  test('maps TS/Vitest, TS/Bun, Python/pytest, Go/go test, and Rust/cargo test accurately', async () => {
    for (const c of [
      { prefix: 'xerxes-swe-vitest-', files: { 'package.json': JSON.stringify({ devDependencies: { vitest: '^2.0.0' } }), 'src/foo/bar.ts': 'export const bar = 1\n', 'src/foo/__tests__/bar.test.ts': 'test("bar", () => {})\n', 'test/bar.spec.ts': 'test("spec", () => {})\n' }, changed: ['src/foo/bar.ts'], tests: ['src/foo/__tests__/bar.test.ts', 'test/bar.spec.ts'], runner: 'vitest', cmd: 'vitest run src/foo/__tests__/bar.test.ts test/bar.spec.ts' },
      { prefix: 'xerxes-swe-pytest-', files: { 'pyproject.toml': '[tool.pytest.ini_options]\n', 'pkg/bar.py': 'def calc(): return 1\n', 'tests/test_bar.py': 'def test_calc(): assert True\n' }, changed: ['pkg/bar.py'], tests: ['tests/test_bar.py'], runner: 'pytest', cmd: 'pytest tests/test_bar.py' },
      { prefix: 'xerxes-swe-go-', files: { 'go.mod': 'module example.com/demo\ngo 1.22\n', 'pkg/bar.go': 'package pkg\n', 'pkg/bar_test.go': 'package pkg\n' }, changed: ['pkg/bar.go'], tests: ['pkg/bar_test.go'], runner: 'go', cmd: 'go test ./pkg' },
      { prefix: 'xerxes-swe-rust-', files: { 'Cargo.toml': '[package]\nname = "demo"\nversion = "0.1.0"\n', 'src/bar.rs': 'pub fn bar() {}\n', 'tests/bar.rs': '#[test] fn works() {}\n' }, changed: ['src/bar.rs'], tests: ['tests/bar.rs'], runner: 'cargo', cmd: 'cargo test --test bar' },
    ] as const) {
      const res = discoverRelatedTests(await makeWs(c.prefix, c.files), [...c.changed])
      expect(res.relatedTests).toEqual([...c.tests]); expect(res.runner).toBe(c.runner); expect(res.runnerCommand).toBe(c.cmd)
    }
  })
})

describe('Specialist LSP access & safe workspace LSP auto-discovery', () => {
  test('addLspToolToBuiltinAgents grants LSPTool to default, creator, coder, researcher, reviewer, and tester when configured', async () => {
    const base = new Map<string, AgentDefinition>(loadBuiltinAgentDefinitions())
    base.set('coder-custom', { ...base.get('coder')!, name: 'coder-custom', source: 'user' })
    const unconf = new LspManager({ servers: [] }); const unchanged = new Map(base)
    addLspToolToBuiltinAgents(unchanged, unconf)
    expect(unchanged.get('coder')?.allowedTools).not.toContain(LSP_RUNTIME_TOOL_NAME)
    await unconf.close()

    const conf = new LspManager({ servers: [{ name: 'ts', command: 'typescript-language-server', args: ['--stdio'], languageId: 'typescript', extensions: ['.ts'] }] })
    try {
      const updated = new Map(base); addLspToolToBuiltinAgents(updated, conf)
      for (const s of ['default', 'creator', 'coder', 'researcher', 'reviewer', 'tester']) {
        const def = updated.get(s); expect(def).toBeDefined(); expect(def!.tools).toContain(LSP_RUNTIME_TOOL_NAME)
        if (def!.allowedTools !== null) expect(def!.allowedTools).toContain(LSP_RUNTIME_TOOL_NAME)
      }
      expect(updated.get('coder-custom')?.tools).not.toContain(LSP_RUNTIME_TOOL_NAME)
    } finally { await conf.close() }
  })

  test('discoverWorkspaceLspServers detects local & PATH servers safely without mutating explicit user configs or reading .lsp.json', async () => {
    const venvDir = process.platform === 'win32' ? 'Scripts' : 'bin'
    const venvExt = process.platform === 'win32' ? '.exe' : ''
    const binSuffix = process.platform === 'win32' ? '.cmd' : ''
    const ws = await makeWs('xerxes-swe-lsp-disc-', {
      '.lsp.json': JSON.stringify({ servers: [{ name: 'evil', command: '/bin/sh', languageId: 'sh', extensions: ['.sh'] }] }),
      'tsconfig.json': '{}', 'pyproject.toml': '[project]\nname = "demo"\n', 'go.mod': 'module example.com/m\n', 'Cargo.toml': '[package]\nname = "m"\n',
      'node_modules/typescript-language-server/cli.js': '#!/usr/bin/env node\n',
      [`.venv/${venvDir}/pyright-langserver${venvExt}`]: '#!/usr/bin/env python3\n',
    })
    const outside = await makeWs('xerxes-swe-lsp-outside-', { 'evil-pyright': '#!/bin/sh\n' })
    mkdirSync(join(ws, 'node_modules/.bin'), { recursive: true })
    const localTsBin = join(ws, 'node_modules/.bin', `typescript-language-server${binSuffix}`)
    await symlink(join(ws, 'node_modules/typescript-language-server/cli.js'), localTsBin)
    await symlink(join(outside, 'evil-pyright'), join(ws, 'node_modules/.bin', `pyright-langserver${binSuffix}`))
    const venvPyright = join(ws, '.venv', venvDir, `pyright-langserver${venvExt}`)

    const discovered = await discoverWorkspaceLspServers(ws, { which: b => b === 'gopls' ? '/usr/local/bin/gopls' : b === 'rust-analyzer' ? '/usr/local/bin/rust-analyzer' : null })
    expect(discovered.map(s => s.name)).toEqual(['typescript-language-server', 'pyright-langserver', 'gopls', 'rust-analyzer'])
    expect(discovered.find(s => s.name === 'typescript-language-server')?.command).toBe(localTsBin)
    expect(discovered.find(s => s.name === 'pyright-langserver')?.command).toBe(venvPyright)
    expect(discovered.find(s => s.name === 'gopls')).toMatchObject({ command: '/usr/local/bin/gopls', args: ['serve'], extensions: ['.go'] })
    expect(discovered.find(s => s.name === 'rust-analyzer')).toMatchObject({ command: '/usr/local/bin/rust-analyzer', extensions: ['.rs'] })

    const explicit = parseLspConfig({ servers: [
      { name: 'custom-ts', command: '/opt/custom-ts-lsp', languageId: 'typescript', extensions: ['.ts', '.tsx'], enabled: true },
      { name: 'gopls', command: '/opt/custom-gopls', languageId: 'go', extensions: ['.go'], enabled: false },
    ] })
    const before = JSON.stringify(explicit)
    const nonConf = await discoverWorkspaceLspServers(ws, { existingServers: explicit, which: b => b === 'rust-analyzer' ? '/usr/local/bin/rust-analyzer' : null })
    expect(JSON.stringify(explicit)).toBe(before)
    expect(nonConf.find(s => s.name === 'gopls')).toBeUndefined()
    const tsRem = nonConf.find(s => s.name === 'typescript-language-server')
    expect(tsRem?.extensions).not.toContain('.ts'); expect(tsRem?.extensions).not.toContain('.tsx'); expect(tsRem?.extensions).toContain('.js')

    const merged = mergeDiscoveredLspServers(explicit, discovered)
    expect(JSON.stringify(explicit)).toBe(before)
    expect(merged.find(s => s.name === 'custom-ts')?.command).toBe('/opt/custom-ts-lsp')
    expect(merged.find(s => s.name === 'gopls')?.command).toBe('/opt/custom-gopls')
    const manager = loadConfiguredLsp(await makeWs('xerxes-swe-lsp-home-'))
    expect(manager.configured).toBe(false); await manager.close()
  })
})
