// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, readdir, readFile, symlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { lintDiscoveredHarness, lintHarness, renderLintReport } from '../src/extensions/harnessLint.js'
import { SkillRegistry, parseSkillMarkdown } from '../src/extensions/skills.js'
import { SkillBundleStore, registerAgentMetaTools, skillManageTool } from '../src/tools/agentMetaTools.js'
import { withInMemoryDaemon } from './support/daemonHarness.js'
import { toolCall } from './support/mockProvider.js'
import { withTempDir } from './support/tempWorkspace.js'

const md = (name = 'lint-fixture', body = 'Review the changes.', fields = 'description: Review changes') => `---\nname: ${name}\n${fields}\n---\n${body}`
const doc = (content = md(), path = '/virtual/lint-fixture/SKILL.md', bundleFiles: readonly string[] = []) => ({ content, path, bundleFiles })

test('a healthy skill has no findings and a useful clean report', () => {
  expect(lintHarness([doc()])).toEqual([])
  expect(renderLintReport([])).toBe('Harness lint: no problems found.')
})

test('missing and empty descriptions warn without making a skill fail', () => {
  for (const fields of ['', 'description:', 'description: "   "']) {
    const findings = lintHarness([doc(md('lint-fixture', 'Review changes.', fields))])
    expect(findings).toEqual([expect.objectContaining({ code: 'description-missing', severity: 'warn' })])
    expect(findings[0]?.message).toContain('discoverable')
  }
})

test('built-in slash names and aliases fail', () => {
  for (const name of ['help', 'skills', 'quit']) {
    expect(lintHarness([doc(md(name), `/virtual/${name}/SKILL.md`)])).toContainEqual(expect.objectContaining({ code: 'builtin-command-conflict', severity: 'fail' }))
  }
})

test('all strict per-skill diagnoses are retained along with cross-skill failures', () => {
  const findings = lintHarness([doc(md('help', 'bun scripts/missing.ts', 'description: Fine\nunknown_key: value'))])
  expect(findings.map(i => i.code)).toEqual(expect.arrayContaining(['name-directory-mismatch', 'frontmatter-unknown-key', 'builtin-command-conflict', 'script-missing']))
})

test('bundle scripts/ invocations must ship each file, including quoted and dot-relative paths', () => {
  const content = md('lint-fixture', '```sh\nbun scripts/check.ts\nbash ./scripts/check.sh\nbun "scripts/path with spaces.ts"\nbun "./helpers/check.ts"\n./bin/check\nbash helpers/check\n```')
  expect(lintHarness([doc(content)]).filter(i => i.code === 'script-missing').map(i => i.message)).toEqual([
    expect.stringContaining('scripts/check.ts'), expect.stringContaining('./scripts/check.sh'), expect.stringContaining('scripts/path with spaces.ts'),
  ])
  expect(lintHarness([doc(content, undefined, ['scripts/check.ts', 'scripts/check.sh', 'scripts/path with spaces.ts'])])).toEqual([])
})

test('an installed skill with no scripts/ folder gets a warning, not a failure, for a project script path', () => withTempDir(async root => {
  const p = join(root, 'lint-fixture/SKILL.md')
  await mkdir(join(root, 'lint-fixture'), { recursive: true })
  await writeFile(p, md('lint-fixture', 'python scripts/export_onnx_model.py'))
  const findings = await lintDiscoveredHarness([parseSkillMarkdown(await readFile(p, 'utf8'), p)])
  expect(findings.filter(i => i.code === 'script-missing')).toEqual([expect.objectContaining({ severity: 'warn', message: expect.stringContaining("user's project") })])
}))

test('ordinary project commands are not required bundle scripts; only scripts/ paths are', () => {
  const content = md('lint-fixture', '```sh\npython manage.py migrate\nbun run build.ts\nnode_modules/.bin/tsc --noEmit\npython convert_hf_to_gguf.py model/\nbun https://example.test/scripts/remote.ts\nbash /tmp/script.sh\n```')
  expect(lintHarness([doc(content)])).toEqual([])
  expect(lintHarness([doc(md('lint-fixture', 'Run `bun scripts/helper.ts`.'))])).toEqual([expect.objectContaining({ code: 'script-missing', message: expect.stringContaining('scripts/helper.ts') })])
})

test('uninvoked prose and output filenames are not mistaken for required bundled scripts', () => {
  expect(lintHarness([doc(md('lint-fixture', 'Write `output/report.ts` and run `bun --version`. Read references/guide.md.'))])).toEqual([])
})

test('writing, mentioning, or printing a script path is not an invocation', () => {
  expect(lintHarness([doc(md('lint-fixture', 'Write `scripts/generated.ts` later. The helper `./scripts/generated.sh` is an output.\n```sh\necho scripts/check.ts\ncat ./scripts/generated.ts\n```'))])).toEqual([])
})

test('script references escaping the bundle are failures even if a supplied path claims to ship them', () => {
  expect(lintHarness([doc(md('lint-fixture', 'Run `bun scripts/../../outside.ts`.'), undefined, ['../outside.ts'])])).toContainEqual(expect.objectContaining({ code: 'script-escapes-root', severity: 'fail' }))
})

test('unknown agent tools warn only with an explicit known-tool set, respecting wildcard declarations', () => {
  const agents = [{ path: '/virtual/reviewer.yaml', tools: ['ReadFile', 'typo', 'plugin_*'], allowed_tools: ['typo2', '*'], allowedTools: ['ReadFile'] }]
  expect(lintHarness([], { agents })).toEqual([])
  expect(lintHarness([], { agents, knownToolNames: new Set(['ReadFile', 'plugin_greeting']) })).toEqual([
    expect.objectContaining({ code: 'agent-tool-unknown', severity: 'warn', message: expect.stringContaining('typo') }),
    expect.objectContaining({ code: 'agent-tool-unknown', severity: 'warn', message: expect.stringContaining('typo2') }),
  ])
  expect(lintHarness([], { agents: [{ path: 'agent.yaml', tools: ['ReadFile'] }], knownToolNames: new Set() })).toHaveLength(1)
})

test('duplicate names across roots warn for every distinct source, not repeated paths', () => {
  const [first, second] = [doc(md(), '/one/lint-fixture/SKILL.md'), doc(md(), '/two/lint-fixture/SKILL.md')]
  const findings = lintHarness([first, second, first])
  expect(findings).toHaveLength(2)
  expect(findings.every(i => i.code === 'skill-name-duplicate' && i.severity === 'warn')).toBeTrue()
  expect(findings.map(i => i.path)).toEqual([first.path, second.path])
})

test('one user copy over one bundled skill is a single info note on the copy; other duplicates still warn', () => {
  const [bundled, home, project] = ['/app/skills/lint-fixture/SKILL.md', '/opt/u/.xerxes/skills/lint-fixture/SKILL.md', '/repo/.xerxes/skills/lint-fixture/SKILL.md'].map(p => doc(md(), p))
  const override = lintHarness([home!, bundled!], { bundledRoot: '/app/skills' })
  expect(override).toEqual([expect.objectContaining({ code: 'skill-overrides-bundled', severity: 'info', path: home!.path })])
  expect(override[0]!.message).toContain(bundled!.path)
  expect(renderLintReport(override)).toStartWith('Harness lint: 0 failure(s), 0 warning(s), 1 note(s).')
  const clash = lintHarness([home!, project!, bundled!], { bundledRoot: '/app/skills' })
  expect(clash).toHaveLength(3)
  expect(clash.every(i => i.code === 'skill-name-duplicate' && i.severity === 'warn')).toBeTrue()
})

test('the complete report groups paths and includes every code, message and fix hint without truncation', () => {
  const findings = lintHarness([doc(md('help', 'bun scripts/missing.ts', 'description:\nunknown_key: bad')), doc(md('help'), '/second/help/SKILL.md')])
  const report = renderLintReport(findings)
  for (const f of findings) { expect(report).toContain(f.code); expect(report).toContain(f.message); expect(report).toContain(f.fixHint) }
  expect(report.split('/virtual/lint-fixture/SKILL.md\n')).toHaveLength(2)
  const longHint = 'Keep the complete hint. '.repeat(10_000)
  expect(renderLintReport([{ code: 'long', severity: 'warn', path: 'long.md', message: longHint, fixHint: longHint }])).toContain(longHint)
})

test('disk lint reports unreadable skills and catches missing resources and symlinked scripts without executing them', () => withTempDir(async root => {
  const p = join(root, 'lint-fixture/SKILL.md')
  await mkdir(join(root, 'lint-fixture/scripts'), { recursive: true })
  await writeFile(p, md('lint-fixture', 'bun scripts/missing.ts\nbun scripts/link.ts'))
  await writeFile(join(root, 'outside.ts'), 'throw new Error("must never run")')
  await symlink(join(root, 'outside.ts'), join(root, 'lint-fixture/scripts/link.ts'))
  const findings = await lintDiscoveredHarness([parseSkillMarkdown(await readFile(p, 'utf8'), p)], { additionalPaths: [join(root, 'gone/SKILL.md')] })
  expect(findings.map(i => i.code)).toEqual(expect.arrayContaining(['script-missing', 'script-escapes-root', 'document-unreadable']))
}))

test('skill_manage refuses all failures together before changing any bundle or live registry', () => withTempDir(async root => {
  const registry = new SkillRegistry()
  const res = await skillManageTool({ action: 'create', name: 'help', instructions: 'bun scripts/one.ts\nbash ./scripts/two.sh' }, { skillStore: new SkillBundleStore({ directory: root, registry }) })
  expect(res).toMatchObject({ ok: false, error: 'harness_lint_failed' })
  for (const s of ['builtin-command-conflict', 'scripts/one.ts', './scripts/two.sh', 'description-missing']) expect(res.report).toEqual(expect.stringContaining(s))
  expect(await Bun.file(join(root, 'help/SKILL.md')).exists()).toBeFalse()
  expect(registry.all()).toHaveLength(0)
}))

test('skill_manage ships supplied files, returns warnings with success, and leaves saved content intact after a rejected update', () => withTempDir(async root => {
  const store = new SkillBundleStore({ directory: root })
  expect(await skillManageTool({ action: 'create', name: 'lint-fixture', instructions: 'bun scripts/check.ts', files: { 'scripts/check.ts': '// a real helper' } }, { skillStore: store }))
    .toMatchObject({ ok: true, warnings: [expect.objectContaining({ code: 'description-missing', severity: 'warn' })] })
  expect(await readFile(join(root, 'lint-fixture/scripts/check.ts'), 'utf8')).toBe('// a real helper')
  const orig = await readFile(join(root, 'lint-fixture/SKILL.md'), 'utf8')
  expect(await skillManageTool({ action: 'update', name: 'lint-fixture', instructions: 'bun scripts/missing.ts' }, { skillStore: store })).toMatchObject({ ok: false, error: 'harness_lint_failed' })
  expect(await readFile(join(root, 'lint-fixture/SKILL.md'), 'utf8')).toBe(orig)
  expect(await skillManageTool({ action: 'update', name: 'lint-fixture', instructions: 'bun scripts/check.ts' }, { skillStore: store })).toMatchObject({ ok: true })
}))

test('a bundle update that fails partway through restores every file it already replaced', () => withTempDir(async root => {
  const store = new SkillBundleStore({ directory: root })
  await skillManageTool({ action: 'create', name: 'lint-fixture', description: 'Review changes', instructions: 'bun scripts/check.ts', files: { 'scripts/check.ts': 'v1' } }, { skillStore: store })
  const orig = await readFile(join(root, 'lint-fixture/SKILL.md'), 'utf8')
  await mkdir(join(root, 'lint-fixture/scripts/blocked.ts/inner'), { recursive: true })
  await expect(skillManageTool({
    action: 'update', name: 'lint-fixture', description: 'Review changes', instructions: 'bun scripts/check.ts and bun scripts/new.ts',
    files: { 'scripts/check.ts': 'v2', 'scripts/new.ts': 'new', 'scripts/blocked.ts': 'blocked' },
  }, { skillStore: store })).rejects.toThrow()
  expect(await readFile(join(root, 'lint-fixture/scripts/check.ts'), 'utf8')).toBe('v1')
  expect(await Bun.file(join(root, 'lint-fixture/scripts/new.ts')).exists()).toBeFalse()
  expect(await readFile(join(root, 'lint-fixture/SKILL.md'), 'utf8')).toBe(orig)
  expect((await readdir(join(root, 'lint-fixture/scripts'))).filter(n => n.endsWith('.tmp'))).toEqual([])
  expect((await readdir(join(root, 'lint-fixture'))).filter(n => n.endsWith('.tmp'))).toEqual([])
}))

test('supplied bundle paths cannot escape or overwrite SKILL.md, and every invalid path is reported', () => withTempDir(async root => {
  const res = await skillManageTool({ action: 'create', name: 'lint-fixture', instructions: 'Review.', files: { '../escape.ts': 'bad', '/absolute.ts': 'bad', 'SKILL.md': 'bad' } }, { skillStore: new SkillBundleStore({ directory: root }) })
  expect(res).toMatchObject({ ok: false, error: 'harness_lint_failed' })
  for (const s of ['../escape.ts', '/absolute.ts', 'SKILL.md']) expect(res.report).toEqual(expect.stringContaining(s))
  expect(await Bun.file(join(root, 'lint-fixture/SKILL.md')).exists()).toBeFalse()
}))

test('custom skill stores cannot bypass authoring lint and receive supplied file contents only after validation', async () => {
  const requests: unknown[] = []
  const store = { all: () => [], get: () => undefined, manage: (r: unknown) => { requests.push(r); return { ok: true } } }
  expect(await skillManageTool({ action: 'create', name: 'help', instructions: 'bun scripts/missing.ts' }, { skillStore: store })).toMatchObject({ ok: false, error: 'harness_lint_failed' })
  expect(requests).toHaveLength(0)
  expect(await skillManageTool({ action: 'create', name: 'lint-fixture', instructions: 'Review.' }, { skillStore: store })).toMatchObject({ ok: true, warnings: [expect.objectContaining({ code: 'description-missing' })] })
  expect(requests).toHaveLength(1)
})

test('missing instructions do not hide the other authoring problems', () => withTempDir(async root => {
  expect(await skillManageTool({ action: 'create', name: 'help' }, { skillStore: new SkillBundleStore({ directory: root }) })).toMatchObject({
    ok: false, findings: expect.arrayContaining([expect.objectContaining({ code: 'instructions-missing' }), expect.objectContaining({ code: 'builtin-command-conflict' }), expect.objectContaining({ code: 'description-missing' })]),
  })
}))

test('invalid bundle-file content is rejected at the tool boundary', async () => {
  const store = { all: () => [], get: () => undefined, manage: () => ({ ok: true }) }
  await expect(skillManageTool({ action: 'create', name: 'lint-fixture', instructions: 'Review.', files: { 'script.ts': 42 } }, { skillStore: store })).rejects.toThrow('files')
})

test('the registered model tool returns the full retry feedback rather than committing a partial bundle', () => withTempDir(async root => {
  const tools = new ToolRegistry()
  registerAgentMetaTools(tools, { skillStore: new SkillBundleStore({ directory: root }) })
  const res = JSON.parse(await tools.execute({ id: 'lint', type: 'function', function: { name: 'skill_manage', arguments: { action: 'create', name: 'help', instructions: 'bun scripts/missing.ts', files: { 'scripts/other.ts': '// shipped' } } } }, { metadata: {} }))
  expect(res).toMatchObject({ ok: false, error: 'harness_lint_failed' })
  for (const s of ['builtin-command-conflict', 'script-missing', 'description-missing']) expect(res.report).toContain(s)
  expect(await Bun.file(join(root, 'help/scripts/other.ts')).exists()).toBeFalse()
}))

test('skills lint RPC and completion include all problems, including shadowed sources, with ok true', () => withTempDir(async root => {
  const [first, second] = [join(root, 'one'), join(root, 'two')]
  await withInMemoryDaemon(async ({ client }) => {
    await client.init('lint', { project_dir: root })
    expect(await client.call('slash', { command: '/skills lint' })).toMatchObject({ ok: true, findings: [], report: 'Harness lint: no problems found.' })
    for (const d of [first, second]) await mkdir(join(d, 'help'), { recursive: true })
    await writeFile(join(first, 'help/SKILL.md'), md('help', 'bun scripts/missing.ts', 'description:'))
    await writeFile(join(second, 'help/SKILL.md'), md('help'))
    expect(await client.call('complete', { text: '/skills li' })).toMatchObject({ completions: expect.arrayContaining([expect.objectContaining({ value: '/skills lint ' }), expect.objectContaining({ value: '/skills list ' })]) })
    const res = await client.call('slash', { command: '/skills lint' })
    expect(res).toMatchObject({
      ok: true,
      findings: expect.arrayContaining([
        expect.objectContaining({ code: 'builtin-command-conflict', severity: 'fail' }),
        expect.objectContaining({ code: 'description-missing', severity: 'warn' }),
        expect.objectContaining({ code: 'script-missing', severity: 'warn' }),
        expect.objectContaining({ code: 'skill-name-duplicate', path: join(first, 'help/SKILL.md') }),
        expect.objectContaining({ code: 'skill-name-duplicate', path: join(second, 'help/SKILL.md') }),
      ]),
    })
    expect(res.report).toEqual(expect.stringContaining(join(second, 'help/SKILL.md')))
  }, { serverOptions: { skillDirectory: first, skillDirectories: [first, second], exitLogPath: join(root, 'exits.jsonl') } })
}), 15_000)
