// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, spyOn, test } from 'bun:test'
import { mkdir, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { AGENT_SPEC_ISOLATION_MODES, drainAgentSpecDiagnostics, loadAgentSpec } from '../src/agents/agentSpec.js'
import {
  BUILTIN_AGENTS,
  formatAgentDefinitionLoadErrors,
  listAgentDefinitionLoadErrors,
  loadAgentDefinitions,
  loadBuiltinAgentDefinitions,
  parseAgentMarkdown,
  resolveAgentDefinition,
  subagentCatalogForAgent,
  type AgentDefinition,
} from '../src/agents/definitions.js'
import { AgentOrchestrator, AgentSwitchTrigger, registerDefaultSwitchTriggers, type OrchestratedAgent } from '../src/agents/orchestrator.js'
import { toolListAdmits } from '../src/agents/toolPatterns.js'
import { AgentSpecError } from '../src/core/errors.js'
import { withTempDir } from './support/tempWorkspace.js'

const writeFiles = async (root: string, files: Record<string, string>) => {
  for (const [rel, body] of Object.entries(files)) {
    const full = join(root, rel)
    await mkdir(dirname(full), { recursive: true })
    await writeFile(full, body, 'utf8')
  }
}
const projectLoadOpts = (root: string, extra: Partial<Parameters<typeof loadAgentDefinitions>[0]> = {}) => ({
  builtinDefinitions: new Map<string, AgentDefinition>(),
  cwd: root,
  userDirectory: join(root, 'no-user-agents'),
  projectDirectory: join(root, '.xerxes', 'agents'),
  ...extra,
})
const BUILTIN_NAMES = ['coder', 'creator', 'default', 'knowledge-curator', 'objective', 'planner', 'plugin-creator', 'researcher', 'reviewer', 'tester', 'xerxes-supervisor']

test('agent specs resolve inheritance, subagents, blocks, and prompt substitutions', () => withTempDir(async root => {
  await writeFiles(root, {
    'base.md': 'Role: ${ROLE:-general}; unresolved: ${unknown}\n',
    'base.yaml': 'version: 1\nagent:\n  name: base\n  system_prompt_path: ./base.md\n  system_prompt_args:\n    ROLE: base\n  tools: [ReadFile]\n  allowed_tools:\n    - ReadFile\n  subagents:\n    helper:\n      path: ./helper.yaml\n      description: Base helper\n  max_depth: 2\n',
    'child.yaml': 'version: 1\nagent:\n  extend: ./base.yaml\n  name: child\n  system_prompt_args:\n    ROLE: coder\n  tools:\n    - WriteFile\n  allowed_tools: null\n  exclude_tools: [exec_command]\n  subagents:\n    reviewer:\n      path: ./reviewer.yaml\n      description: Reviews changes\n',
  })
  const spec = loadAgentSpec(join(root, 'child.yaml'))
  expect(spec).toMatchObject({ name: 'child', systemPrompt: 'Role: coder; unresolved: ${unknown}\n', tools: ['WriteFile'], allowedTools: null, excludeTools: ['exec_command'], maxDepth: 2 })
  expect(Object.keys(spec.subagents).sort()).toEqual(['helper', 'reviewer'])
  expect(spec.subagents.reviewer?.path).toBe(join(root, 'reviewer.yaml'))
}))

for (const agent of ['default', 'objective']) {
  test(`asset-less fallback keeps the ${agent} YAML subagent catalog spawnable`, () => withTempDir(async root => {
    const yaml = loadAgentDefinitions(projectLoadOpts(root, { builtinDefinitions: loadBuiltinAgentDefinitions() }))
    const fallback = loadAgentDefinitions(projectLoadOpts(root, {
      builtinDefinitions: loadBuiltinAgentDefinitions(join(root, 'missing-assets')),
    }))
    const catalog = subagentCatalogForAgent(fallback, agent)
    for (const entry of Object.values(catalog)) {
      expect(fallback.has(entry.resolvedProfile ?? '')).toBeTrue()
    }
    expect(Object.keys(catalog).sort()).toEqual(Object.keys(subagentCatalogForAgent(yaml, agent)).sort())
  }))
}

test('asset-less knowledge-curator preserves the shipped read-only profile', () => withTempDir(async root => {
  const yaml = loadBuiltinAgentDefinitions().get('knowledge-curator')!
  const fallback = loadBuiltinAgentDefinitions(join(root, 'missing-assets')).get('knowledge-curator')!
  expect(fallback.description).toBe(yaml.description)
  expect(fallback.tools).toEqual(yaml.tools)
  expect(fallback.allowedTools).toEqual(yaml.allowedTools)
  expect(fallback.excludeTools).toEqual(yaml.excludeTools)
  expect(Object.keys(fallback.subagents ?? {})).toEqual([])
  expect(fallback.systemPrompt).toContain('Never activate a skill, approve or reject a lesson, edit or delete a file, or change trust or lifecycle state.')
  expect(yaml.systemPrompt).toContain(fallback.systemPrompt.trimEnd())
}))

test('built-in definitions are TypeScript-owned and retain resolved specialist prompts', () => {
  const defs = loadBuiltinAgentDefinitions()
  expect([...defs.keys()].sort()).toEqual(BUILTIN_NAMES)
  expect(BUILTIN_AGENTS.get('coder')?.systemPrompt).toContain('coding specialist focused on software engineering implementation')
  const memTools = ['agent_memory_status', 'agent_memory_read', 'agent_memory_write', 'agent_memory_append', 'agent_memory_list', 'agent_memory_search', 'agent_memory_journal']
  expect(defs.get('default')?.tools).toEqual(expect.arrayContaining(['SpawnAgents', ...memTools]))
  expect(defs.get('creator')?.tools).toEqual(expect.arrayContaining(['AgentPresetInspectTool', 'AgentPresetTool', 'CreatorRuntimeTool']))
  expect(defs.get('creator')?.systemPrompt).toContain('Creator mode')
  expect(defs.get('default')?.subagents).toMatchObject({
    coder: { description: 'Good at general software engineering tasks.' },
    objective: { description: 'Hard-goal execution loop with verification gates.' },
    planner: { description: 'Read-only implementation planning and architecture design.' },
    researcher: { description: 'Fast codebase exploration with prompt-enforced read-only behavior.' },
    reviewer: { description: 'Independent read-only code review with prioritized findings.' },
    tester: { description: 'Focused test authoring and verification without recursive delegation.' },
  })
  expect(Object.isFrozen(defs.get('default')?.subagents)).toBeTrue()
  expect(Object.isFrozen(defs.get('default')?.subagents?.coder)).toBeTrue()
  expect(defs.get('researcher')?.tools).toEqual(expect.arrayContaining(memTools))
  expect(defs.get('objective')?.tools).toContain('agent_memory_journal')
  expect(defs.get('objective')?.tools).toEqual(expect.arrayContaining(['AgentTool', 'SpawnAgents', 'AwaitAgents', 'TaskOutputTool']))
  const objAllowed = defs.get('objective')?.allowedTools ?? []
  for (const name of ['check_command', 'list_commands', 'kill_command', 'pty_open', 'pty_write', 'pty_list', 'pty_close', 'ApplyPatchTool']) {
    expect(defs.get('objective')?.tools).toContain(name)
    expect(objAllowed).toContain(name)
  }
  expect(defs.get('objective')?.tools).not.toContain('apply_patch')
  expect(toolListAdmits(defs.get('default')?.tools ?? [], 'web.open')).toBe(true)
  expect(toolListAdmits(defs.get('reviewer')?.allowedTools ?? [], 'web.open')).toBe(false)
  for (const name of ['default', 'coder', 'creator', 'objective', 'planner', 'researcher']) {
    const d = defs.get(name)
    const admits = (tool: string) => (d?.tools.length === 0 || toolListAdmits(d?.tools ?? [], tool))
      && (d?.allowedTools == null || toolListAdmits(d.allowedTools, tool))
      && !toolListAdmits(d?.excludeTools ?? [], tool)
    expect(admits('DuckDuckGoSearch'), `${name} searches`).toBe(true)
    expect(admits('WebScraper'), `${name} can fetch search results`).toBe(true)
  }
  expect(defs.get('creator')?.tools).toEqual(expect.arrayContaining(['ApplyPatchTool', 'FileOutlineTool', 'web.*']))
  expect(defs.get('objective')?.subagents).toMatchObject({
    coder: { description: 'Focused implementation for a disjoint part of the objective.' },
    researcher: { description: 'Read-only evidence gathering for a bounded objective question.' },
    reviewer: { description: 'Independent read-only review when changed paths or diff context are supplied.' },
    tester: { description: 'Focused test authoring and verification for the current objective.' },
  })
  expect(defs.get('reviewer')?.allowedTools).toEqual(['ReadFile', 'FileOutlineTool', 'GlobTool', 'GrepTool', 'ListDir', 'ViewImage'])
  expect(defs.get('reviewer')?.excludeTools).toEqual(expect.arrayContaining(['AgentTool', 'SpawnAgents', 'WriteFile', 'FileEditTool', 'exec_command']))
  expect(defs.get('reviewer')?.systemPrompt).toContain('read-only code review specialist')
  expect(defs.get('tester')?.allowedTools).toEqual(expect.arrayContaining(['ReadFile', 'WriteFile', 'FileEditTool', 'exec_command', 'ListDir']))
  expect(defs.get('tester')?.excludeTools).toEqual(expect.arrayContaining(['AgentTool', 'SpawnAgents']))
  expect(defs.get('tester')?.systemPrompt).toContain('testing specialist')
})

test('definition loader applies user/project precedence, multi-agent files, and isolated errors', () => withTempDir(async root => {
  await writeFiles(root, {
    'user/shared.yaml': 'version: 1\nagent:\n  name: shared\n  system_prompt: user prompt\n',
    'user/broken.yaml': '- this is not an agent mapping\n',
    '.xerxes/agents/shared.md': '---\ndescription: Project override\ntools: [ReadFile, GrepTool]\nmax_depth: 3\n---\nproject prompt\n',
    'agents.yaml': 'version: 1\nagents:\n  embedded:\n    system_prompt: embedded prompt\n    allowed_tools:\n      - ReadFile\n  parent:\n    system_prompt: parent prompt\n    subagents:\n      audit:\n        path: ./.xerxes/agents/nested/reviewer.yaml\n        description: Nested audit alias\n',
    '.xerxes/agents/nested/reviewer.yaml': 'version: 1\nagent:\n  name: internal-reviewer\n  system_prompt: nested reviewer prompt\n  allowed_tools: [ReadFile]\n',
  })
  const defs = loadAgentDefinitions(projectLoadOpts(root, { userDirectory: join(root, 'user') }))
  expect(defs.get('shared')).toMatchObject({ source: 'project', description: 'Project override', systemPrompt: 'project prompt', tools: ['ReadFile', 'GrepTool'], maxDepth: 3 })
  expect(defs.get('embedded')).toMatchObject({ systemPrompt: 'embedded prompt', allowedTools: ['ReadFile'], source: 'project' })
  expect(defs.get('audit')).toBeUndefined()
  const auditKey = defs.get('parent')?.subagents?.audit?.resolvedProfile ?? ''
  expect(auditKey).toStartWith('@catalog:audit:')
  expect(defs.get(auditKey)).toMatchObject({ name: 'audit', source: 'project', systemPrompt: 'nested reviewer prompt', allowedTools: ['ReadFile'] })
  expect(listAgentDefinitionLoadErrors()).toHaveLength(1)
  expect(listAgentDefinitionLoadErrors()[0]).toContain('broken.yaml')
}))

test('creator catalogs bind colliding aliases to their declared paths and omit broken references', () => withTempDir(async root => {
  const globalCoder: AgentDefinition = {
    allowedTools: ['WriteFile'], description: 'global writable coder', excludeTools: [], isolation: '', maxDepth: 3,
    model: 'global-model', name: 'coder', source: 'built-in', systemPrompt: 'global coder prompt', tools: ['WriteFile'],
  }
  await writeFiles(root, {
    '.xerxes/agents/readonly-coder.yaml': 'version: 1\nagent:\n  name: internal-readonly-coder\n  system_prompt: creator-local readonly coder\n  model: child-model\n  allowed_tools: [ReadFile]\n',
    'agents.yaml': 'version: 1\nagents:\n  parent:\n    system_prompt: parent prompt\n    subagents:\n      coder:\n        path: ./.xerxes/agents/readonly-coder.yaml\n        description: Creator-local coder\n      missing:\n        path: ./.xerxes/agents/missing.yaml\n        description: Broken child\n',
  })
  const defs = loadAgentDefinitions(projectLoadOpts(root, { builtinDefinitions: new Map([['coder', globalCoder]]), userDirectory: join(root, 'user') }))
  const ref = defs.get('parent')?.subagents?.coder
  expect(ref?.resolvedProfile).toStartWith('@catalog:coder:')
  expect(defs.get(ref?.resolvedProfile ?? '')).toMatchObject({ name: 'coder', model: 'child-model', systemPrompt: 'creator-local readonly coder', allowedTools: ['ReadFile'] })
  expect(defs.get('coder')).toMatchObject({ model: 'global-model', allowedTools: ['WriteFile'] })
  expect(defs.get('parent')?.subagents?.missing).toBeUndefined()
  expect(listAgentDefinitionLoadErrors().some(e => e.includes('missing.yaml'))).toBeTrue()
}))

test('orchestrator routes capability and recovery triggers while recording switches', () => {
  const errors: AgentSwitchTrigger[] = []
  const orch = new AgentOrchestrator({ now: () => new Date('2026-07-13T12:00:00.000Z'), onTriggerError: t => errors.push(t) })
  const agents: OrchestratedAgent[] = [
    { id: 'general', fallbackAgentId: 'recovery', switchTriggers: [AgentSwitchTrigger.CAPABILITY_BASED, AgentSwitchTrigger.ERROR_RECOVERY], capabilities: [{ name: 'research', description: 'Researches', performanceScore: 1 }] },
    { id: 'specialist', capabilities: [{ name: 'code', description: 'Writes code', performanceScore: 2 }] },
    { id: 'recovery' },
  ]
  for (const a of agents) orch.registerAgent(a)
  registerDefaultSwitchTriggers(orch)
  expect(orch.shouldSwitchAgent({ required_capability: 'code' })).toBe('specialist')
  expect(orch.shouldSwitchAgent({ execution_error: true })).toBe('recovery')
  orch.switchAgent('specialist', 'specialized work')
  expect(orch.currentAgentId).toBe('specialist')
  expect(orch.executionHistory).toEqual([{ action: 'agent_switch', type: 'agent_switch', from: 'general', to: 'specialist', reason: 'specialized work', timestamp: '2026-07-13T12:00:00.000Z' }])
  orch.registerSwitchTrigger(AgentSwitchTrigger.CUSTOM, () => { throw new Error('bad custom trigger') })
  expect(orch.shouldSwitchAgent({})).toBeUndefined()
  expect(errors).toEqual([AgentSwitchTrigger.CUSTOM])
})

test('agent specs reject mapping values for scalar fields and missing prompt files', () => withTempDir(async root => {
  await writeFiles(root, {
    'mapping.yaml': 'version: 1\nagent:\n  name:\n    nested: value\n  system_prompt: hello\n',
    'missing-prompt.yaml': 'version: 1\nagent:\n  name: missing-prompt\n  system_prompt_path: ./does-not-exist.md\n',
  })
  expect(() => loadAgentSpec(join(root, 'mapping.yaml'))).toThrow(AgentSpecError)
  expect(() => loadAgentSpec(join(root, 'mapping.yaml'))).toThrow('agent.name must be a scalar')
  expect(() => loadAgentSpec(join(root, 'missing-prompt.yaml'))).toThrow(AgentSpecError)
  expect(() => loadAgentSpec(join(root, 'missing-prompt.yaml'))).toThrow('System prompt file not found')
}))

test('agent specs accept explicit isolation modes and inherit them across extend chains', () => withTempDir(async root => {
  const writeSpec = async (name: string, isolation?: string) => {
    const p = join(root, name)
    const field = isolation === undefined ? '' : `  isolation: ${isolation === '' ? "''" : isolation}\n`
    await writeFile(p, `version: 1\nagent:\n  name: ${name.replace('.yaml', '')}\n  system_prompt: prompt\n${field}`, 'utf8')
    return p
  }
  expect(loadAgentSpec(await writeSpec('worktree.yaml', 'worktree')).isolation).toBe('worktree')
  expect(loadAgentSpec(await writeSpec('shared.yaml', 'shared')).isolation).toBe('shared')
  expect(loadAgentSpec(await writeSpec('unset.yaml', '')).isolation).toBe('')
  await writeFiles(root, {
    'base.yaml': 'version: 1\nagent:\n  name: base\n  system_prompt: base prompt\n  isolation: worktree\n',
    'child.yaml': 'version: 1\nagent:\n  extend: ./base.yaml\n  name: child\n',
    'override.yaml': 'version: 1\nagent:\n  extend: ./base.yaml\n  name: override\n  isolation: shared\n',
  })
  expect(loadAgentSpec(join(root, 'child.yaml')).isolation).toBe('worktree')
  expect(loadAgentSpec(join(root, 'override.yaml')).isolation).toBe('shared')
}))

test('agent specs reject unknown isolation modes instead of silently downgrading children', () => withTempDir(async root => {
  await writeFiles(root, { 'typo-mode.yaml': 'version: 1\nagent:\n  name: typo-mode\n  system_prompt: prompt\n  isolation: git-worktree\n' })
  const p = join(root, 'typo-mode.yaml')
  expect(() => loadAgentSpec(p)).toThrow(AgentSpecError)
  expect(() => loadAgentSpec(p)).toThrow(/isolation must be one of.*got 'git-worktree'/u)
}))

test('unknown agent-spec fields surface through the loader error channel without dropping healthy siblings', () => withTempDir(async root => {
  await writeFiles(root, {
    '.xerxes/agents/misspelled-field.yaml': 'version: 1\nagent:\n  name: misspelled-field\n  system_prompt: prompt\n  isolaton: worktree\n',
    '.xerxes/agents/healthy-sibling.yaml': 'version: 1\nagent:\n  name: healthy-sibling\n  system_prompt: healthy prompt\n',
    '.xerxes/agents/top-level-typo.yaml': 'verison: 1\nagent:\n  name: top-level-typo\n  system_prompt: prompt\n',
  })
  const misspelled = join(root, '.xerxes/agents/misspelled-field.yaml')
  expect(() => loadAgentSpec(misspelled)).toThrow(AgentSpecError)
  expect(() => loadAgentSpec(misspelled)).toThrow(/contains unknown agent-spec field 'isolaton'/u)
  const defs = loadAgentDefinitions(projectLoadOpts(root))
  expect(defs.get('healthy-sibling')?.systemPrompt).toBe('healthy prompt')
  expect(defs.get('misspelled-field')).toBeUndefined()
  expect(listAgentDefinitionLoadErrors().some(e => e.includes('misspelled-field.yaml') && e.includes("'isolaton'"))).toBeTrue()
  expect(() => loadAgentSpec(join(root, '.xerxes/agents/top-level-typo.yaml'))).toThrow(/contains unknown agent-spec section 'verison'/u)
}))

test('definition loading surfaces collected spec errors on stderr once per distinct set', () => withTempDir(async root => {
  const emitted: string[] = []
  await writeFiles(root, {
    '.xerxes/agents/healthy.yaml': 'version: 1\nagent:\n  name: healthy\n  system_prompt: healthy prompt\n',
    '.xerxes/agents/invalid.yaml': 'version: 1\nagent:\n  name: invalid\n  system_prompt: prompt\n  isolation: git-worktree\n',
  })
  const opts = projectLoadOpts(root)
  const capture = (fn: () => void) => {
    const spy = spyOn(console, 'error').mockImplementation((...args: unknown[]) => { emitted.push(args.map(String).join(' ')) })
    try { fn() } finally { spy.mockRestore() }
  }
  capture(() => {
    const defs = loadAgentDefinitions(opts)
    expect(defs.get('healthy')?.systemPrompt).toBe('healthy prompt')
    expect(defs.get('invalid')).toBeUndefined()
    expect(emitted).toHaveLength(1)
    expect(emitted[0]).toContain('[xerxes] 1 agent definition issue(s)')
    expect(emitted[0]).toContain('invalid.yaml')
    expect(emitted[0]).toContain("got 'git-worktree'")
    loadAgentDefinitions(opts); loadAgentDefinitions(opts)
    expect(emitted).toHaveLength(1)
  })
  await writeFile(join(root, '.xerxes/agents/worse.yaml'), '- not an agent mapping\n', 'utf8')
  capture(() => {
    loadAgentDefinitions(opts)
    expect(emitted).toHaveLength(2)
    expect(emitted[1]).toContain('[xerxes] 2 agent definition issue(s)')
    expect(emitted[1]).toContain('worse.yaml')
  })
  expect(formatAgentDefinitionLoadErrors()).toContain('invalid.yaml')
}))

test('YAML description is accepted as a deprecated alias of when_to_use', () => withTempDir(async root => {
  try {
    await writeFiles(root, {
      'aliased.yaml': 'version: 1\nagent:\n  name: aliased\n  system_prompt: prompt\n  description: Runs QA passes.\n',
      'both.yaml': 'version: 1\nagent:\n  name: both\n  system_prompt: prompt\n  description: markdown spelling\n  when_to_use: canonical spelling\n',
      '.xerxes/agents/both-loader.yaml': 'version: 1\nagent:\n  name: both-loader\n  system_prompt: prompt\n  description: loader alias\n  when_to_use: loader canonical\n',
    })
    expect(loadAgentSpec(join(root, 'aliased.yaml')).whenToUse).toBe('Runs QA passes.')
    expect(drainAgentSpecDiagnostics()).toEqual([])
    expect(loadAgentSpec(join(root, 'both.yaml')).whenToUse).toBe('canonical spelling')
    const notes = drainAgentSpecDiagnostics()
    expect(notes).toHaveLength(1)
    expect(notes[0]).toContain("'description' is deprecated")
    expect(notes[0]).toContain('both.yaml')
    const defs = loadAgentDefinitions(projectLoadOpts(root))
    expect(defs.get('both-loader')?.description).toBe('loader canonical')
    expect(listAgentDefinitionLoadErrors().some(e => e.includes('both-loader.yaml') && e.includes("'description' is deprecated"))).toBeTrue()
  } finally { drainAgentSpecDiagnostics() }
}))

test('markdown frontmatter enforces recognized fields and isolation modes', () => withTempDir(async root => {
  await writeFiles(root, {
    'bad-isolation.md': '---\ndescription: x\nisolation: worktrees\n---\nbody prompt\n',
    'bad-depth-key.md': '---\ndescription: x\ndepth_limit: 9\n---\nbody prompt\n',
    'valid.md': '---\ndescription: Notes keeper\nmodel: gpt-4o\nmax_depth: 3\ntools: [ReadFile]\nisolation: shared\n---\nbody prompt\n',
    '.xerxes/agents/broken.md': '---\ndepth_limit: 9\n---\nprompt\n',
    '.xerxes/agents/fine.md': '---\ndescription: fine\n---\nprompt\n',
  })
  expect(() => parseAgentMarkdown(join(root, 'bad-isolation.md'))).toThrow(AgentSpecError)
  expect(() => parseAgentMarkdown(join(root, 'bad-isolation.md'))).toThrow(/frontmatter\.isolation must be one of.*got 'worktrees'/u)
  expect(() => parseAgentMarkdown(join(root, 'bad-depth-key.md'))).toThrow(AgentSpecError)
  expect(() => parseAgentMarkdown(join(root, 'bad-depth-key.md'))).toThrow(/contains unknown field 'depth_limit'/u)
  expect(parseAgentMarkdown(join(root, 'valid.md'))).toMatchObject({ description: 'Notes keeper', model: 'gpt-4o', maxDepth: 3, isolation: 'shared', systemPrompt: 'body prompt', tools: ['ReadFile'] })
  const defs = loadAgentDefinitions(projectLoadOpts(root))
  expect(defs.get('fine')?.systemPrompt).toBe('prompt')
  expect(defs.has('broken')).toBeFalse()
  expect(listAgentDefinitionLoadErrors().some(e => e.includes('broken.md') && e.includes("'depth_limit'"))).toBeTrue()
}))

test('subagent entries reject missing, empty, or mistyped paths instead of dropping them', () => withTempDir(async root => {
  const cases: ReadonlyArray<readonly [string, string, RegExp]> = [
    ['missing-path.yaml', '    helper:\n      description: no path declared\n', /subagents\.helper must declare a non-empty string 'path'/u],
    ['empty-path.yaml', '    helper:\n      path: ""\n', /subagents\.helper must declare a non-empty string 'path'/u],
    ['typo-path.yaml', '    helper:\n      pth: ./helper.yaml\n', /subagents\.helper contains unknown agent-spec field 'pth'/u],
    ['null-entry.yaml', '    helper:\n', /subagents\.helper must be a mapping with a 'path' field/u],
    ['list-entry.yaml', '    helper: [a, b]\n', /subagents\.helper must be a mapping with a 'path' field/u],
  ]
  for (const [name, block, pattern] of cases) {
    const p = join(root, name)
    await writeFile(p, `version: 1\nagent:\n  name: ${name.replace('.yaml', '')}\n  system_prompt: prompt\n  subagents:\n${block}`, 'utf8')
    expect(() => loadAgentSpec(p), name).toThrow(AgentSpecError)
    expect(() => loadAgentSpec(p), name).toThrow(pattern)
  }
  await writeFiles(root, { 'valid.yaml': 'version: 1\nagent:\n  name: valid-parent\n  system_prompt: prompt\n  subagents:\n    shorthand: ./shorthand-child.yaml\n    full:\n      path: ./full-child.yaml\n      description: Full entry\n' })
  const spec = loadAgentSpec(join(root, 'valid.yaml'))
  expect(spec.subagents.shorthand?.path).toBe(join(root, 'shorthand-child.yaml'))
  expect(spec.subagents.full).toMatchObject({ path: join(root, 'full-child.yaml'), description: 'Full entry' })
}))

test('bundled specs survive strict validation and every documented field still resolves', () => withTempDir(async root => {
  const bundled = loadBuiltinAgentDefinitions()
  expect([...bundled.keys()].sort()).toEqual(BUILTIN_NAMES)
  for (const d of bundled.values()) expect(AGENT_SPEC_ISOLATION_MODES as readonly string[]).toContain(d.isolation)
  expect(BUILTIN_AGENTS.get('default')?.isolation).toBe('')
  await writeFiles(root, {
    'prompt.md': 'Role: ${ROLE:-general}\n',
    'full.yaml': 'version: 1\nagent:\n  name: kitchen-sink\n  system_prompt_path: ./prompt.md\n  system_prompt_args:\n    ROLE: sink\n  model: gpt-4o\n  when_to_use: Full documentation coverage.\n  tools:\n    - ReadFile\n  allowed_tools:\n    - ReadFile\n  exclude_tools:\n    - exec_command\n  max_depth: 2\n  isolation: worktree\n  subagents:\n    helper:\n      path: ./helper.yaml\n      description: Helper child\n',
  })
  const spec = loadAgentSpec(join(root, 'full.yaml'))
  expect(spec).toMatchObject({ name: 'kitchen-sink', systemPrompt: 'Role: sink\n', model: 'gpt-4o', whenToUse: 'Full documentation coverage.', tools: ['ReadFile'], allowedTools: ['ReadFile'], excludeTools: ['exec_command'], maxDepth: 2, isolation: 'worktree' })
  expect(spec.subagents.helper?.path).toBe(join(root, 'helper.yaml'))
}))

test('resolveAgentDefinition resolves catalog names, YAML paths, and Markdown paths', () => withTempDir(async root => {
  const opts = { cwd: root, userDirectory: join(root, 'no-user-agents'), projectDirectory: join(root, 'no-project-agents') }
  await writeFiles(root, {
    'qa.yaml': 'version: 1\nagent:\n  name: qa\n  when_to_use: Runs QA passes.\n  system_prompt: You are QA.\n  tools: [ReadFile]\n',
    'notes.md': '---\ndescription: Notes agent\ntools: [ReadFile]\n---\nYou keep notes.\n',
  })
  expect(resolveAgentDefinition('researcher', opts).name).toBe('researcher')
  expect(resolveAgentDefinition('./qa.yaml', opts)).toMatchObject({ name: 'qa', description: 'Runs QA passes.', systemPrompt: 'You are QA.', tools: ['ReadFile'], source: 'cli' })
  expect(resolveAgentDefinition('./notes.md', opts)).toMatchObject({ name: 'notes', description: 'Notes agent', systemPrompt: 'You keep notes.', tools: ['ReadFile'], source: 'cli' })
  expect(() => resolveAgentDefinition('does-not-exist', opts)).toThrow(AgentSpecError)
  expect(() => resolveAgentDefinition('does-not-exist', opts)).toThrow(/Unknown agent 'does-not-exist'\. Available agents: .*researcher/)
}))

test('source and bundled fallback execution agents expose native terminal lifecycle tools', () => {
  for (const defs of [BUILTIN_AGENTS, loadBuiltinAgentDefinitions('/missing-xerxes-acceptance-assets')]) {
    for (const name of ['default', 'creator']) {
      const tools = defs.get(name)!.tools
      for (const tool of ['exec_command', 'check_command', 'list_commands', 'kill_command', 'pty_open', 'pty_write', 'pty_list', 'pty_close']) expect(tools).toContain(tool)
    }
    const reviewer = defs.get('reviewer')!
    expect(reviewer.allowedTools ?? reviewer.tools).not.toContain('pty_open')
  }
})
