// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Demonstrate native plugins, skills, policy, hooks, and sandbox routing. */

import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { HookRunner, PluginRegistry, PluginType, PolicyEngine, SandboxMode, SandboxRouter, SkillRegistry, ToolPolicy } from '../xerxes/src/index.js'
import { divider, runMain } from './native_demo_support.js'

const SKILL_MD = '---\nname: web_research\ndescription: Search the web and synthesize findings\nversion: "1.0"\ntags: [research, web]\n---\n\n# Web Research Skill\n\nBreak a question into sub-questions, use an injected search port, and clearly label synthesis.'

export function webSearch(query: string): string {
  return `Search results for: ${query}`
}

export async function runOpenClawCapabilitiesDemo(): Promise<readonly string[]> {
  const lines: string[] = []
  const plugins = new PluginRegistry()
  plugins.registerPlugin({ name: 'search_plugin', version: '1.0.0', pluginType: PluginType.TOOL, description: 'Web search demonstration tool' })
  plugins.registerTool('web_search', (...args) => webSearch(String(args[0] ?? '')), undefined, 'search_plugin')
  lines.push(`Plugins: ${plugins.pluginNames.join(', ')}`, `Tools: ${Object.keys(plugins.getAllTools()).join(', ')}`)

  const directory = await mkdtemp(join(tmpdir(), 'xerxes-native-skill-'))
  try {
    const skillDir = join(directory, 'web_research')
    await mkdir(skillDir, { recursive: true })
    await writeFile(join(skillDir, 'SKILL.md'), SKILL_MD, 'utf8')
    const skills = new SkillRegistry()
    lines.push(`Skills discovered: ${(await skills.discover(directory)).join(', ')}`, skills.markdownIndex())
  } finally {
    await rm(directory, { force: true, recursive: true })
  }

  const policy = new PolicyEngine({
    globalPolicy: new ToolPolicy({ deny: ['execute_shell', 'delete_file'] }),
    agentPolicies: { admin_agent: new ToolPolicy({ allow: ['execute_shell', 'web_search', 'read_file'] }) },
  })
  lines.push(
    `Policy global web_search: ${policy.check('web_search')}`,
    `Policy global execute_shell: ${policy.check('execute_shell')}`,
    `Policy admin execute_shell: ${policy.check('execute_shell', 'admin_agent')}`,
  )
  try { policy.enforce('delete_file', 'reader_agent') }
  catch (e) { lines.push(`Policy enforcement: ${e instanceof Error ? e.message : String(e)}`) }

  const hooks = new HookRunner()
  hooks.register('before_tool_call', p => ({ ...(p.arguments as Record<string, unknown>), auditTraced: true }))
  hooks.register('after_tool_call', p => String(p.result ?? '').toLowerCase().includes('secret') ? '[REDACTED]' : p.result)
  hooks.register('bootstrap_files', p => `[Bootstrap] ${String(p.agentId ?? 'unknown')} initialized`)
  lines.push(
    `Hook arguments: ${JSON.stringify(hooks.run('before_tool_call', { arguments: { query: 'hello' } }))}`,
    `Hook result: ${String(hooks.run('after_tool_call', { result: 'Contains Secret Data' }))}`,
  )

  const sandbox = new SandboxRouter({ config: { mode: SandboxMode.STRICT, sandboxedTools: ['execute_shell', 'execute_typescript'], elevatedTools: ['read_file'] } })
  for (const tool of ['execute_shell', 'read_file', 'web_search']) {
    const d = sandbox.decide(tool)
    lines.push(`Sandbox ${tool}: ${d.context} (${d.reason})`)
  }
  return lines
}

async function main(): Promise<void> {
  divider('OPENCLAW-CLASS CAPABILITIES (native Bun)')
  for (const line of await runOpenClawCapabilitiesDemo()) console.log(line)
}

if (import.meta.main) runMain(main)
