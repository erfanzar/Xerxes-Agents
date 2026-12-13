// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { realpathSync, statSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { dirname, isAbsolute, resolve } from 'node:path'

import { resolveCommand } from '../bridge/commands.js'
import { isMissingFileError } from '../core/atomicFs.js'
import { errorMessage } from '../core/parse.js'
import { lintSkillMarkdown } from './skillLint.js'
import { BUNDLED_SKILLS_DIRECTORY, isStrictDescendant, parseSkillMarkdown, type Skill } from './skills.js'

export interface HarnessLintFinding { readonly code: string; readonly severity: 'fail' | 'warn' | 'info'; readonly path: string; readonly message: string; readonly fixHint: string }
export interface HarnessSkillDocument { readonly path: string; readonly content: string; readonly bundleFiles?: readonly string[]; readonly includeInstalledFiles?: boolean }
export interface HarnessAgentDefinition { readonly name?: string; readonly path?: string; readonly source?: string; readonly tools?: readonly string[]; readonly allowedTools?: readonly string[] | null; readonly allowed_tools?: readonly string[] | null }
export interface HarnessLintOptions { readonly agents?: readonly HarnessAgentDefinition[]; readonly knownToolNames?: ReadonlySet<string>; readonly bundledRoot?: string }
export interface DiscoveredHarnessLintOptions extends HarnessLintOptions { readonly additionalPaths?: readonly string[] }

const BUNDLE_SCRIPT = /^(?:\.\/)?scripts\/[^/\s]/u, URL_SCHEME = /^[a-z][a-z\d+.-]*:/iu
const INTERPRETER = /^(?:bun|deno|node|tsx|ts-node|bash|sh|zsh|fish|pwsh|powershell|python\d?(?:\.\d+)?|ruby|perl|lua)$/u
const SCRIPT_EXT = /\.(?:[cm]?[jt]sx?|sh|bash|zsh|fish|ps1|py|rb|pl|lua|bat|cmd)$/iu
const TOKEN_RE = /"([^"\r\n]*)"|'([^'\r\n]*)'|([^\s`"'|;&()<>]+)/gu
const CMD_PREFIX = /^\s*(?:[$>]\s*)?`?$|[;&|]\s*$|\b(?:run|execute|invoke|call)\s+`?$/iu

const isRelPath = (t: string): boolean => !isAbsolute(t) && !URL_SCHEME.test(t)
const isProjectSkillPath = (p: string): boolean => resolve(p).split(/[\\/]+/u).join('/').includes('/.xerxes/skills/')
const finding = (code: string, severity: HarnessLintFinding['severity'], path: string, message: string, fixHint: string): HarnessLintFinding => ({ code, severity, path, message, fixHint })

/** Validate every proposed document before returning; no finding short-circuits the rest. */
export function lintHarness(skills: readonly HarnessSkillDocument[], options: HarnessLintOptions = {}): HarnessLintFinding[] {
  const findings: HarnessLintFinding[] = [], names = new Map<string, Set<string>>(), contents = new Map<string, string>(), visited = new Set<string>()
  const realRoots = new Map<string, string>(), hasScripts = new Map<string, boolean>()
  const bundleHasScripts = (root: string): boolean => {
    const hit = hasScripts.get(root); if (hit !== undefined) return hit
    let has = false; try { has = statSync(resolve(root, 'scripts')).isDirectory() } catch { /* absent */ }
    hasScripts.set(root, has); return has
  }
  for (const doc of skills) {
    const resolvedPath = resolve(doc.path)
    if (visited.has(resolvedPath)) continue
    visited.add(resolvedPath); contents.set(doc.path, doc.content)
    for (const d of lintSkillMarkdown(doc.content, doc.path).diagnoses) {
      if (d.severity !== 'fail' && d.severity !== 'warn') continue
      const noDesc = d.name === 'description-missing'
      findings.push(finding(d.name, noDesc ? 'warn' : d.severity, doc.path, noDesc ? 'The skill has no description, so it is never discoverable by description-based activation.' : d.message, d.fixHint))
    }
    const root = dirname(resolvedPath)
    for (const file of doc.bundleFiles ?? []) {
      const target = resolve(root, file)
      if (file.includes('\\') || file.includes('\0') || isAbsolute(file) || !isStrictDescendant(root, target) || target === resolvedPath) {
        findings.push(finding('bundle-file-invalid', 'fail', doc.path, `Supplied bundle file '${file}' escapes its skill root, has an invalid path, or replaces SKILL.md.`, 'Use forward-slash relative file paths strictly inside the bundle, and supply SKILL.md through the skill fields.'))
      }
    }
    let skill: Skill; try { skill = parseSkillMarkdown(doc.content, doc.path) } catch { continue }
    if (!skill.instructions.trim()) findings.push(finding('instructions-missing', 'fail', doc.path, 'The skill has no instructions to execute.', 'Provide a non-empty instruction body for this skill.'))
    const paths = names.get(skill.metadata.name) ?? new Set<string>(); paths.add(doc.path); names.set(skill.metadata.name, paths)
    if (resolveCommand(skill.metadata.name) !== undefined) findings.push(finding('builtin-command-conflict', 'fail', doc.path, `Skill '${skill.metadata.name}' clashes with built-in slash command /${skill.metadata.name}.`, 'Rename the skill and its directory to a name not reserved by a built-in command or alias.'))
    for (const script of invokedScripts(skill.instructions)) { const p = scriptProblem(doc, root, script, realRoots, bundleHasScripts); if (p) findings.push(p) }
  }
  const bundledRoot = resolve(options.bundledRoot ?? BUNDLED_SKILLS_DIRECTORY)
  for (const [name, paths] of names) {
    if (paths.size < 2) continue
    const list = [...paths], bundled = list.filter(p => isStrictDescendant(bundledRoot, resolve(p))), own = list.filter(p => !bundled.includes(p))
    if (bundled.length === 1 && own.length === 1) {
      findings.push(finding('skill-overrides-bundled', 'info', own[0]!, `Skill '${name}' overrides the bundled skill at ${bundled[0]}. Discovery uses this copy.`, 'Nothing to do if the override is intentional. To use the bundled version instead, remove or rename this copy.')); continue
    }
    const published = list.filter(isProjectSkillPath)
    if (published.length === 1 && list.length === 2 && new Set(list.map(p => contents.get(p))).size === 1) {
      findings.push(finding('skill-published-copy', 'info', published[0]!, `Skill '${name}' is published to this project unchanged from ${list.find(p => p !== published[0])}. Discovery loads it once, from the project.`, 'Nothing to do. /xerxes-sync keeps the two copies in step.')); continue
    }
    for (const path of list) findings.push(finding('skill-name-duplicate', 'warn', path, `Skill '${name}' occurs in multiple sources: ${list.join(', ')}. Discovery only keeps the first source.`, 'Give each skill a distinct name or explicitly remove the unintended duplicate from discovery roots.'))
  }
  if (options.knownToolNames !== undefined) {
    const knownList = [...options.knownToolNames], reCache = new Map<string, RegExp>()
    for (const agent of options.agents ?? []) {
      for (const tool of new Set([...(agent.tools ?? []), ...(agent.allowedTools ?? []), ...(agent.allowed_tools ?? [])])) {
        if (tool === '*' || options.knownToolNames.has(tool)) continue
        if (tool.includes('*')) {
          let re = reCache.get(tool); if (!re) { re = new RegExp(`^${tool.split('*').map(p => p.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('.*')}$`); reCache.set(tool, re) }
          if (knownList.some(n => re!.test(n))) continue
        }
        findings.push(finding('agent-tool-unknown', 'warn', agent.path ?? `${agent.source ?? 'agent'}:${agent.name ?? 'unnamed'}`, `Agent${agent.name ? ` '${agent.name}'` : ''} declares tool '${tool}', which is not registered in the supplied known-tool set.`, 'Correct the tool name or register its host/plugin implementation before using this agent.'))
      }
    }
  }
  return findings
}

/** Read all discovered sources in parallel without executing any skill, script, or agent. */
export async function lintDiscoveredHarness(skills: readonly Skill[], options: DiscoveredHarnessLintOptions = {}): Promise<HarnessLintFinding[]> {
  const paths = [...new Set([...skills.map(s => s.sourcePath), ...(options.additionalPaths ?? [])])], docs: HarnessSkillDocument[] = [], unreadable: HarnessLintFinding[] = []
  await Promise.all(paths.map(async path => {
    try { docs.push({ path, content: await readFile(path, 'utf8') }) }
    catch (error) { unreadable.push(finding('document-unreadable', 'fail', path, errorMessage(error), 'Make this SKILL.md readable or remove its stale discovery entry.')) }
  }))
  return [...lintHarness(docs, options), ...unreadable]
}

/** Group every finding by source path with no preview limits or dropped rows. */
export function renderLintReport(findings: readonly HarnessLintFinding[]): string {
  if (!findings.length) return 'Harness lint: no problems found.'
  const grouped = new Map<string, HarnessLintFinding[]>(); let failures = 0, warnings = 0
  for (const f of findings) {
    if (f.severity === 'fail') failures += 1; else if (f.severity === 'warn') warnings += 1
    const list = grouped.get(f.path) ?? []; list.push(f); grouped.set(f.path, list)
  }
  const notes = findings.length - failures - warnings
  return [
    `Harness lint: ${failures} failure(s), ${warnings} warning(s)${notes ? `, ${notes} note(s)` : ''}.`,
    ...[...grouped].map(([path, group]) => [path, ...group.map(f => `  - [${f.severity}] ${f.code}: ${f.message}\n    Fix: ${f.fixHint}`)].join('\n')),
  ].join('\n\n')
}

function scriptProblem(doc: HarnessSkillDocument, root: string, script: string, realRoots: Map<string, string>, bundleHasScripts: (r: string) => boolean): HarnessLintFinding | undefined {
  const target = resolve(root, script), fix = 'Ship the referenced helper inside this skill bundle or change the instruction to an installed, contained script path.'
  if (!isStrictDescendant(root, target)) return finding('script-escapes-root', 'fail', doc.path, `Invoked script '${script}' resolves outside the skill bundle.`, fix)
  if (doc.bundleFiles?.some(f => resolve(root, f) === target)) return undefined
  if (doc.bundleFiles === undefined || doc.includeInstalledFiles) {
    try {
      let cRoot = realRoots.get(root); if (cRoot === undefined) { cRoot = realpathSync(root); realRoots.set(root, cRoot) }
      const cTarget = realpathSync(target)
      if (!isStrictDescendant(cRoot, cTarget)) return finding('script-escapes-root', 'fail', doc.path, `Invoked script '${script}' links outside the skill bundle.`, fix)
      if (statSync(cTarget).isFile()) return undefined
    } catch (error) { if (!isMissingFileError(error)) return finding('script-unreadable', 'fail', doc.path, `Cannot inspect invoked script '${script}': ${errorMessage(error)}`, fix) }
  }
  if (doc.bundleFiles === undefined && !bundleHasScripts(root)) {
    return finding('script-missing', 'warn', doc.path, `Invoked script '${script}' is not in this skill bundle, which ships no scripts/ folder; if it is a path in the user's project, say so in the instructions.`, 'Ship the helper under scripts/ in this bundle, or make clear the path belongs to the project being worked on.')
  }
  return finding('script-missing', 'fail', doc.path, `Invoked script '${script}' is not shipped as a regular file in this skill bundle.`, fix)
}

function invokedScripts(instructions: string): Set<string> {
  const scripts = new Set<string>()
  for (const line of instructions.split(/\r?\n/)) {
    const tokens = [...line.matchAll(TOKEN_RE)].map(m => ({ value: (m[1] ?? m[2] ?? m[3] ?? '').replace(/[.,:;]+$/u, ''), offset: m.index }))
    for (let i = 0; i < tokens.length; i += 1) {
      const { value: token, offset } = tokens[i]!, prefix = line.slice(0, offset), cmdPos = CMD_PREFIX.test(prefix)
      if (cmdPos && isRelPath(token) && BUNDLE_SCRIPT.test(token)) scripts.add(token)
      if (!INTERPRETER.test(token) || !(cmdPos || /`$/u.test(prefix))) continue
      let argIdx = i + 1; while (tokens[argIdx]?.value.startsWith('-') || ['run', 'exec', '--'].includes(tokens[argIdx]?.value ?? '')) argIdx += 1
      const arg = tokens[argIdx]?.value
      if (arg && isRelPath(arg) && BUNDLE_SCRIPT.test(arg) && SCRIPT_EXT.test(arg)) scripts.add(arg)
    }
  }
  return scripts
}
