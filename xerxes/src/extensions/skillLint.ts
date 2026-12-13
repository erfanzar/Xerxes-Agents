// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lstatSync, realpathSync } from 'node:fs'
import { readFile, realpath } from 'node:fs/promises'
import { basename, dirname, isAbsolute, resolve } from 'node:path'

import { errorMessage } from '../core/parse.js'
import type { Diagnosis, DiagnosisSeverity } from '../runtime/doctor.js'
import { FORBIDDEN_FRONTMATTER_KEYS, isStrictDescendant, parseSkillMarkdown, SKILL_FRONTMATTER_KEYS, skillInstructionsAreSafe, type Skill } from './skills.js'

export interface SkillLintReport { readonly diagnoses: readonly Diagnosis[]; readonly ok: boolean; readonly path: string }

const FRONTMATTER_PATTERN = /^---\s*\r?\n([\s\S]*?)\r?\n---\s*\r?\n?([\s\S]*)$/
const BLOCK_SCALAR_PATTERN = /^[|>][+-]?\d*$/u
const MISREAD = 'this line parses to something other than what you wrote'
const canonicalCache = new Map<string, { readonly ino: number; readonly mtimeMs: number; readonly real: string }>()

const fail = (name: string, message: string, fixHint: string): Diagnosis => {
  const severity: DiagnosisSeverity = 'fail'
  return Object.freeze({ name, severity, message, fixHint })
}

const buildReport = (path: string, diagnoses: Diagnosis[]): SkillLintReport => {
  if (!diagnoses.length) diagnoses.push({ name: 'skill-lint', severity: 'ok', message: `${path} parses exactly as written`, fixHint: '' })
  return Object.freeze({ diagnoses: Object.freeze(diagnoses), ok: !diagnoses.some(d => d.severity === 'fail'), path })
}

const checkEscape = (skillRoot: string, resource: string, canonicalRoot: string | undefined, canonicalTarget: string | undefined): string | undefined => {
  if (isAbsolute(resource)) return 'is absolute and therefore outside the skill root'
  const target = resolve(skillRoot, resource)
  if (!isStrictDescendant(skillRoot, target)) return `resolves to ${target}, outside the skill root`
  if (canonicalRoot !== undefined && canonicalTarget !== undefined && !isStrictDescendant(canonicalRoot, canonicalTarget)) {
    return `links to ${canonicalTarget}, outside the skill root`
  }
  return undefined
}

export function lintSkillMarkdown(content: string, sourcePath: string): SkillLintReport {
  const { diagnoses, skill } = lintSyntaxAndMetadata(content, sourcePath)
  if (skill && skill.metadata.resources.length) {
    const skillRoot = dirname(resolve(sourcePath)), canonicalRoot = canonicalPathSync(skillRoot)
    for (const resource of skill.metadata.resources) {
      const target = isAbsolute(resource) ? undefined : resolve(skillRoot, resource)
      const escape = checkEscape(skillRoot, resource, canonicalRoot, target && canonicalRoot ? canonicalPathSync(target) : undefined)
      if (escape !== undefined) diagnoses.push(fail('resource-escapes-root', `declared resource '${resource}' ${escape}`, "Declare only paths below the skill's own directory."))
    }
  }
  return buildReport(sourcePath, diagnoses)
}

export async function lintSkillFile(path: string): Promise<SkillLintReport> {
  let content: string
  try { content = await readFile(path, 'utf8') } catch (error) {
    return Object.freeze({ diagnoses: Object.freeze([fail('document-unreadable', errorMessage(error), 'Point the linter at a readable SKILL.md file.')]), ok: false, path })
  }
  const { diagnoses, skill } = lintSyntaxAndMetadata(content, path)
  if (skill && skill.metadata.resources.length) {
    const skillRoot = dirname(resolve(path)), canonicalRoot = await realpath(skillRoot).catch(() => undefined)
    for (const resource of skill.metadata.resources) {
      const target = isAbsolute(resource) ? undefined : resolve(skillRoot, resource)
      const canonicalTarget = target && canonicalRoot ? await realpath(target).catch(() => undefined) : undefined
      const escape = checkEscape(skillRoot, resource, canonicalRoot, canonicalTarget)
      if (escape !== undefined) diagnoses.push(fail('resource-escapes-root', `declared resource '${resource}' ${escape}`, "Declare only paths below the skill's own directory."))
    }
  }
  return buildReport(path, diagnoses)
}

function lintSyntaxAndMetadata(content: string, sourcePath: string): { readonly diagnoses: Diagnosis[]; readonly skill: Skill | undefined } {
  const diagnoses: Diagnosis[] = []
  let skill: Skill | undefined
  try { skill = parseSkillMarkdown(content, sourcePath) } catch (error) {
    diagnoses.push(fail('document-unparsable', errorMessage(error), 'A skill document must be frontmatter followed by instructions, with no wrapper text.'))
  }
  const frontmatter = content.match(FRONTMATTER_PATTERN)
  if (!frontmatter) {
    diagnoses.push(fail('frontmatter-missing', "the document has no '---' frontmatter block, so every field falls back to a default", "Open the file with '---', one 'key: value' per line, then a closing '---'."))
  } else diagnoses.push(...lintFrontmatterBlock(frontmatter[1] ?? ''))
  if (skill) {
    const skillRoot = dirname(resolve(sourcePath))
    if (skill.nameFromDirectory) {
      diagnoses.push(fail('name-missing', `no 'name:' was declared, so the skill is registered as '${skill.metadata.name}' after its directory`, "Declare 'name:' explicitly; a typo'd key otherwise yields a skill under an unexpected name."))
    } else if (skill.metadata.name !== basename(skillRoot)) {
      diagnoses.push(fail('name-directory-mismatch', `'name: ${skill.metadata.name}' disagrees with the directory '${basename(skillRoot)}'`, 'Rename the directory or the skill so activation and installation agree.'))
    }
    if (!skill.metadata.description) {
      diagnoses.push(fail('description-missing', "no 'description:' was declared, so the skill index lists it as 'No description'", 'Describe in one line when this skill should be used.'))
    }
    if (!skillInstructionsAreSafe(skill)) {
      diagnoses.push(fail('instructions-injection', 'the instruction body is flagged by the prompt-injection scan, so discovery will drop this skill', 'Rewrite the flagged passage; instructions that read as overrides never reach a model.'))
    }
  }
  return { diagnoses, skill }
}

function lintFrontmatterBlock(block: string): Diagnosis[] {
  const diagnoses: Diagnosis[] = [], seenKeys = new Set<string>()
  let listKey: string | undefined, lineNumber = 0
  for (const rawLine of block.split(/\r?\n/)) {
    lineNumber += 1
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    const at = `frontmatter line ${lineNumber}`
    if (line.startsWith('- ')) {
      const item = line.slice(2).trim()
      if (listKey === undefined) diagnoses.push(fail('frontmatter-list-item-without-key', `${at} is a list item with no key above it, so it is dropped: - ${item}`, "Put 'key:' on its own line directly above the list."))
      else if (/:(?:\s|$)/u.test(item)) diagnoses.push(fail('frontmatter-nested-mapping', `${at} puts a mapping inside the '${listKey}' list, but ${MISREAD}: the whole line becomes one string`, 'List entries must be plain scalars.'))
      continue
    }
    const sepIndex = line.indexOf(':')
    if (sepIndex < 0) {
      diagnoses.push(fail('frontmatter-unparsed-line', `${at} has no ':' and is not a '- ' list item, so it is dropped entirely: ${line}`, "Write 'key: value', or prefix the line with '- ' to extend the list above it."))
      listKey = undefined; continue
    }
    const key = line.slice(0, sepIndex).trim(), value = line.slice(sepIndex + 1).trim()
    if (rawLine.length !== rawLine.trimStart().length) {
      diagnoses.push(fail('frontmatter-nested-mapping', `${at} is indented under another key, but ${MISREAD}: '${key}' becomes a top-level field`, "Flatten the mapping to top-level 'key: value' lines or a '- ' list."))
      listKey = undefined; continue
    }
    if (FORBIDDEN_FRONTMATTER_KEYS.has(key)) {
      diagnoses.push(fail('frontmatter-forbidden-key', `${at} sets the reserved key '${key}', which is discarded without a word`, 'Remove the key; prototype-shaped names can never become skill metadata.'))
      listKey = undefined; continue
    }
    if (!SKILL_FRONTMATTER_KEYS.has(key)) {
      diagnoses.push(fail('frontmatter-unknown-key', `${at} sets '${key}', which no skill field reads, so its value is lost`, `Use one of: ${[...SKILL_FRONTMATTER_KEYS].sort().join(', ')}.`))
      listKey = undefined; continue
    }
    if (seenKeys.has(key)) diagnoses.push(fail('frontmatter-duplicate-key', `${at} repeats '${key}'; the last occurrence silently wins`, 'Keep one definition per key.'))
    seenKeys.add(key)
    if (BLOCK_SCALAR_PATTERN.test(value)) diagnoses.push(fail('frontmatter-block-scalar', `${at} opens a block scalar for '${key}', but ${MISREAD}: '${key}' becomes the literal '${value}'`, 'Collapse the value onto one line, or move the prose into the instruction body.'))
    else if (value.startsWith('[') && !value.endsWith(']')) diagnoses.push(fail('frontmatter-multiline-list', `${at} opens a '${key}' list that does not close on the same line, and ${MISREAD}`, "Keep '[a, b]' on one line, or use '- ' items on the following lines."))
    listKey = value ? undefined : key
  }
  return diagnoses
}

function canonicalPathSync(path: string): string | undefined {
  let st
  try { st = lstatSync(path) } catch { canonicalCache.delete(path); return undefined }
  if (!st.isSymbolicLink()) {
    const cached = canonicalCache.get(path)
    if (cached && cached.ino === st.ino && cached.mtimeMs === st.mtimeMs) return cached.real
  }
  try {
    const real = realpathSync(path)
    if (!st.isSymbolicLink()) {
      if (canonicalCache.size >= 256) { const first = canonicalCache.keys().next().value; if (first !== undefined) canonicalCache.delete(first) }
      canonicalCache.set(path, { ino: st.ino, mtimeMs: st.mtimeMs, real })
    }
    return real
  } catch { return undefined }
}
