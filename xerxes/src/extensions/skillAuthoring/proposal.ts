// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { SkillCandidate, ToolArguments } from './model.js'

export const DEFAULT_SKILL_VERSION = '0.1.0'
export type SkillRefinementStatus = 'applied' | 'none' | 'rejected'

export interface SkillProposal {
  readonly candidate: SkillCandidate; readonly description: string; readonly markdown: string; readonly name: string
  readonly refinement: SkillRefinementStatus; readonly requiredTools: readonly string[]; readonly tags: readonly string[]; readonly version: string
}
export interface SkillProposalDraftOptions { readonly description?: string; readonly name?: string; readonly tags?: readonly string[]; readonly version?: string }
export interface SkillDraftRefinerPort { refine(input: { readonly proposal: SkillProposal }): string | undefined | Promise<string | undefined> }

export class SkillProposalDrafter {
  private readonly refiner: SkillDraftRefinerPort | undefined
  constructor(options: { readonly refiner?: SkillDraftRefinerPort } = {}) { this.refiner = options.refiner }

  create(candidate: SkillCandidate, options: SkillProposalDraftOptions = {}): SkillProposal {
    const name = slugify(options.name ?? (candidate.userPrompt || candidate.signature()))
    const rawDesc = (options.description ?? (candidate.userPrompt.trim() || 'Auto-authored skill from tool sequence.')).trim()
    const description = rawDesc.length <= 200 ? rawDesc : `${rawDesc.slice(0, 197)}...`
    const tags = Object.freeze([...(options.tags ?? candidate.uniqueTools)])
    const requiredTools = Object.freeze([...candidate.uniqueTools])
    const version = options.version ?? DEFAULT_SKILL_VERSION
    return { candidate, name, description, version, tags, requiredTools, markdown: renderSkillProposalMarkdown(candidate, { name, description, version, tags, requiredTools }), refinement: 'none' }
  }

  async refine(proposal: SkillProposal): Promise<SkillProposal> {
    if (!this.refiner) return proposal
    const markdown = await this.refiner.refine({ proposal })
    const normalized = typeof markdown === 'string' ? markdown.trim() : ''
    const valid = normalized.startsWith('---')
      && ['# When to use', '# Procedure', '# Verification'].every(s => normalized.includes(s))
      && proposal.candidate.successfulEvents.every(e => normalized.includes(e.toolName))
    return valid ? { ...proposal, markdown: `${markdown!.trimEnd()}\n`, refinement: 'applied' } : { ...proposal, refinement: 'rejected' }
  }
}

const yamlList = (values: readonly string[]): string => `[${values.map(v => JSON.stringify(v)).join(', ')}]`

function safeValue(key: string, value: unknown): string {
  if (/(api.?key|authorization|credential|password|secret|token)/i.test(key)) return '[redacted]'
  let text: string | undefined
  try { text = typeof value === 'string' ? value : JSON.stringify(value) } catch { text = undefined }
  const normalized = (text ?? String(value)).replace(/\s+/g, ' ')
  return normalized.length <= 30 ? normalized : `${normalized.slice(0, 27)}...`
}

const summarizeArguments = (args: ToolArguments): string => {
  const entries = Object.entries(args)
  return entries.length ? entries.map(([k, v]) => `${k}=${safeValue(k, v)}`).join(', ') : '(no args)'
}

const safeFailure = (value: string): string => value
  .replace(/\b(api[_-]?key|token|password)\b\s*(?::|=|\s)\s*['"]?([A-Za-z0-9._-]{8,})/gi, '$1=[redacted]')
  .replace(/\b(authorization\s*:\s*bearer)\s+([A-Za-z0-9._-]+)/gi, '$1=[redacted]')
  .replace(/\bsk-[A-Za-z0-9_-]{16,}\b/g, '[redacted]')
  .replace(/\s+/g, ' ').slice(0, 120)

export function renderSkillProposalMarkdown(
  candidate: SkillCandidate,
  metadata: { readonly description: string; readonly name: string; readonly requiredTools: readonly string[]; readonly tags: readonly string[]; readonly version: string },
): string {
  const frontmatter = ['---', `name: ${metadata.name}`, `description: ${JSON.stringify(metadata.description)}`, `version: ${metadata.version}`, `tags: ${yamlList(metadata.tags)}`, `required_tools: ${yamlList(metadata.requiredTools)}`, '---'].join('\n')
  const when = candidate.userPrompt.trim() ? `Apply this skill for tasks similar to: ${candidate.userPrompt.trim().slice(0, 240)}` : 'Apply this skill when the observed tool sequence matches the current task.'
  const procedure = candidate.successfulEvents.map((e, i) => `${i + 1}. **${e.toolName}** — ${summarizeArguments(e.arguments)}`)
  const pitfalls = [
    ...candidate.events.filter(e => e.status !== 'success').map(e => `- ${e.toolName} may fail with ${safeFailure(e.errorMessage ?? e.errorType ?? e.status)}`),
    ...candidate.events.filter(e => e.retryOf !== undefined).map(e => `- ${e.toolName} was retried in this run; expect transient failures.`),
  ]
  const verification = [
    `After running the procedure, invoke these tools in order: ${candidate.signature()}`,
    `Total successful calls expected: ${candidate.successfulEvents.length}.`,
    ...(candidate.finalResponse.trim() ? [`Reference final response: ${candidate.finalResponse.trim().replace(/\s+/g, ' ').slice(0, 160)}`] : []),
  ]
  return [frontmatter, `# When to use\n\n${when}`, `# Procedure\n\n${procedure.length ? procedure.join('\n') : 'No successful calls were observed.'}`, ...(pitfalls.length ? [`# Pitfalls\n\n${pitfalls.join('\n')}`] : []), `# Verification\n\n${verification.join('\n')}`].join('\n\n') + '\n'
}

export const slugify = (text: string): string =>
  text.trim().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40).replace(/-+$/g, '') || 'skill'
