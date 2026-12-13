// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { nonNegativeInteger } from '../../core/parse.js'
import type { SkillCandidate } from './model.js'
import { SkillProposalDrafter, type SkillDraftRefinerPort, type SkillProposal } from './proposal.js'

export interface SkillDocumentStorePort {
  backup?(input: { readonly location: string; readonly markdown: string; readonly maxBackups: number; readonly version: string }): string | undefined | Promise<string | undefined>
  read(location: string): string | undefined | Promise<string | undefined>
  write(input: { readonly location: string; readonly markdown: string }): void | Promise<void>
}
export interface ImprovementResult {
  readonly backupLocation?: string; readonly improved: boolean; readonly newVersion: string
  readonly oldVersion: string; readonly reason: string; readonly skillLocation?: string
}
export interface SkillImproverOptions { readonly documents: SkillDocumentStorePort; readonly refiner?: SkillDraftRefinerPort; readonly proposalDrafter?: SkillProposalDrafter }
export interface ImproveSkillOptions { readonly maxBackups?: number }

const failed = (reason: string, oldVersion = '', newVersion = ''): ImprovementResult => ({ improved: false, oldVersion, newVersion, reason })

export class SkillImprover {
  private readonly documents: SkillDocumentStorePort; private readonly proposalDrafter: SkillProposalDrafter
  constructor(options: SkillImproverOptions) {
    if (options.proposalDrafter && options.refiner) throw new TypeError('provide either proposalDrafter or refiner, not both')
    this.documents = options.documents
    this.proposalDrafter = options.proposalDrafter ?? new SkillProposalDrafter(options.refiner === undefined ? {} : { refiner: options.refiner })
  }

  async improve(skillLocation: string, candidate: SkillCandidate, options: ImproveSkillOptions = {}): Promise<ImprovementResult> {
    const location = skillLocation.trim()
    if (!location) throw new TypeError('skillLocation must not be empty')
    const maxBackups = nonNegativeInteger(options.maxBackups ?? 5, 'maxBackups')

    let oldMarkdown: string | undefined
    try { oldMarkdown = await this.documents.read(location) } catch { return failed('failed to read existing SKILL.md') }
    if (oldMarkdown === undefined) return failed(`missing skill at ${location}`)

    const oldVersion = extractSkillVersion(oldMarkdown) ?? '0.1.0', newVersion = bumpPatchVersion(oldVersion)
    const segments = location.replace(/\\/g, '/').split('/').filter(Boolean)
    const name = extractSkillName(oldMarkdown) ?? segments.at(-2) ?? segments.at(-1)?.replace(/\.[^.]+$/, '') ?? 'skill'

    let proposal: SkillProposal, backupLocation: string | undefined
    try { proposal = await this.proposalDrafter.refine(this.proposalDrafter.create(candidate, { name, version: newVersion })) } catch { return failed('skill draft preparation failed', oldVersion, newVersion) }
    try { backupLocation = await this.documents.backup?.({ location, markdown: oldMarkdown, maxBackups, version: oldVersion }) } catch { return failed('failed to create SKILL.md backup', oldVersion, newVersion) }
    try { await this.documents.write({ location, markdown: proposal.markdown }) } catch { return failed('failed to write SKILL.md', oldVersion, newVersion) }
    return { improved: true, oldVersion, newVersion, reason: '', skillLocation: location, ...(backupLocation === undefined ? {} : { backupLocation }) }
  }
}

export function bumpPatchVersion(version: string): string {
  const m = /^(\d+)\.(\d+)\.(\d+)/.exec(version.trim())
  return m?.[1] !== undefined && m[2] !== undefined && m[3] !== undefined ? `${m[1]}.${m[2]}.${(BigInt(m[3]) + 1n).toString()}` : '0.1.1'
}

const extractField = (markdown: string, key: string): string | undefined =>
  new RegExp(`^${key}:\\s*(.+?)\\s*$`, 'm').exec(markdown)?.[1]?.trim().replace(/^(?:"([\s\S]*)"|'([\s\S]*)')$/, '$1$2').trim() || undefined
export const extractSkillName = (markdown: string): string | undefined => extractField(markdown, 'name')
export const extractSkillVersion = (markdown: string): string | undefined => extractField(markdown, 'version')
