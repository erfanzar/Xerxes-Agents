// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { SkillCandidate } from './model.js'
import { DEFAULT_SKILL_VERSION, SkillProposalDrafter, type SkillDraftRefinerPort, type SkillProposal, type SkillProposalDraftOptions } from './proposal.js'

export const DEFAULT_SKILL_DRAFT_VERSION = DEFAULT_SKILL_VERSION
export interface SkillDraftPersistence { readonly location: string }
export interface SkillDraftStorePort { persist(input: { readonly proposal: SkillProposal }): SkillDraftPersistence | Promise<SkillDraftPersistence> }
export interface SkillDrafterOptions { readonly refiner?: SkillDraftRefinerPort; readonly proposalDrafter?: SkillProposalDrafter; readonly store?: SkillDraftStorePort }
export interface SkillDraftOptions extends SkillProposalDraftOptions { readonly persist?: boolean }
export interface SkillDraftResult { readonly markdown: string; readonly persisted: boolean; readonly persistence?: SkillDraftPersistence; readonly proposal: SkillProposal }

export class SkillDrafter {
  private readonly proposalDrafter: SkillProposalDrafter; private readonly store: SkillDraftStorePort | undefined

  constructor(options: SkillDrafterOptions = {}) {
    if (options.proposalDrafter && options.refiner) throw new TypeError('provide either proposalDrafter or refiner, not both')
    this.proposalDrafter = options.proposalDrafter ?? new SkillProposalDrafter(options.refiner === undefined ? {} : { refiner: options.refiner })
    this.store = options.store
  }

  async draft(candidate: SkillCandidate, options: SkillDraftOptions = {}): Promise<SkillDraftResult> {
    const initial = this.proposalDrafter.create(candidate, {
      ...(options.description === undefined ? {} : { description: options.description }),
      ...(options.name === undefined ? {} : { name: options.name }),
      ...(options.tags === undefined ? {} : { tags: options.tags }),
      ...(options.version === undefined ? {} : { version: options.version }),
    })
    let proposal: SkillProposal
    try { proposal = await this.proposalDrafter.refine(initial) } catch { proposal = { ...initial, refinement: 'rejected' } }
    if (options.persist === false || !this.store) return { proposal, markdown: proposal.markdown, persisted: false }
    const persistence = await this.store.persist({ proposal })
    if (!persistence.location.trim()) throw new TypeError('skill draft store returned an empty location')
    return { proposal, markdown: proposal.markdown, persisted: true, persistence }
  }
}

export const renderSkillTemplate = (candidate: SkillCandidate, options: SkillProposalDraftOptions = {}): string =>
  new SkillProposalDrafter().create(candidate, options).markdown
