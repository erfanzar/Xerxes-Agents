// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { SkillTelemetry } from './lifecycle.js'
import { ToolSequenceTracker, type SkillCandidate, type ToolCallEvent, type ToolCallInput } from './model.js'
import { SkillProposalDrafter, type SkillProposal } from './proposal.js'
import { SkillAuthoringConfig, SkillAuthoringTrigger, type SkillAuthoringConfigOptions, type SkillAuthoringDecision, type SkillCatalogPort } from './trigger.js'
import { SkillVerifier, type VerificationResult, type VerificationStep } from './verifier.js'

export interface SkillProposalPersistence { readonly id: string; readonly location?: string }
export interface SkillProposalStorePort { persist(input: { readonly proposal: SkillProposal; readonly verificationSteps: readonly VerificationStep[] }): Promise<SkillProposalPersistence> }
export interface SkillAuthoringObserverPort { proposalPersisted(input: { readonly candidate: SkillCandidate; readonly persistence: SkillProposalPersistence; readonly proposal: SkillProposal }): void | Promise<void> }
export type AuthoringStatus = 'failed' | 'persisted' | 'proposed' | 'skipped'

export interface AuthoringResult {
  readonly authored: boolean; readonly candidate: SkillCandidate; readonly decision: SkillAuthoringDecision
  readonly persistence?: SkillProposalPersistence; readonly proposal?: SkillProposal; readonly reason: string
  readonly status: AuthoringStatus; readonly verification?: VerificationResult; readonly verificationSteps?: readonly VerificationStep[]
}

export interface SkillSuggestion {
  readonly description: string; readonly skillName: string; readonly sourcePath: string
  readonly toolCount: number; readonly uniqueTools: readonly string[]; readonly version: string
}
export interface SkillSuggestionTurn { readonly finalResponse?: string; readonly toolCalls: readonly ToolCallInput[]; readonly userPrompt?: string }
export interface SkillSuggestionOptions { readonly sourcePath?: string }

export const SKILL_SUGGESTION_KEYWORDS = /\b(?:again|always|every ?time|next time|each time|repeat|reuse|routine|workflow|procedure|playbook|runbook|checklist|process|pipeline|whenever|the usual|standard way)\b/i

export interface SkillAuthoringPipelineOptions {
  readonly catalog?: SkillCatalogPort; readonly config?: SkillAuthoringConfig | SkillAuthoringConfigOptions
  readonly drafter?: SkillProposalDrafter; readonly observer?: SkillAuthoringObserverPort
  readonly proposalStore?: SkillProposalStorePort; readonly telemetry?: SkillTelemetry
  readonly tracker?: ToolSequenceTracker; readonly verifier?: SkillVerifier
}

const errorKind = (error: unknown): string => (error instanceof Error && error.name ? error.name : 'unknown error')

export class SkillAuthoringPipeline {
  readonly drafter: SkillProposalDrafter; readonly tracker: ToolSequenceTracker
  readonly trigger: SkillAuthoringTrigger; readonly verifier: SkillVerifier
  private readonly observer: SkillAuthoringObserverPort | undefined
  private readonly proposalStore: SkillProposalStorePort | undefined
  private readonly telemetry: SkillTelemetry | undefined

  constructor(options: SkillAuthoringPipelineOptions = {}) {
    this.tracker = options.tracker ?? new ToolSequenceTracker()
    this.trigger = new SkillAuthoringTrigger({
      ...(options.catalog === undefined ? {} : { catalog: options.catalog }),
      ...(options.config === undefined ? {} : { config: options.config }),
    })
    this.drafter = options.drafter ?? new SkillProposalDrafter()
    this.verifier = options.verifier ?? new SkillVerifier()
    this.proposalStore = options.proposalStore; this.observer = options.observer; this.telemetry = options.telemetry
  }

  beginTurn(options: { readonly agentId?: string; readonly turnId?: string; readonly userPrompt?: string } = {}): void { this.tracker.beginTurn(options) }
  recordCall(input: ToolCallInput): ToolCallEvent { return this.tracker.recordCall(input) }
  onTurnEnd(finalResponse = ''): Promise<AuthoringResult> { return this.endTurn(finalResponse) }

  async suggest(turns: readonly SkillSuggestionTurn[], options: SkillSuggestionOptions = {}): Promise<SkillSuggestion | undefined> {
    let totalCalls = 0
    for (const turn of turns) totalCalls += turn.toolCalls.length
    if (totalCalls < this.trigger.config.minToolCalls) return undefined
    const userPrompt = turns.map(t => t.userPrompt ?? '').filter(Boolean).join('\n')
    if (!SKILL_SUGGESTION_KEYWORDS.test(userPrompt)) return undefined

    const replay = new ToolSequenceTracker()
    replay.beginTurn({ userPrompt })
    let candidate: SkillCandidate
    try {
      for (const turn of turns) for (const call of turn.toolCalls) replay.recordCall(call)
      candidate = replay.endTurn(turns.at(-1)?.finalResponse ?? '')
    } catch { return undefined }
    if (!this.trigger.evaluate(candidate).eligible) return undefined
    try {
      const proposal = await this.drafter.refine(this.drafter.create(candidate))
      if (!this.verifier.verify(this.verifier.generate(candidate), candidate).passed) return undefined
      return { description: proposal.description, skillName: proposal.name, sourcePath: options.sourcePath ?? '', toolCount: candidate.events.length, uniqueTools: candidate.uniqueTools, version: proposal.version }
    } catch { return undefined }
  }

  async endTurn(finalResponse = ''): Promise<AuthoringResult> {
    const candidate = this.tracker.endTurn(finalResponse), decision = this.trigger.evaluate(candidate)
    if (!decision.eligible) return { candidate, decision, authored: false, status: 'skipped', reason: decision.reason }

    let proposal: SkillProposal, verificationSteps: VerificationStep[], verification: VerificationResult
    try {
      proposal = await this.drafter.refine(this.drafter.create(candidate))
      verificationSteps = this.verifier.generate(candidate)
      verification = this.verifier.verify(verificationSteps, candidate)
    } catch (error) {
      return { candidate, decision, authored: false, status: 'failed', reason: `proposal preparation failed: ${errorKind(error)}` }
    }
    const base = { candidate, decision, proposal, verificationSteps, verification }
    if (!verification.passed) return { ...base, authored: false, status: 'failed', reason: 'generated verification did not validate the observed candidate' }
    if (!this.proposalStore) return { ...base, authored: false, status: 'proposed', reason: '' }

    let persistence: SkillProposalPersistence
    try {
      persistence = await this.proposalStore.persist({ proposal, verificationSteps })
      if (!persistence.id.trim()) throw new TypeError('proposal store returned an empty persistence id')
    } catch (error) {
      return { ...base, authored: false, status: 'failed', reason: `proposal persistence failed: ${errorKind(error)}` }
    }
    try { this.telemetry?.recordAuthored({ skillName: proposal.name, version: proposal.version }) } catch { /* non-fatal */ }
    try { await this.observer?.proposalPersisted({ candidate, proposal, persistence }) } catch { /* non-fatal */ }
    return { ...base, persistence, authored: true, status: 'persisted', reason: '' }
  }
}
