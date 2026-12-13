// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Lesson } from '../../memory/lessons.js'
import type { ReflectionProposal, StoredReflectionProposal } from '../../runtime/reflection.js'
import { isPlainObject } from '../../client/wireSchema.js'
import { record, records, text } from './desktopRpc.js'

export type { Lesson, ReflectionProposal, StoredReflectionProposal }
export type LearningTarget = 'proposal' | 'lesson'
export type LearningAction = 'approve' | 'reject' | 'rollback'
export interface LearningCounts { readonly pending_proposals: number; readonly pending_lessons: number }
export interface LearningList { readonly workspace: string; readonly proposals: readonly StoredReflectionProposal[]; readonly lessons: readonly Lesson[]; readonly counts: LearningCounts }
export interface LearningResult { readonly report: string; readonly error: string }
export interface ReflectionNotice { readonly id: string; readonly kind: ReflectionProposal['kind']; readonly target: string; readonly rationale: string; readonly evidence_count: number }

const KIND_LABELS: Record<ReflectionProposal['kind'], string> = { skill_create: 'New skill', skill_update: 'Skill update', agent_update: 'Agent update', plugin_idea: 'Plugin idea' }
const PROPOSAL_STATUSES = new Set(['pending', 'applying', 'applied', 'failed', 'rejected', 'acknowledged'])
const isKind = (v: unknown): v is ReflectionProposal['kind'] => typeof v === 'string' && v in KIND_LABELS
const isCount = (v: unknown): v is number => typeof v === 'number' && Number.isSafeInteger(v) && v >= 0
const hasText = (v: unknown): v is string => typeof v === 'string' && v.trim().length > 0

export const proposalKindLabel = (kind: ReflectionProposal['kind']): string => KIND_LABELS[kind]

export function learningCounts(value: unknown): LearningCounts {
  const r = record(value)
  if (!isCount(r.pending_proposals) || !isCount(r.pending_lessons)) throw new Error('Invalid learned-item counts from the runtime.')
  return { pending_proposals: r.pending_proposals, pending_lessons: r.pending_lessons }
}

export function reflectionNotice(value: unknown): ReflectionNotice | null {
  if (!isPlainObject(value)) return null
  if (!hasText(value.id) || !isKind(value.kind) || !hasText(value.target) || !hasText(value.rationale) || !isCount(value.evidence_count)) return null
  return { id: value.id, kind: value.kind, target: value.target, rationale: value.rationale, evidence_count: value.evidence_count }
}

function readProposal(value: unknown): StoredReflectionProposal {
  const r = record(value), p = record(r.proposal)
  const content = p.kind === 'agent_update' ? record(p.agent) : p.kind === 'plugin_idea' ? record(p.plugin) : record(p.skill)
  if (!hasText(r.id) || !hasText(r.workspace) || !PROPOSAL_STATUSES.has(text(r.status))
    || typeof r.createdAt !== 'number' || !Number.isFinite(r.createdAt) || typeof r.updatedAt !== 'number' || !Number.isFinite(r.updatedAt)
    || !isKind(p.kind) || !hasText(p.target) || !hasText(p.rationale)
    || !Array.isArray(p.evidence) || !p.evidence.every(l => typeof l === 'string')
    || (p.kind === 'agent_update' ? !hasText(content.yaml) : p.kind === 'plugin_idea' ? !hasText(content.description) : !hasText(content.description) || !hasText(content.instructions))) {
    throw new Error('Invalid reflection proposal from the runtime. Refresh before reviewing it.')
  }
  if (content.files !== undefined && !Object.values(record(content.files)).every(b => typeof b === 'string')) throw new Error('Invalid proposed skill files.')
  if ((r.reason !== undefined && typeof r.reason !== 'string') || (r.hint !== undefined && typeof r.hint !== 'string')) throw new Error('Invalid proposal outcome.')
  if (r.outcome !== undefined) record(r.outcome)
  return r as unknown as StoredReflectionProposal
}

function readLesson(value: unknown): Lesson {
  const r = record(value), ev = record(r.evidence)
  if (!hasText(r.id) || !hasText(r.workspace) || !hasText(r.cue) || !hasText(r.lesson) || !hasText(r.agentId)
    || typeof r.createdAt !== 'number' || !Number.isFinite(r.createdAt) || typeof r.confidence !== 'number' || !Number.isFinite(r.confidence) || r.confidence < 0 || r.confidence > 1
    || (r.reviewStatus !== 'pending' && r.reviewStatus !== 'approved') || !hasText(ev.summary)
    || (ev.kind === 'tool_call' ? !hasText(ev.toolName) || !hasText(ev.toolCallId)
      : ev.kind === 'shared' ? !hasText(ev.host) || (ev.source !== 'repo' && ev.source !== 'hub')
        : ev.kind !== 'test' || !hasText(ev.command) || typeof ev.exitCode !== 'number' || !Number.isSafeInteger(ev.exitCode))) {
    throw new Error('Invalid lesson from the runtime. Refresh before reviewing it.')
  }
  return r as unknown as Lesson
}

export function readLearningList(value: unknown): LearningList {
  const r = record(value)
  if (r.ok !== true) throw new Error(text(r.error) || 'Could not load what Xerxes learned.')
  if (!hasText(r.workspace)) throw new Error('The runtime did not identify this learning workspace.')
  const proposals = records(r.proposals).map(readProposal), lessons = records(r.lessons).map(readLesson)
  if (proposals.some(i => i.workspace !== r.workspace)
    || lessons.some(i => i.workspace !== r.workspace && !(typeof r.repo === 'string' && /^git:[0-9a-f]{32}$/u.test(r.repo) && i.repo === r.repo))
    || new Set(proposals.map(i => i.id)).size !== proposals.length || new Set(lessons.map(i => i.id)).size !== lessons.length) {
    throw new Error('The runtime returned duplicate or cross-workspace learned items. Refresh before reviewing.')
  }
  return { workspace: r.workspace, proposals, lessons, counts: learningCounts(r.counts) }
}

export function proposalPreview(p: ReflectionProposal): readonly { title: string; content: string }[] {
  if (p.kind === 'agent_update') return [{ title: 'Agent YAML', content: p.agent.yaml }]
  if (p.kind === 'plugin_idea') return [{ title: 'Plugin description (idea only; no code is written)', content: p.plugin.description }]
  return [{ title: 'Skill description', content: p.skill.description }, { title: 'Skill instructions', content: p.skill.instructions }, ...Object.entries(p.skill.files ?? {}).map(([title, content]) => ({ title, content }))]
}
