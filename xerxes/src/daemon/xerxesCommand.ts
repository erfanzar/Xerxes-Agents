// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { renderLessons, type LessonStore } from '../memory/lessons.js'
import type { LessonSharing } from '../memory/lessonSharing.js'
import { PROJECT_SYNC_PARTS, renderProjectSync, type ProjectSync, type ProjectSyncPart } from '../memory/projectSync.js'
import type { JsonRpcPayload } from '../protocol/jsonRpc.js'
import type { ReflectionApplier, ReflectionProposalStore, StoredReflectionProposal } from '../runtime/reflection.js'
import { runWithActiveSession } from '../runtime/sessionContext.js'
import { workflowProposal, type WorkflowDraft } from '../runtime/workflowLearning.js'
import type { DaemonSession } from './runtime.js'

export interface LearningServices {
  readonly store: ReflectionProposalStore; readonly applier: ReflectionApplier; readonly lessons: LessonStore
  readonly sharing?: LessonSharing; readonly projectSync?: ProjectSync
}

export const XERXES_SYNC_USAGE =
  'Sync what Xerxes learned in this Git project through <git root>/.xerxes/\nUsage:\n  /xerxes-sync                     lessons, project memory and skills\n  /xerxes-sync lessons|memory|skills ...   only the named parts\n  /xerxes-sync skill <name>        also publish ~/.xerxes/skills/<name> into the project\n  /xerxes-sync --dry-run           show what would change; write nothing\n\n' +
  'Lessons: approved lessons go to .xerxes/lessons/; imported ones are approved automatically.\nMemory: project memory (not the journal) is three-way merged with .xerxes/memory/.\nSkills: skills approved from reflection here, or named with skill <name>, go to .xerxes/skills/,\nwhich every machine loads. Nothing is ever deleted; conflicting edits are reported.\nPulled .xerxes/lessons/ and .xerxes/skills/ load automatically on the next message;\nrun /xerxes-sync to write this machine\'s lessons, memory and skills back, then commit .xerxes/.'

export const XERXES_SUBCOMMANDS = ['help', 'learn', 'proposals', 'show', 'approve', 'reject', 'lessons', 'improve'] as const
export const LESSON_REVIEW_ACTIONS = ['approve', 'reject', 'rollback'] as const
export const XERXES_USAGE =
  'Review what Xerxes learned: reflection proposals and lessons\nUsage:\n  /xerxes [help]\n  /xerxes proposals\n  /xerxes show <id> [--json]\n  /xerxes approve <id> [reason]\n  /xerxes reject <id> <reason>\n  /xerxes lessons [cue]\n  /xerxes lessons share\n  /xerxes lessons sync\n  /xerxes lessons approve <id> [reason]\n  /xerxes lessons reject <id> <reason>\n  /xerxes lessons rollback <id> <reason>\n  /xerxes improve --proposals <file> --max-candidates N --max-task-runs N [options]\n\n' +
  '/xerxes learn <skill-name> [--preview] drafts a skill from the last completed private Desktop task. Use a generic name, never a secret.\nProposals never change files until a human approves. Plugin ideas only suggest /plugin-creator.\nOnly approved matching lessons are automatically attached to future turns as reviewed guidance.\nshare and sync authorize file sharing locally for this repo; run sync once on each fresh machine.\nThe local opt-in is outside the repo. Cloned folders and PR branches cannot enable imports.\nimprove always previews (--dry-run); execution requires an explicit transport in the CLI.'

const UNAVAILABLE = 'Learning review is not configured. Start the native Xerxes daemon or inject its shared reflection store, applier and lesson store.'
const refusal = (e: unknown): JsonRpcPayload => { const m = e instanceof Error ? e.message : String(e); return { ok: false, report: m, error: m } }

export async function xerxesSyncCommand(args: string, workspace: string, services?: LearningServices): Promise<JsonRpcPayload> {
  const tokens = args.trim().split(/\s+/u).filter(Boolean)
  if (tokens[0] === 'help') return { ok: true, report: XERXES_SYNC_USAGE }
  if (!services?.projectSync) return refusal('Project sync is not configured by this daemon host.')
  const parts: ProjectSyncPart[] = [], publishSkills: string[] = []
  let dryRun = false
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i]!
    if (token === '--dry-run' || token === 'preview') { dryRun = true; continue }
    if (token === 'skill' || token === '--skill') {
      const name = tokens[++i]
      if (!name) return refusal(`Usage: /xerxes-sync skill <name>\n\n${XERXES_SYNC_USAGE}`)
      publishSkills.push(name); continue
    }
    const part = token === 'lesson' ? 'lessons' : token === 'skill' ? 'skills' : token
    if ((PROJECT_SYNC_PARTS as readonly string[]).includes(part)) { parts.push(part as ProjectSyncPart); continue }
    return refusal(`Unknown /xerxes-sync argument '${token}'.\n\n${XERXES_SYNC_USAGE}`)
  }
  if (publishSkills.length && parts.length && !parts.includes('skills')) parts.push('skills')
  try {
    const result = await services.projectSync.sync(workspace, { ...(parts.length ? { parts } : {}), ...(publishSkills.length ? { publishSkills } : {}), dryRun })
    return { ok: true, ...result, report: renderProjectSync(result) }
  } catch (error) { return refusal(error) }
}

export async function listLearning(workspace: string, services?: LearningServices, authorizeWorkflow?: () => boolean): Promise<JsonRpcPayload> {
  if (!services) return { ok: false, error: UNAVAILABLE }
  try {
    const [records, lessons, repo] = await Promise.all([services.store.list(workspace, authorizeWorkflow), services.lessons.list(workspace), services.lessons.repoForWorkspace(workspace)])
    const proposals = records.filter(r => r.trigger !== 'user_workflow' || authorizeWorkflow?.()).sort((a, b) => b.createdAt - a.createdAt || b.id.localeCompare(a.id))
    return { ok: true, workspace, ...(repo === undefined ? {} : { repo }), proposals, lessons, counts: { pending_proposals: proposals.filter(r => r.status === 'pending').length, pending_lessons: lessons.filter(l => l.reviewStatus === 'pending').length } }
  } catch (error) { return refusal(error) }
}

export async function reviewLearning(params: Readonly<Record<string, unknown>>, workspace: string, services?: LearningServices, session?: DaemonSession, caller: { readonly principalKind: 'user' | 'agent'; readonly authorizeWorkflow?: () => boolean } = { principalKind: 'user' }): Promise<JsonRpcPayload> {
  if (caller.principalKind === 'agent') return refusal('Learning review is a human-only action; agent principals cannot approve, reject or roll back.')
  if (!services) return refusal(UNAVAILABLE)
  const { target, id, action, reason } = params
  const invalid =
    target !== 'proposal' && target !== 'lesson' ? 'target must be proposal or lesson.'
    : action !== 'approve' && action !== 'reject' && action !== 'rollback' ? 'action must be approve, reject, or rollback.'
    : typeof id !== 'string' || !id.trim() ? 'id must be non-empty text.'
    : reason !== undefined && (typeof reason !== 'string' || !reason.trim()) ? 'reason must be non-empty text when supplied.'
    : (action === 'reject' || action === 'rollback') && reason === undefined ? `A reason is required to ${action}.`
    : target === 'proposal' && action === 'rollback' ? 'Rollback is only valid for lessons.' : undefined
  if (invalid) return refusal(invalid)
  const trimmedId = (id as string).trim(), explanation = typeof reason === 'string' ? reason.trim() : undefined
  try {
    if (target === 'proposal') {
      const proposal = action === 'approve'
        ? await runWithActiveSession(session, () => services.store.approve(trimmedId, services.applier, { workspace, ...(explanation ? { reason: explanation } : {}), ...(caller.authorizeWorkflow ? { authorizeWorkflow: caller.authorizeWorkflow } : {}) }))
        : await services.store.reject(trimmedId, explanation!, workspace, caller.authorizeWorkflow)
      if (proposal.trigger === 'user_workflow' && !caller.authorizeWorkflow?.()) return refusal('Reflection proposal was not found in this workspace.')
      const report = [`Reflection proposal ${proposal.id}: ${proposal.status}.`, proposal.hint ?? '', proposal.outcome ? JSON.stringify(proposal.outcome, null, 2) : ''].filter(Boolean).join('\n')
      return { ok: proposal.status !== 'failed', proposal, report, ...(proposal.status === 'failed' ? { error: typeof proposal.outcome?.error === 'string' ? proposal.outcome.error : 'The approved proposal could not be applied; review its outcome.' } : {}) }
    }
    const current = await services.lessons.get(trimmedId, workspace)
    if (!current) return refusal('No active lesson with this id exists in this workspace.')
    if (action === 'approve' && current.reviewStatus !== 'pending') return refusal(`Lesson is ${current.reviewStatus}, not pending.`)
    if (action === 'rollback') { await services.lessons.rollback(current.id, explanation!, workspace); return { ok: true, lesson: current, report: `Lesson ${current.id}: rolled back.\nReason: ${explanation}` } }
    const lesson = await services.lessons.review(current.id, action === 'approve' ? 'approved' : 'rejected', explanation, workspace)
    return { ok: true, lesson, report: renderLessons([lesson], workspace) }
  } catch (error) { return refusal(error) }
}

export function renderReflectionProposal(record: StoredReflectionProposal): string {
  const { proposal } = record
  const lines = [
    `${proposal.kind} ${proposal.target}`, `ID: ${record.id}`, `Status: ${record.status}`,
    `Trigger: ${record.trigger ?? 'not recorded'}`, `Objective: ${record.objective ?? 'not recorded'}`,
    '', 'Rationale:', proposal.rationale, '', 'Evidence:', ...proposal.evidence.map(l => `> ${l}`),
    '', 'Exact proposed content (nothing is written until approval):',
  ]
  if (proposal.kind === 'skill_create' || proposal.kind === 'skill_update') {
    const files = Object.entries(proposal.skill.files ?? {})
    lines.push('Skill description:', proposal.skill.description, '', 'Skill instructions:', proposal.skill.instructions, '', 'Bundle files:', ...(files.length ? files.flatMap(([p, c]) => [`${p} (${new TextEncoder().encode(c).byteLength} bytes)`, c]) : ['(no additional files)']))
  } else if (proposal.kind === 'agent_update') lines.push('Agent YAML:', proposal.agent.yaml)
  else if (proposal.kind === 'plugin_idea') lines.push('Plugin idea (description only; no plugin is written):', proposal.plugin.description)
  if (record.reason) lines.push('', `Review reason: ${record.reason}`)
  if (record.outcome) lines.push('', 'Outcome:', JSON.stringify(record.outcome, null, 2))
  if (record.hint) lines.push('', `Hint: ${record.hint}`)
  return lines.join('\n')
}

export interface WorkflowAccess {
  readonly authorize: () => boolean
  readonly current: () => WorkflowDraft | undefined
  readonly exists: (name: string) => boolean
}

export async function xerxesCommand(args: string, workspace: string, services?: LearningServices, session?: DaemonSession, workflow?: WorkflowAccess): Promise<JsonRpcPayload> {
  const [typed = 'help', ...rest] = args.trim().split(/\s+/u).filter(Boolean)
  const action = typed === 'lesson' ? 'lessons' : typed, [id] = rest, reason = rest.slice(1).join(' ')
  try {
    if (action === 'help') return { ok: true, report: XERXES_USAGE }
    if (action === 'improve') {
      const { IMPROVE_CLI_USAGE, runImproveCli } = await import('../../playground/improveCli.js')
      const improveArgs = tokenizeArguments(args.trim().slice('improve'.length))
      if (!improveArgs.length) return { ok: true, report: IMPROVE_CLI_USAGE }
      const output: string[] = [], write = (text: string) => { output.push(text) }
      const code = await runImproveCli([...improveArgs, '--dry-run'], { cwd: workspace, write, writeError: write })
      const realArgs = improveArgs.filter(a => a !== '--dry-run')
      const command = `bun run --cwd xerxes playground:improve --${realArgs.includes('--transport') ? '' : ' --transport <module>'} ${realArgs.map(quoteArg).join(' ')}`
      return { ok: code === 0, dry_run: true, report: `${output.join('').trim()}\n\nNothing was executed. Run from the same workspace (adjust --cwd xerxes to the package location if needed):\n${command}`, command }
    }
    if (!services) return refusal(UNAVAILABLE)
    if (action === 'learn') {
      if (!session || !workflow?.authorize()) return refusal('Learn from a task in the active private local Desktop workspace.')
      const preview = rest.length === 2 && rest[1] === '--preview'
      const edited = rest.length === 5 && rest[1] === '--source' && rest[3] === '--modes'
      if (!id || (!preview && !edited && rest.length !== 1)) return refusal('Usage: /xerxes learn <skill-name> [--preview]')
      const draft = workflow.current()
      if (!draft) return refusal('Complete a supported task in this chat first. Interrupted, failed, steered or unsupported tasks cannot be learned.')
      if (edited && draft.source !== rest[2]) return refusal('The task changed. Preview the latest task before saving.')
      const proposal = workflowProposal(id, draft.steps, edited ? rest[4] : undefined)
      if (workflow.exists(id)) return refusal('This skill already exists. Choose a new name.')
      if (preview) return { ok: true, ...draft, report: `${proposal.skill.description}\n\n${proposal.skill.instructions}` }
      const saved = await services.store.propose({ workspace, trigger: 'user_workflow', proposal,
        authorizeWorkflow: () => workflow.authorize() && workflow.current() === draft })
      if (!workflow.authorize()) return refusal('Reopen the private Desktop workspace to check the proposal.')
      return { ok: true, proposal: saved, report: `Pending human review. Nothing was activated.\n${renderReflectionProposal(saved)}` }
    }
    if (action === 'proposals') {
      const result = await listLearning(workspace, services, workflow?.authorize)
      if (result.ok !== true) return result
      const proposals = result.proposals as readonly StoredReflectionProposal[]
      return { ...result, report: proposals.length ? proposals.map(r => `${r.id}  ${r.status}  ${r.proposal.kind} ${r.proposal.target}\n  ${r.proposal.rationale.split('\n')[0]}  (${r.proposal.evidence.length} evidence)`).join('\n') : 'No reflection proposals in this workspace.' }
    }
    if (action === 'show') {
      if (!id || (rest.length !== 1 && !(rest.length === 2 && rest[1] === '--json'))) return refusal('Usage: /xerxes show <id> [--json]')
      const proposal = await services.store.get(id, workspace, workflow?.authorize)
      return proposal ? { ok: true, proposal, report: rest[1] === '--json' ? JSON.stringify(proposal, null, 2) : renderReflectionProposal(proposal) } : refusal('Reflection proposal was not found in this workspace.')
    }
    if (action === 'approve' || action === 'reject') return reviewLearning({ target: 'proposal', id, action, ...(reason ? { reason } : {}) }, workspace, services, session, { principalKind: 'user', ...(workflow ? { authorizeWorkflow: workflow.authorize } : {}) })
    if (action === 'lessons') {
      if (rest[0] === 'share' || rest[0] === 'sync') {
        if (rest.length !== 1) return refusal(`Usage: /xerxes lessons ${rest[0]}`)
        if (!services.sharing) return refusal('Lesson sharing is not configured by this daemon host.')
        const r = rest[0] === 'share' ? await services.sharing.share(workspace) : await services.sharing.sync(workspace)
        const warn = 'ignored' in r && r.ignored ? '\nWarning: Git ignores .xerxes/lessons/. Change the ignore rule before committing shared lessons.' : ''
        return { ok: true, ...r, report: `Lesson sharing: ${r.exported} exported; ${r.applied} applied, ${r.retired} retired, ${r.skipped.length} skipped.${r.enabled ? '' : '\nNot enabled: run /xerxes lessons share to create .xerxes/lessons/.'}${r.repo ? '' : '\nNo Git repository identity; sharing is unavailable.'}${warn}` }
      }
      if (LESSON_REVIEW_ACTIONS.some(v => v === rest[0])) {
        const explanation = rest.slice(2).join(' ')
        return reviewLearning({ target: 'lesson', action: rest[0], id: rest[1], ...(explanation ? { reason: explanation } : {}) }, workspace, services, session)
      }
      const lessons = rest.length ? await services.lessons.recall(rest.join(' '), workspace) : await services.lessons.list(workspace)
      return { ok: true, lessons, report: renderLessons(lessons, workspace) }
    }
    return refusal(`Unknown /xerxes subcommand '${action}'. To sync lessons, memory and skills with the project, use /xerxes-sync.\n\n${XERXES_USAGE}`)
  } catch (error) { return refusal(error) }
}

function tokenizeArguments(text: string): string[] {
  const result: string[] = []
  let token = '', quote = '', started = false
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]!
    if (ch === '\\' && quote !== "'") { if (++i >= text.length) throw new Error('Incomplete escaped argument'); token += text[i]; started = true }
    else if (quote) { if (ch === quote) quote = ''; else token += ch }
    else if (ch === '"' || ch === "'") { quote = ch; started = true }
    else if (/\s/u.test(ch)) { if (started) { result.push(token); token = ''; started = false } }
    else { token += ch; started = true }
  }
  if (quote) throw new Error('Unclosed quoted argument')
  if (started) result.push(token)
  return result
}
const quoteArg = (v: string): string => (/^[A-Za-z0-9_./:=+-]+$/u.test(v) ? v : `'${v.replaceAll("'", "'\\''")}'`)
