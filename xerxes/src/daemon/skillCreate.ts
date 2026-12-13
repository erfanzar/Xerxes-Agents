// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir } from 'node:fs/promises'
import { join, resolve } from 'node:path'

export const SKILL_CREATE_AUTO = '<<auto>>'
export type SkillCreateScope = 'project' | 'user'

const SKILL_CREATE_STEPS = [
  { key: 'what', required: true, question: 'What should this skill do? One or two sentences. Type `auto` to let me infer everything from this session, or `/cancel` to abort.' },
  { key: 'when', required: true, question: 'When should a future session activate this skill? Describe the trigger. Type `auto` to let me decide.' },
  { key: 'tools', required: true, question: 'Which tools or commands does the procedure use? List them, comma-separated. Type `auto` to let me decide.' },
  { key: 'pitfalls', required: false, question: 'Any pitfalls or things that went wrong worth recording? Press Enter to skip, or type `auto` to let me decide.' },
] as const

type AnswerKey = typeof SKILL_CREATE_STEPS[number]['key']
interface InterviewState {
  readonly answers: Partial<Record<AnswerKey, string>>; readonly kind: 'interview'
  readonly name: string; readonly sessionKey: string; scope: SkillCreateScope | undefined; targetPath: string
}
type SkillCreateState = { readonly kind: 'awaiting_name'; readonly sessionKey: string } | InterviewState

export interface SkillCreateFlowOptions {
  readonly skillsDirectory: string
  readonly ensureDirectory?: (path: string) => Promise<void>
  readonly projectSkillsDirectory?: string
}
export interface SkillCreateDraft {
  readonly announcement: string; readonly name: string; readonly prompt: string
  readonly scope: SkillCreateScope; readonly targetPath: string
}
export type SkillCreateTransition =
  | { readonly kind: 'cancelled'; readonly message: string }
  | { readonly draft: SkillCreateDraft; readonly kind: 'draft' }
  | { readonly kind: 'prompt'; readonly message: string }

const SCOPE_QUESTION = 'Where should this skill be saved? Type `project` to keep it with this repository (checked in, discovered before your personal skills, but workspace skills must be trusted before they load) or `user` for your Xerxes home skills root (available in every project, trusted already). Press Enter for `user`, or `/cancel` to abort.'
const PROJECT_SCOPES = new Set(['project', 'p', 'repo', 'workspace'])
const USER_SCOPES = new Set(['', 'user', 'u', 'home', 'auto', '/auto'])
const prompt = (message: string): SkillCreateTransition => ({ kind: 'prompt', message })

export class SkillCreateFlow {
  private readonly ensureDirectory: (path: string) => Promise<void>
  private readonly projectSkillsDirectory: string | undefined
  private readonly skillsDirectory: string
  private state: SkillCreateState | undefined

  constructor(options: SkillCreateFlowOptions) {
    this.skillsDirectory = resolve(options.skillsDirectory)
    this.projectSkillsDirectory = options.projectSkillsDirectory ? resolve(options.projectSkillsDirectory) : undefined
    this.ensureDirectory = options.ensureDirectory ?? (async path => { await mkdir(path, { recursive: true }) })
  }

  get active(): boolean { return this.state !== undefined }
  ownsSession(sessionKey: string): boolean { return this.state?.sessionKey === sessionKey }

  async start(rawName: string, sessionKey: string): Promise<SkillCreateTransition> {
    const name = sanitizeSkillSlug(rawName)
    if (!name) {
      this.state = { kind: 'awaiting_name', sessionKey }
      return prompt('What should this skill be called? Type a short kebab-case slug (e.g. `commit-helper`). `/cancel` to abort.')
    }
    return this.beginInterview(name, sessionKey)
  }

  async answer(sessionKey: string, rawText: string): Promise<SkillCreateTransition | undefined> {
    const state = this.state
    if (!state || state.sessionKey !== sessionKey) return undefined
    const answer = rawText.trim(), lower = answer.toLowerCase()
    if (lower === '/cancel' || lower === 'cancel') { this.state = undefined; return { kind: 'cancelled', message: 'Cancelled `/skill-create`.' } }
    if (state.kind === 'awaiting_name') {
      const name = sanitizeSkillSlug(answer)
      return name ? this.beginInterview(name, sessionKey) : prompt("That doesn't look like a valid slug. Use kebab-case letters/digits, e.g. `commit-helper`. `/cancel` to abort.")
    }
    if (state.scope === undefined) {
      const scope = parseSkillCreateScope(answer)
      return scope ? this.applyScope(state, scope) : prompt('Answer `project` or `user` (Enter for `user`), or `/cancel` to abort.')
    }
    if (lower === 'auto' || lower === '/auto') {
      for (const step of SKILL_CREATE_STEPS) state.answers[step.key] ??= SKILL_CREATE_AUTO
      return this.nextTransition(state)
    }
    const next = SKILL_CREATE_STEPS.find(step => state.answers[step.key] === undefined)
    if (!next) return this.finishDraft(state)
    if (next.required && !answer) return prompt('That field is required. Type an answer, `auto` to let me decide, or `/cancel` to abort.')
    state.answers[next.key] = answer
    return this.nextTransition(state)
  }

  cancel(sessionKey: string): boolean {
    if (!this.ownsSession(sessionKey)) return false
    this.state = undefined
    return true
  }

  private async beginInterview(name: string, sessionKey: string): Promise<SkillCreateTransition> {
    const state: InterviewState = { kind: 'interview', sessionKey, name, scope: undefined, targetPath: '', answers: {} }
    this.state = state
    return this.projectSkillsDirectory ? prompt(SCOPE_QUESTION) : this.applyScope(state, 'user')
  }

  private async applyScope(state: InterviewState, scope: SkillCreateScope): Promise<SkillCreateTransition> {
    const targetDir = resolve(scope === 'project' ? this.projectSkillsDirectory ?? this.skillsDirectory : this.skillsDirectory, state.name)
    await this.ensureDirectory(targetDir)
    state.scope = scope; state.targetPath = join(targetDir, 'SKILL.md')
    return this.nextTransition(state)
  }

  private nextTransition(state: InterviewState): SkillCreateTransition {
    const next = SKILL_CREATE_STEPS.find(step => state.answers[step.key] === undefined)
    return next ? prompt(next.question) : this.finishDraft(state)
  }

  private finishDraft(state: InterviewState): SkillCreateTransition {
    this.state = undefined
    const autoKeys = SKILL_CREATE_STEPS.filter(s => state.answers[s.key] === SKILL_CREATE_AUTO).map(s => s.key)
    const announcement = autoKeys.length
      ? `Drafting skill \`${state.name}\` — inferring ${autoKeys.join(', ')} from session context, saving to \`${state.targetPath}\`…`
      : `Drafting skill \`${state.name}\` from your answers — saving to \`${state.targetPath}\`…`
    return { kind: 'draft', draft: { announcement, name: state.name, scope: state.scope ?? 'user', targetPath: state.targetPath, prompt: draftPrompt(state.name, state.targetPath, state.answers) } }
  }
}

export function parseSkillCreateScope(answer: string): SkillCreateScope | undefined {
  const n = answer.trim().toLowerCase()
  return PROJECT_SCOPES.has(n) ? 'project' : USER_SCOPES.has(n) ? 'user' : undefined
}

export const sanitizeSkillSlug = (rawName: string): string =>
  rawName.trim().toLowerCase().replace(/[^a-z0-9_-]/g, '').replace(/^[-_]+|[-_]+$/g, '')

function draftPrompt(name: string, targetPath: string, answers: Partial<Record<AnswerKey, string>>): string {
  const field = (label: string, key: AnswerKey, hint: string): string => {
    const v = answers[key]?.trim() ?? ''
    return v === SKILL_CREATE_AUTO ? `**${label}:** _auto — ${hint}_\n\n` : v ? `**${label}:** ${v}\n\n` : ''
  }
  const pitfalls = answers.pitfalls?.trim() ?? ''
  const pitfallsBlock = pitfalls === SKILL_CREATE_AUTO
    ? '**Pitfalls:** _auto — list any real issues we hit this session; omit the `# Pitfalls` section if none occurred._\n\n'
    : pitfalls ? `**User-reported pitfalls:** ${pitfalls}\n\n`
    : 'User reported no pitfalls — omit the `# Pitfalls` section unless something in this session genuinely went wrong.\n\n'
  const sections = [
    '2. `# When to use` — based on the activation trigger.',
    '3. `# Procedure` — numbered steps grounded in the tool list. Every step must name, inline and in the same step, the observable signal that it worked: the exact command output, the file that now exists, the status code, the test that now passes. A step whose result cannot be checked before the next step runs is not a step — split it or say what to look at. Prefix any step that is not trivially undoable (deletes data, force-pushes, publishes, migrates, mutates a remote system, spends money) with `**Irreversible.**` and state what to confirm before running it.',
    '4. `# Pitfalls` — only if there were real pitfalls.',
    '5. `# Verification` — the single end-to-end signal that the whole procedure succeeded. Do not restate the per-step signals here; a reader must not have to reach this section to know whether step 3 worked.',
  ].join('\n')
  return [
    `Write a reusable agent skill called **\`${name}\`**. Do not ask follow-up questions — write the SKILL.md directly. Any field marked _auto_ below is yours to fill in based on what we did in this session so far.`,
    '## Inputs',
    field('What the skill should do', 'what', 'infer from what we worked on in this session.'),
    field('Activation trigger', 'when', 'pick a sensible trigger (e.g. when the user says the skill name, or when the task description matches the work we just did).'),
    field('Tools / commands it uses', 'tools', 'list the tools we actually invoked this session.'),
    pitfallsBlock,
    '## Output',
    `Write the file to **\`${targetPath}\`** using the Write tool. The file must be valid Markdown with this exact structure:`,
    `1. YAML frontmatter delimited by \`---\` lines, containing:\n   - \`name: ${name}\` (use this exact slug)\n   - \`description:\` (one short line — derived from "what the skill should do")\n   - \`version: 0.1.0\`\n   - \`tags: [...]\` (short list of topics / domain hints)\n   - \`required_tools: [...]\` (tool names from the tools field)`,
    sections,
    'After writing, confirm the final path in one short sentence. Do not output the SKILL.md body in chat; the Write tool is the only delivery channel.',
  ].filter(Boolean).join('\n\n')
}
