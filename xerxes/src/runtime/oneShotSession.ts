// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join, resolve } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'
import { autoHookOptions } from '../extensions/autoHooks.js'
import { workspaceShellHooks, type WorkspaceHookRunners } from '../extensions/workspaceHooks.js'
import { DaemonTranscriptStore, type DaemonTranscript, type RawMessage } from '../session/daemonTranscript.js'
import type { AgentState } from '../streaming/events.js'
import type { ChatMessage } from '../types/messages.js'
import { getTurnOutcome } from '../types/turnOutcome.js'

type Environment = Readonly<Record<string, string | undefined>>

export function userHookRunnerForCwd(options: {
  readonly home: string; readonly environment?: Environment; readonly reportError?: (message: string) => void
}): WorkspaceHookRunners {
  const environment = options.environment ?? process.env, optIn = environment.XERXES_ALLOW_WORKSPACE_CONFIG ?? '', auto = autoHookOptions(options.home, environment)
  return workspaceShellHooks({
    home: options.home, allowWorkspace: optIn === '1' || /^(true|yes|on)$/i.test(optIn),
    reportError: options.reportError ?? (err => console.error(`hooks: ${err}`)),
    ...(auto ? { auto } : {}),
  })
}

export function parseOneShotSaveConfig(runtime: Readonly<Record<string, unknown>>, env: Environment = process.env): boolean {
  const fromEnv = env.XERXES_ONESHOT_SAVE?.trim()
  if (fromEnv) {
    if (/^(1|true|yes|on)$/i.test(fromEnv)) return true
    if (/^(0|false|no|off)$/i.test(fromEnv)) return false
    throw new ValidationError('XERXES_ONESHOT_SAVE', 'must be 1/true/on or 0/false/off', fromEnv)
  }
  const section = runtime.oneshot
  if (section === undefined || section === null) return true
  if (!isRecord(section)) throw new ValidationError('oneshot', 'must be an object such as { "save": false }', section)
  if (section.save === undefined) return true
  if (typeof section.save !== 'boolean') throw new ValidationError('oneshot.save', 'must be true or false', section.save)
  return section.save
}

export function extractNoSaveOption(args: readonly string[]): { readonly noSave: boolean; readonly rest: string[] } {
  let noSave = false
  const rest: string[] = []
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]!
    if (arg === '--') { rest.push(...args.slice(i)); break }
    if (arg === '--no-save') { noSave = true; continue }
    rest.push(arg)
  }
  return { noSave, rest }
}

export const newOneShotSessionId = (): string => crypto.randomUUID().replaceAll('-', '').slice(0, 12)

export const oneShotTranscriptStore = (home: string, projectDirectory: string): DaemonTranscriptStore =>
  new DaemonTranscriptStore({ currentProjectDirectory: projectDirectory, directory: join(home, 'sessions'), workspaceRoot: join(home, 'agents') })

export interface OneShotSessionRecorderOptions {
  readonly store: DaemonTranscriptStore; readonly sessionId: string; readonly cwd: string; readonly agentId: string
  readonly model: string; readonly agentsRoot: string; readonly permissionMode?: string; readonly systemPrompt?: string
}

export class OneShotSessionRecorder {
  private generation = 0
  private persistedMessageCount = 0
  private pending: AgentState | undefined
  private running: Promise<void> | undefined
  private failure: unknown

  constructor(private readonly options: OneShotSessionRecorderOptions) {}
  get sessionId(): string { return this.options.sessionId }

  schedule(state: AgentState): void {
    this.pending = state
    this.running ??= this.drain()
  }

  async flush(state: AgentState): Promise<void> {
    this.schedule(state)
    while (this.running) await this.running
    if (this.failure !== undefined) { const err = this.failure; this.failure = undefined; throw err }
  }

  private async drain(): Promise<void> {
    try {
      while (this.pending) {
        const state = this.pending
        this.pending = undefined
        try {
          const transcript = oneShotTranscript(state, this.options, this.generation)
          await this.options.store.save(transcript, {
            mode: 'append', expectedGeneration: this.generation, expectedMessageCount: this.persistedMessageCount,
            onSavedGeneration: gen => { this.generation = gen },
          })
          this.persistedMessageCount = transcript.messages.length
          this.failure = undefined
        } catch (err) { this.failure = err }
      }
    } finally { this.running = undefined }
  }
}

export function oneShotTranscript(state: AgentState, options: OneShotSessionRecorderOptions, generation = 0): DaemonTranscript {
  const messages = state.messages
    .filter(m => !(m.role === 'system' && options.systemPrompt !== undefined && m.content === options.systemPrompt))
    .map(storedMessage)
  return {
    agentId: options.agentId, apiCallsComplete: state.apiCallsComplete, cwd: resolve(options.cwd), extra: {},
    format: 'bun-v2', generation, interactionMode: 'code', key: options.sessionId, messages,
    metadata: { model: options.model, session_source: 'oneshot', ...(options.permissionMode ? { permission_mode: options.permissionMode } : {}) },
    pendingResumeReplays: [], planMode: false, schemaVersion: undefined, sessionId: options.sessionId,
    thinkingContent: [...state.thinkingContent], toolExecutions: [...state.toolExecutions],
    totalApiCalls: state.totalApiCalls, totalInputTokens: state.totalInputTokens, totalOutputTokens: state.totalOutputTokens,
    turnCount: state.turnCount, updatedAt: new Date().toISOString(), usageComplete: state.usageComplete,
    workspace: resolve(options.agentsRoot, options.agentId || 'default'),
  }
}

function storedMessage(message: ChatMessage): RawMessage {
  const outcome = getTurnOutcome(message)
  const pres = outcome ? { turn_outcome: outcome } : {}
  if (message.role !== 'user' || !message.displayText) return { ...message, ...pres }
  const { displayText, ...providerMessage } = message
  return { ...providerMessage, text: displayText, ...pres }
}
