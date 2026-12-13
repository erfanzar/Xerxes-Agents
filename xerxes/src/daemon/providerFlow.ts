// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ProviderProfile, SaveProfileInput } from '../bridge/profiles.js'
import { PROVIDERS, type ProviderName } from '../llms/providerRegistry.js'
import type { DaemonQuestion } from './interactions.js'

export const PROVIDER_FLOW_ADD_LABEL = '+ Add new profile…'
export const PROVIDER_FLOW_CANCEL_LABEL = 'Cancel'
export const PROVIDER_FLOW_CUSTOM_MODEL_LABEL = '— Type a custom model id —'
export const PROVIDER_FLOW_EDIT_LABEL = '✎ Edit existing profile…'
export const PROVIDER_FLOW_REMOVE_LABEL = '✗ Remove existing profile…'

const EDIT_FIELDS = ['base_url', 'api_key', 'model', 'name', 'provider_type'] as const
type EditField = typeof EDIT_FIELDS[number]
type ProviderKind = ProviderName | 'auto'
type StoredProfile = ProviderProfile & { readonly active: boolean }

export interface ProviderProfileStore {
  active(): ProviderProfile | undefined
  delete(name: string): boolean
  list(): StoredProfile[]
  save(input: SaveProfileInput): ProviderProfile
  setActive(name: string): boolean
}
export interface ProviderModelDiscoveryRequest { readonly apiKey: string; readonly baseUrl: string; readonly provider: string }
export interface ProviderModelDiscoveryPort { discover(input: ProviderModelDiscoveryRequest): Promise<readonly string[]> }
export interface ProviderProfileFlowOptions { readonly modelDiscovery?: ProviderModelDiscoveryPort; readonly profileStore: ProviderProfileStore }
export interface ProviderFlowNotice { readonly body: string; readonly severity: 'error' | 'info' | 'warning' }
export interface ProviderFlowPrompt { readonly question: DaemonQuestion; readonly requestId: string }
export interface ProviderFlowTransition { readonly finished: boolean; readonly notice?: ProviderFlowNotice; readonly prompt?: ProviderFlowPrompt; readonly reload?: boolean }

interface AddDraft {
  readonly apiKey: string; readonly baseUrl: string; readonly defaultApiKey: string
  readonly defaultBaseUrl: string; readonly defaultModel: string; readonly name: string; readonly provider: ProviderKind
}

type FlowState =
  | { readonly kind: 'main'; readonly profileChoices: ReadonlyMap<string, string> }
  | { readonly kind: 'add_name' | 'edit_profile' | 'remove_profile' }
  | { readonly kind: 'add_provider'; readonly name: string }
  | { readonly kind: 'add_base_url' | 'add_api_key' | 'add_model' | 'add_custom_model'; readonly draft: AddDraft }
  | { readonly kind: 'edit_field'; readonly profile: StoredProfile }
  | { readonly kind: 'edit_value'; readonly field: EditField; readonly profile: StoredProfile }
  | { readonly kind: 'remove_confirm'; readonly name: string }

/** Connection-scoped `/provider` onboarding state machine (no direct transport or network I/O). */
export class ProviderProfileFlow {
  private readonly modelDiscovery: ProviderModelDiscoveryPort | undefined
  private readonly profileStore: ProviderProfileStore
  private pending: ProviderFlowPrompt | undefined
  private state: FlowState | undefined

  constructor(options: ProviderProfileFlowOptions) {
    this.profileStore = options.profileStore
    this.modelDiscovery = options.modelDiscovery
  }

  get activeRequestId(): string | undefined { return this.pending?.requestId }

  async start(): Promise<ProviderFlowTransition> {
    this.pending = undefined; this.state = undefined
    return this.askMain()
  }

  cancel(): ProviderFlowTransition | undefined { return this.state ? this.complete('Cancelled.') : undefined }

  async answer(requestId: string, answers: Readonly<Record<string, string>>): Promise<ProviderFlowTransition | undefined> {
    const pending = this.pending
    if (!pending || pending.requestId !== requestId) return undefined
    const answer = answers[pending.question.questionId ?? 'answer'] ?? Object.values(answers).find(a => typeof a === 'string')
    if (answer === undefined) return undefined
    if (pending.question.allowFreeform === false && !(pending.question.options ?? []).includes(answer)) return undefined

    this.pending = undefined
    if (answer.trim().toLowerCase() === PROVIDER_FLOW_CANCEL_LABEL.toLowerCase()) return this.complete('Cancelled.')
    const state = this.state
    if (!state) return this.complete('Provider setup was reset.', 'warning')

    switch (state.kind) {
      case 'main': return this.advanceMain(state.profileChoices, answer)
      case 'add_name': {
        const name = answer.trim()
        if (!name) return this.complete('Add cancelled — profile name is required.', 'warning')
        this.state = { kind: 'add_provider', name }
        return this.ask('provider_type', 'Inference provider type:', providerTypeOptions())
      }
      case 'add_provider': return this.advanceAddProvider(state.name, answer)
      case 'add_base_url': {
        const baseUrl = answer.trim() || state.draft.defaultBaseUrl
        if (!baseUrl) return this.complete(`Add cancelled — base_url is required for \`${state.draft.provider}\` because it has no registry default.`, 'warning')
        this.state = { kind: 'add_api_key', draft: { ...state.draft, baseUrl } }
        return this.ask('api_key', 'API key (blank uses the provider default or environment when available):')
      }
      case 'add_api_key': return this.askModel({ ...state.draft, apiKey: answer.trim() || state.draft.defaultApiKey })
      case 'add_model': {
        const model = answer.trim()
        if (model === PROVIDER_FLOW_CUSTOM_MODEL_LABEL) {
          this.state = { kind: 'add_custom_model', draft: state.draft }
          const def = state.draft.defaultModel
          return this.ask('model', def ? `Custom model id (press Enter for \`${def}\`):` : 'Custom model id:', [], true, def || undefined)
        }
        return this.finalizeAdd(state.draft, model || state.draft.defaultModel)
      }
      case 'add_custom_model': return this.finalizeAdd(state.draft, answer.trim() || state.draft.defaultModel)
      case 'edit_profile': {
        const profile = this.findProfile(answer)
        if (!profile) return this.complete(`No provider profile named \`${answer}\`.`, 'warning')
        this.state = { kind: 'edit_field', profile }
        return this.ask('field', 'Which field should be updated?', EDIT_FIELDS, false)
      }
      case 'edit_field': {
        if (!(EDIT_FIELDS as readonly string[]).includes(answer)) return this.complete(`Unknown profile field \`${answer}\`.`, 'warning')
        const field = answer as EditField
        this.state = { kind: 'edit_value', field, profile: state.profile }
        return this.ask('value', field === 'api_key' ? 'New API key:' : `New value for \`${field}\`:`)
      }
      case 'edit_value': return this.advanceEditValue(state.profile, state.field, answer)
      case 'remove_profile': {
        const profile = this.findProfile(answer)
        if (!profile) return this.complete(`No provider profile named \`${answer}\`.`, 'warning')
        this.state = { kind: 'remove_confirm', name: profile.name }
        return this.ask('confirm', `Type \`yes\` to remove \`${profile.name}\`:`, ['yes', 'no'])
      }
      case 'remove_confirm': {
        if (!['yes', 'y'].includes(answer.trim().toLowerCase())) return this.complete(`Remove cancelled — \`${state.name}\` was not deleted.`, 'info')
        return this.profileStore.delete(state.name)
          ? this.complete(`Removed provider profile \`${state.name}\`.`, 'info', true)
          : this.complete(`Failed to remove \`${state.name}\`.`, 'error')
      }
    }
  }

  private advanceMain(choices: ReadonlyMap<string, string>, answer: string): ProviderFlowTransition {
    if (answer === PROVIDER_FLOW_ADD_LABEL) {
      this.state = { kind: 'add_name' }
      return this.ask('name', 'New profile name (for example, `openai-prod`):')
    }
    if (answer === PROVIDER_FLOW_EDIT_LABEL) return this.askProfilePick('edit_profile', 'edit', 'edited')
    if (answer === PROVIDER_FLOW_REMOVE_LABEL) return this.askProfilePick('remove_profile', 'remove', 'removed')
    const name = choices.get(answer)
    if (!name) return this.complete('No provider profile selected.', 'warning')
    if (!this.profileStore.setActive(name)) return this.complete(`No provider profile named \`${name}\`.`, 'error')
    return this.complete(`Switched to provider profile \`${name}\` (model: \`${this.profileStore.active()?.model || '(no model)'}\`).`, 'info', true)
  }

  private async advanceAddProvider(name: string, answer: string): Promise<ProviderFlowTransition> {
    const provider = canonicalProviderType(answer)
    if (!provider) return this.complete(`Unknown provider type \`${answer.trim()}\`.`, 'warning')
    const cfg = provider === 'auto' ? undefined : PROVIDERS[provider]
    const draft: AddDraft = { apiKey: '', baseUrl: '', defaultApiKey: cfg?.defaultApiKey ?? '', defaultBaseUrl: cfg?.baseUrl ?? '', defaultModel: '', name, provider }
    if (provider === 'claude-code') return this.askModel({ ...draft, baseUrl: 'claude-code://local', apiKey: '' })
    this.state = { kind: 'add_base_url', draft }
    const url = draft.defaultBaseUrl
    return this.ask('base_url', url ? `Base URL (press Enter for \`${url}\`):` : 'Base URL:', [], true, url || undefined)
  }

  private advanceEditValue(profile: StoredProfile, field: EditField, answer: string): ProviderFlowTransition {
    const cur = this.findProfile(profile.name)
    if (!cur) return this.complete(`No provider profile named \`${profile.name}\`.`, 'warning')
    const value = answer.trim()
    if (field === 'name' && !value) return this.complete('Edit cancelled — new profile name is required.', 'warning')
    const provider = field === 'provider_type' ? canonicalProviderType(value) : cur.provider
    if (!provider) return this.complete(`Unknown provider type \`${value}\`.`, 'warning')
    const name = field === 'name' ? value : cur.name
    const input: SaveProfileInput = {
      apiKey: field === 'api_key' ? value : cur.api_key,
      baseUrl: field === 'base_url' ? value : cur.base_url,
      model: field === 'model' ? value : cur.model,
      name, setActive: cur.active,
      ...(field === 'provider_type' && provider === 'auto' ? {} : { provider }),
    }
    try { this.profileStore.save(input); if (name !== cur.name) this.profileStore.delete(cur.name) }
    catch { return this.complete('Failed to update the provider profile.', 'error') }
    return this.complete(`Updated \`${name}\`: \`${field}\` = \`${field === 'api_key' ? '***redacted***' : value}\`.`, 'info', true)
  }

  private async askMain(): Promise<ProviderFlowTransition> {
    const choices = new Map<string, string>()
    for (const p of this.profileStore.list()) choices.set(`${p.name}  (${p.model || '?'} @ ${p.base_url})${p.active ? '  ← active' : ''}`, p.name)
    this.state = { kind: 'main', profileChoices: choices }
    const opts = [...choices.keys(), PROVIDER_FLOW_ADD_LABEL, ...(choices.size ? [PROVIDER_FLOW_EDIT_LABEL, PROVIDER_FLOW_REMOVE_LABEL] : [])]
    return this.ask('action', 'Provider profiles — pick a profile to switch, or choose an action:', opts, false)
  }

  private askProfilePick(kind: 'edit_profile' | 'remove_profile', verb: string, past: string): ProviderFlowTransition {
    const names = this.profileStore.list().map(p => p.name)
    if (!names.length) return this.complete(`No provider profiles are available to ${verb}.`, 'warning')
    this.state = { kind }
    return this.ask('profile', `Which profile should be ${past}?`, names, false)
  }

  private async askModel(draft: AddDraft): Promise<ProviderFlowTransition> {
    let discovered: readonly string[] = []
    let unavailable = false
    if (this.modelDiscovery) {
      try { discovered = await this.modelDiscovery.discover({ apiKey: draft.apiKey, baseUrl: draft.baseUrl, provider: draft.provider }) }
      catch { unavailable = true }
    }
    const models = uniqueStrings([draft.defaultModel, ...discovered])
    this.state = { kind: 'add_model', draft: { ...draft, defaultModel: draft.defaultModel || models[0] || '' } }
    const prompt = unavailable
      ? 'Pick a model (catalogue lookup was unavailable; you can type one manually):'
      : models.length ? 'Pick a model (or type a custom model id):' : 'Pick a model (type a model id):'
    return this.ask('model', prompt, [...models, PROVIDER_FLOW_CUSTOM_MODEL_LABEL])
  }

  private finalizeAdd(draft: AddDraft, selectedModel: string): ProviderFlowTransition {
    let { baseUrl, apiKey } = draft
    let model = selectedModel.trim()
    if (draft.provider === 'claude-code') {
      baseUrl = baseUrl || 'claude-code://local'; apiKey = ''
      if (model && !model.startsWith('claude-code/')) {
        if (model.includes('/')) return this.complete('Add cancelled — Claude Code model ids must be bare aliases or start with `claude-code/`.', 'warning')
        model = `claude-code/${model}`
      }
    }
    if (!model) return this.complete(`Add cancelled — no model was chosen for \`${draft.provider}\`.`, 'warning')
    try {
      const p = this.profileStore.save({ apiKey, baseUrl, model, name: draft.name, ...(draft.provider === 'auto' ? {} : { provider: draft.provider }) })
      return this.complete(`Added profile \`${p.name}\` (type \`${p.provider}\`, model \`${p.model}\` @ \`${p.base_url}\`) and switched to it.`, 'info', true)
    } catch { return this.complete('Failed to save the provider profile.', 'error') }
  }

  private ask(questionId: string, question: string, options: readonly string[] = [], allowFreeform = true, placeholder?: string): ProviderFlowTransition {
    const prompt: ProviderFlowPrompt = {
      question: { allowFreeform, options: uniqueStrings([...options, PROVIDER_FLOW_CANCEL_LABEL]), question, questionId, ...(placeholder ? { placeholder } : {}) },
      requestId: crypto.randomUUID().replaceAll('-', ''),
    }
    this.pending = prompt
    return { finished: false, prompt }
  }

  private complete(body: string, severity: ProviderFlowNotice['severity'] = 'info', reload = false): ProviderFlowTransition {
    this.pending = undefined; this.state = undefined
    return { finished: true, notice: { body, severity }, ...(reload ? { reload: true } : {}) }
  }

  private findProfile(name: string): StoredProfile | undefined { return this.profileStore.list().find(p => p.name === name) }
}

export function canonicalProviderType(value: string): ProviderKind | undefined {
  const clean = value.trim().toLowerCase().replace('claude_code', 'claude-code')
  return !clean || clean === 'auto' ? 'auto' : Object.hasOwn(PROVIDERS, clean) ? clean as ProviderName : undefined
}

export const providerTypeOptions = (): readonly ProviderKind[] => ['auto', ...(Object.keys(PROVIDERS) as ProviderName[])]

function uniqueStrings(values: readonly string[]): string[] {
  const seen = new Set<string>()
  for (const v of values) { const n = v.trim(); if (n) seen.add(n) }
  return [...seen]
}
