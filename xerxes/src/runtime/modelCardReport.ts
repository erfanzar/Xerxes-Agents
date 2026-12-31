// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { resolvedProfileModelCapabilities, type ProviderProfile } from '../bridge/profiles.js'
import { isRecord } from '../core/parse.js'
import { modelCard, type ModelCard, type ReplyBudget } from '../llms/modelCards.js'
import { formatSamplingValues, isLocalSamplingRoute, nativeSamplingDefaults, type SamplingRoute } from '../llms/samplingDefaults.js'
import { deriveDataTrust } from '../security/dataBoundary.js'
import { defaultEscalationMode, ESCALATION_ENV, parseEscalationConfig } from './escalationPolicy.js'
import { parsePromptProfileConfig, PROMPT_PROFILE_ENV } from './leanPrompt.js'
import { resolveReplyBudget } from './replyBudget.js'

const CARD_SAMPLING_KEYS = ['temperature', 'top_p', 'top_k', 'min_p', 'presence_penalty', 'repetition_penalty'] as const
const count = (v: number): string => v.toLocaleString('en-US')

export interface ModelCardReportInput {
  readonly model: string; readonly runtime: Record<string, unknown>; readonly env: Record<string, string | undefined>
  readonly profile?: ProviderProfile; readonly samplingSet?: Readonly<Record<string, unknown>>; readonly loadedWindow?: number
}
export interface ModelCardSetting { readonly name: string; readonly card: string; readonly effective: string; readonly from: string }
export interface ModelCardReport { readonly model: string; readonly card: ModelCard; readonly settings: readonly ModelCardSetting[] }

function samplingSetting(card: ModelCard, set: Readonly<Record<string, unknown>>, defaults: Readonly<Record<string, unknown>>): ModelCardSetting {
  const chosen = CARD_SAMPLING_KEYS.filter(k => typeof set[k] === 'number').map(k => `${k} ${String(set[k])}`)
  if (!card.sampling) {
    // Xerxes fills its defaults only for local engines; hosted APIs keep the vendor's own.
    if (!Object.keys(defaults).length) return chosen.length ? { name: 'Sampling', card: '—', effective: chosen.join(', '), from: 'settings' } : { name: 'Sampling', card: '—', effective: 'provider default', from: 'provider' }
    const value = (k: string): unknown => typeof set[k] === 'number' ? set[k] : defaults[k]
    return {
      name: 'Sampling', card: '—', effective: CARD_SAMPLING_KEYS.filter(k => value(k) !== undefined).map(k => `${k} ${String(value(k))}`).join(', '),
      from: CARD_SAMPLING_KEYS.some(k => value(k) !== defaults[k]) ? 'settings' : 'Xerxes default',
    }
  }
  const cardText = `${formatSamplingValues(card.sampling.thinking)} (thinking); ${formatSamplingValues(card.sampling.instruct)} (thinking off)`
  return chosen.length
    ? { name: 'Sampling', card: cardText, effective: `${chosen.join(', ')}; the rest from the card`, from: 'settings' }
    : { name: 'Sampling', card: cardText, effective: 'card', from: card.sampling.source }
}

const replyBudgetText = (b: ReplyBudget | null | undefined): string =>
  !b ? 'none' : `${count(b.maxReasoningTokens)} reasoning tokens or ${b.maxSeconds % 60 === 0 ? `${count(b.maxSeconds / 60)} min` : `${count(b.maxSeconds)} s`}`

export function modelCardReport(input: ModelCardReportInput): ModelCardReport {
  const card = modelCard(input.model)
  const str = (v: unknown): string | undefined => (typeof v === 'string' && v ? v : undefined)
  const route: SamplingRoute = {
    provider: str(input.profile?.provider) ?? str(input.runtime.provider),
    baseUrl: str(input.profile?.base_url) ?? str(input.runtime.base_url),
  }
  const resolved = resolvedProfileModelCapabilities(input.profile, input.model)
  const outCard = card.maxOutputTokens === undefined ? '—' : `${count(card.maxOutputTokens)} tokens`
  const output: ModelCardSetting = resolved.maxOutputTokens === undefined
    ? { name: 'Output limit', card: outCard, effective: 'none', from: '—' }
    : {
      name: 'Output limit', card: outCard, effective: `${count(resolved.maxOutputTokens)} tokens`,
      from: resolved.outputSource === 'override' ? "profile's max_output_tokens" : resolved.outputSource === 'provider' ? 'provider' : resolved.maxOutputTokens === card.maxOutputTokens ? 'card' : 'models.dev',
    }

  const ctxCard = card.nativeContext === undefined ? '—' : `reads ${count(card.nativeContext)} tokens`
  const context: ModelCardSetting = resolved.contextSource === 'override' && resolved.contextLimit !== undefined
    ? { name: 'Context window', card: ctxCard, effective: `${count(resolved.contextLimit)} tokens`, from: "profile's context_limit" }
    : input.loadedWindow !== undefined
      ? { name: 'Context window', card: ctxCard, effective: `${count(input.loadedWindow)} tokens`, from: 'loaded by the engine' }
      : resolved.contextLimit !== undefined
        ? { name: 'Context window', card: ctxCard, effective: `${count(resolved.contextLimit)} tokens`, from: resolved.contextSource === 'provider' ? 'provider' : 'models.dev' }
        : { name: 'Context window', card: ctxCard, effective: 'unknown', from: '—' }

  const prompt: ModelCardSetting = {
    name: 'Prompt and tools', card: card.promptProfile ?? '—',
    effective: parsePromptProfileConfig(input.runtime, input.env, input.profile?.prompt_profile, { model: input.model }),
    from: input.profile?.prompt_profile !== undefined ? "profile's prompt_profile"
      : input.env[PROMPT_PROFILE_ENV]?.trim() ? PROMPT_PROFILE_ENV
        : input.runtime.prompt_profile !== undefined && input.runtime.prompt_profile !== null ? 'runtime.prompt_profile'
          : card.promptProfile !== undefined ? 'card' : 'context window',
  }

  const fallback = defaultEscalationMode({ runtime: input.runtime, env: input.env, model: input.model, local: () => deriveDataTrust(input.profile) === 'local' })
  const { mode } = parseEscalationConfig(input.runtime, input.env, fallback)
  const fileMode = isRecord(input.runtime.escalation) ? input.runtime.escalation.mode : undefined
  const escalation: ModelCardSetting = {
    name: 'Result checks and escalation', card: card.escalationByDefault ? 'on' : '—', effective: mode,
    from: input.env[ESCALATION_ENV]?.trim() ? ESCALATION_ENV : fileMode !== undefined && fileMode !== null ? 'runtime.escalation.mode' : card.escalationByDefault ? 'card' : 'local or cloud model',
  }

  const replyBudget: ModelCardSetting = {
    name: 'Reply budget', card: card.replyBudget ? replyBudgetText(card.replyBudget) : '—',
    effective: replyBudgetText(resolveReplyBudget(input.runtime, input.model)),
    from: input.runtime.reply_budget !== undefined && input.runtime.reply_budget !== null ? 'runtime.reply_budget' : card.replyBudget ? 'card' : '—',
  }

  const builds = [
    ...(card.llamaServer ? [`llama-server ${card.llamaServer.fileName} (needs ${count(card.llamaServer.minMemoryBytes / 1024 ** 3)} GiB${card.llamaServer.minLlamaCpp === undefined ? '' : ` and llama.cpp b${card.llamaServer.minLlamaCpp.build}+`}, launches with ${count(card.llamaServer.ctxSize)} tokens)`] : []),
    ...(card.mlx ? [`mlx_lm.server ${card.mlx.repo} (needs ${count(card.mlx.minMemoryBytes / 1024 ** 3)} GiB and mlx-lm ${card.mlx.minMlxLm}+)`] : []),
    ...(card.lmstudio ? [`LM Studio ${card.lmstudio.modelKey} (needs ${count(card.lmstudio.minMemoryBytes / 1024 ** 3)} GiB)`] : []),
  ]
  const settings: ModelCardSetting[] = [
    samplingSetting(card, input.samplingSet ?? {}, isLocalSamplingRoute(input.model, route) ? nativeSamplingDefaults(input.model, route) : {}), output, context, prompt, escalation, replyBudget,
    ...(builds.length ? [{ name: 'Local builds', card: builds.join('; '), effective: '—', from: '—' }] : []),
  ]
  return { model: input.model, card, settings }
}

const cell = (t: string): string => t.replace(/\|/g, '\\|')

export function formatModelCardReport(report: ModelCardReport): string {
  const heading = report.card.bonsai
    ? `Model card for \`${report.model}\`: ${report.card.label} (\`${report.card.id}\`)`
    : `No model card for \`${report.model}\`: Xerxes's general defaults apply.`
  return [
    heading, '', '| Setting | Card | In effect | Set by |', '| --- | --- | --- | --- |',
    ...report.settings.map(s => `| ${cell(s.name)} | ${cell(s.card)} | ${cell(s.effective)} | ${cell(s.from)} |`),
    '', "Settings win over the card: `/sampling`, a profile's `max_output_tokens` or `prompt_profile`, `runtime.escalation.mode`, `runtime.reply_budget`.",
  ].join('\n')
}
