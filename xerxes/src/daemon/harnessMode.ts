// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { resolvedProfileContextLimit, type ProfileStore, type ProviderProfile } from '../bridge/profiles.js'
import { parsePromptProfileConfig, type LeanPromptSetting } from '../runtime/leanPrompt.js'
import type { DaemonSession } from './runtime.js'
import { sessionProvider } from './sessionProvider.js'
import type { PromptProfileTurn } from './turnRunner.js'

/** Before a turn, preview the configured route. A routed turn supplies its actual model/window. */
export function nativeHarnessMode(session: DaemonSession, input: {
  profiles: ProfileStore
  defaultModel: string
  hasGlobalOverride: boolean
  runtime: Record<string, unknown>
  env: Record<string, string | undefined>
  localRelay?: boolean
  turn?: PromptProfileTurn
}): LeanPromptSetting {
  const pin = session.metadata.harness_mode
  if (pin === 'lean' || pin === 'full') return pin
  const { profiles, defaultModel, turn } = input
  const model = session.model || defaultModel
  let profile: ProviderProfile | undefined
  try {
    // Provider inference may pin a provider; a status read must never do so.
    if (turn?.profile) profile = profiles.get(turn.profile)
    else if (session.metadata.provider_profile || !input.hasGlobalOverride) profile = sessionProvider(profiles, { metadata: { ...session.metadata } }, model)
  } catch { /* Missing or incompatible profiles fall back to runtime defaults. */ }
  const contextLimit = turn ? turn.contextLimit : input.localRelay ? undefined
    : (profile && resolvedProfileContextLimit(profile, model)) ?? resolvedProfileContextLimit(profiles.active(), defaultModel)
  return parsePromptProfileConfig(input.runtime, input.env, profile?.prompt_profile, {
    model: turn?.model ?? model, ...(contextLimit === undefined ? {} : { contextLimit }),
  })
}
