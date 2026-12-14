// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

// Fixed choices for the CLI transports. ACP transports advertise their own session models.
export const DEFAULT_CLAUDE_CODE_MODELS = Object.freeze([
  { id: 'claude-opus-4-6', name: 'Claude Opus 4.6', description: 'Most capable Claude model for complex reasoning and engineering' },
  { id: 'claude-sonnet-4-6', name: 'Claude Sonnet 4.6', description: 'Balanced speed and intelligence for everyday coding' },
  { id: 'claude-haiku-4-5', name: 'Claude Haiku 4.5', description: 'Fastest, lightest Claude model for quick tasks' },
  { id: 'opus', name: 'Opus', description: 'Claude Code CLI alias for the latest Opus model' },
  { id: 'sonnet', name: 'Sonnet', description: 'Claude Code CLI alias for the latest Sonnet model' },
  { id: 'haiku', name: 'Haiku', description: 'Claude Code CLI alias for the latest Haiku model' },
])

export const DEFAULT_CODEX_MODELS = Object.freeze([
  { id: 'gpt-5.4', name: 'GPT-5.4', description: 'OpenAI Codex model' },
  { id: 'gpt-5.3-codex', name: 'GPT-5.3 Codex', description: 'Coding-specialized OpenAI Codex model' },
  { id: 'gpt-5.2-codex', name: 'GPT-5.2 Codex', description: 'Reliable multi-step engineering Codex model' },
  { id: 'gpt-5.4-mini', name: 'GPT-5.4 Mini', description: 'Fast, lightweight OpenAI Codex model' },
  { id: 'o3', name: 'o3', description: 'OpenAI reasoning model' },
])
