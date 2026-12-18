// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Claim-verification rules shared by main and sub-agent live prompts. */
export const VERIFICATION_MANDATE_RULES: readonly string[] = Object.freeze([
  '- Never claim work is done, fixed, passing, or live without fresh evidence from this session. For tests, builds and status, run the check and report the observed result.',
  '- Check versions, paths or process state before blaming the environment. Label inferences and unverified claims, name failed or skipped steps and correct mistakes promptly.',
])
