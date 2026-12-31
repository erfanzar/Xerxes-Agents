// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFileSync } from 'node:fs'

/** Bun evaluates this macro at build time. The installed CLI has no Desktop asset directory. */
export function signInLogo(): string {
  return readFileSync(new URL('../../../assets/logo-128.png', import.meta.url)).toString('base64')
}
