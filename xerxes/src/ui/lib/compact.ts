// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { compactObj } from '../../client/wireSchema.js'

type Loose<T> = { [K in keyof T]: undefined extends T[K] ? T[K] | undefined : T[K] }

export const compact = <T extends object>(value: Loose<T>): T =>
  compactObj(value as Record<string, unknown>) as T
