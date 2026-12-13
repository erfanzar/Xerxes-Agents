// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** Parse an explicit instant without Date's silent calendar normalization. */
export function parseScheduleTime(value: string): Date {
  const m = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,3}))?(Z|[+-](\d{2}):(\d{2}))$/.exec(value)
  if (!m) throw new Error('One-shot time requires an ISO timestamp with timezone')
  const y = Number(m[1]), mo = Number(m[2]), d = Number(m[3])
  const days = [31, y % 4 === 0 && (y % 100 !== 0 || y % 400 === 0) ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
  if (mo < 1 || mo > 12 || d < 1 || d > days[mo - 1]! || Number(m[4]) > 23 || Number(m[5]) > 59 || Number(m[6]) > 59 || (m[8] !== 'Z' && (Number(m[9]) > 23 || Number(m[10]) > 59))) throw new Error('One-shot time contains an invalid calendar date or timezone offset')
  const date = new Date(value)
  if (!Number.isFinite(date.getTime())) throw new Error('Invalid one-shot time')
  return date
}
