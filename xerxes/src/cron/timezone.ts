// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
const formatters = new Map<string, Intl.DateTimeFormat>()
export function cronTimezone(value = 'UTC'): string {
  if (typeof value !== 'string' || value.length > 100 || !/^[A-Za-z][A-Za-z0-9_+\/-]*$/.test(value)) throw new Error('Timezone must be an IANA zone name')
  try { return zoneFormatter(value).resolvedOptions().timeZone } catch { throw new Error(`Unknown timezone: ${value}`) }
}
export function zoneFormatter(zone: string): Intl.DateTimeFormat {
  let fmt = formatters.get(zone)
  if (!fmt) {
    fmt = new Intl.DateTimeFormat('en-US', { timeZone: zone, year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23' })
    if (formatters.size >= 64) formatters.delete(formatters.keys().next().value!)
    formatters.set(zone, fmt)
  }
  return fmt
}
/** A UTC-shaped date holding a zone's local calendar fields, never an actual instant. */
export function wallTime(instant: Date, formatter: Intl.DateTimeFormat): Date {
  const p: Record<string, number> = {}
  for (const part of formatter.formatToParts(instant)) if (part.type !== 'literal') p[part.type] = Number(part.value)
  return new Date(Date.UTC(p.year!, p.month! - 1, p.day!, p.hour!, p.minute!, p.second!))
}
export function dayOffsets(day: Date, formatter: Intl.DateTimeFormat): number[] {
  const offsets = new Set<number>()
  for (let h = -48; h <= 48; h += 6) { const i = new Date(day.getTime() + h * 3_600_000); offsets.add(wallTime(i, formatter).getTime() - i.getTime()) }
  return [...offsets]
}
export function wallInstants(wall: Date, formatter: Intl.DateTimeFormat, offsets: readonly number[]): Date[] {
  return offsets.map(o => new Date(wall.getTime() - o)).filter(i => wallTime(i, formatter).getTime() === wall.getTime()).sort((a, b) => a.getTime() - b.getTime())
}
