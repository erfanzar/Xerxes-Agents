// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export interface RepoPulse {
  ahead: number; behind: number; branch: null | string; dirty: number
  additions: number; deletions: number; changedFiles: number
}

export const EMPTY_PULSE: RepoPulse = { ahead: 0, behind: 0, branch: null, dirty: 0, additions: 0, deletions: 0, changedFiles: 0 }

export function parseStatusPorcelainV2(stdout: string): Pick<RepoPulse, 'ahead' | 'behind' | 'branch' | 'dirty'> {
  let ahead = 0, behind = 0, branch: null | string = null, dirty = 0
  for (const raw of stdout.split('\n')) {
    const line = raw.trimEnd()
    if (!line) continue
    if (line.startsWith('# branch.head ')) {
      const head = line.slice(14).trim()
      branch = head && head !== '(detached)' ? head : null
    } else if (line.startsWith('# branch.ab ')) {
      const m = /^# branch\.ab \+(\d+) -(\d+)$/.exec(line)
      if (m) { ahead = Number(m[1]); behind = Number(m[2]) }
    } else if (/^[12u?] /.test(line)) {
      dirty += 1
    }
  }
  return { ahead, behind, branch, dirty }
}

export function parseNumstat(stdout: string): Pick<RepoPulse, 'additions' | 'changedFiles' | 'deletions'> {
  let additions = 0, deletions = 0, changedFiles = 0
  for (const raw of stdout.split('\n')) {
    const line = raw.trim()
    if (!line) continue
    const [add, del] = line.split('\t')
    changedFiles += 1
    if (add && add !== '-') additions += Number(add) || 0
    if (del && del !== '-') deletions += Number(del) || 0
  }
  return { additions, changedFiles, deletions }
}

export const branchLabel = ({ ahead, behind, branch }: Pick<RepoPulse, 'ahead' | 'behind' | 'branch'>): string =>
  branch ? `⎇ ${branch}${ahead ? ` ↑${ahead}` : ''}${behind ? ` ↓${behind}` : ''}` : ''

export function diffLabel({ additions, changedFiles, deletions }: RepoPulse): string {
  if (!changedFiles) return ''
  const totals = [additions ? `+${additions}` : '', deletions ? `−${deletions}` : ''].filter(Boolean).join(' ')
  const files = `${changedFiles} file${changedFiles === 1 ? '' : 's'}`
  return totals ? `${totals} · ${files}` : files
}
