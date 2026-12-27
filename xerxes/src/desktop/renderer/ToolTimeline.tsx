// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { memo, useMemo, useState, type ReactElement } from 'react'
import type { Block, ToolItem } from './types.js'
import { Icon } from './Icon.js'
import { ToolCallRow, classifyToolItem, keptOnComputer, toolHasFailed, toolState } from './Execution.js'
import { ToolTimelineDiffContext, fileToolOf, fileToolStats, type ToolTimelineDiffCommand } from './FileToolRow.js'
import { ArtifactCard, artifactOfTool, type ArtifactRef } from './ArtifactCard.js'
import { ImmortalsBoardLink, SwarmToolCard, isSwarmToolName, swarmPreviewOf, swarmSpawnSummaryOf } from './SwarmToolCard.js'
import { AgentsCard } from './AgentsCard.js'
import { OutputViewer } from './OutputViewer.js'
import { liveActivityPhrase, thinkingHeadingOf } from './activityPhrase.js'
import { commandGist } from './commandGist.js'
import { localMachineLabel } from './runModeView.js'
import { XerxesThinkingMark } from './XerxesSprites.js'

export interface ToolTimelineStats {
  readonly stepCount: number
  readonly toolCount: number
  readonly adds: number
  readonly dels: number
  readonly failures: number
  readonly totalDurationSec: number
  readonly durationLabel: string
  readonly headline: string
  readonly hasDiffTools: boolean
}

type TimelineBucket = 'edit' | 'command' | 'read' | 'swarm' | 'spawn' | 'search' | 'web' | 'mcp' | 'skill' | 'agent' | 'other'
const BUCKET_PRIORITY: Record<TimelineBucket, number> = {
  edit: 0, command: 1, read: 2, swarm: 3, spawn: 4, search: 5, web: 6, mcp: 7, skill: 8, agent: 9, other: 10,
}
const EDIT_VERB_RE = /^(edit|edit file|file edit|write|write file|append|append file|patch|apply patch|rewrite)$/
const READ_VERB_RE = /^(read|read file|outline)$/
const SPAWN_VERB_RE = /^(spawn[\s_-]?agents|agent|task[\s_-]?create|handoff)$/
const SPAWN_NAME_RE = /^(spawn_?agents|agent|task_?create|handoff)$/
const CAT_BUCKET: Partial<Record<string, TimelineBucket>> = {
  shell: 'command', search: 'search', web: 'web', mcp: 'mcp', skill: 'skill', agent: 'agent',
}

function toolLabelOf(verb: string | undefined): string {
  const spaced = (typeof verb === 'string' ? verb : '').replace(/[_-]+/g, ' ').trim()
  return spaced ? spaced[0]!.toUpperCase() + spaced.slice(1) : ''
}

function thinkingTailOf(text: string, max = 110): string {
  const clean = (text.split('\n').findLast(line => line.trim()) ?? '').trim()
  return clean.length > max ? `…${clean.slice(-(max - 1))}` : clean
}

function parseDurationSeconds(dur: string | undefined): number {
  if (typeof dur !== 'string') return 0
  const t = dur.trim()
  if (!t) return 0
  const ms = /^(\d+(?:\.\d+)?)\s*ms$/i.exec(t)
  if (ms) return Number(ms[1]) / 1000
  const m = /^(\d+)m(?:\s*(\d+(?:\.\d+)?)s)?$/i.exec(t)
  if (m) return Number(m[1]) * 60 + (m[2] ? Number(m[2]) : 0)
  const s = /^(\d+(?:\.\d+)?)s$/i.exec(t)
  return s ? Number(s[1]) : 0
}

function formatTotalDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0.05) return ''
  if (seconds < 10) return `${seconds.toFixed(1)}s`
  if (seconds < 60) return `${Math.round(seconds)}s`
  const mins = Math.floor(seconds / 60), rem = Math.round(seconds % 60)
  return rem > 0 ? `${mins}m ${rem}s` : `${mins}m`
}

function bucketOfTool(item: ToolItem): { readonly bucket: TimelineBucket; readonly distinctKey?: string; readonly weight?: number } {
  if (isSwarmToolName(item.name || item.verb || '')) return { bucket: 'swarm' }
  const file = fileToolOf(item)
  if (file) return { bucket: file.kind === 'read' || file.kind === 'outline' ? 'read' : 'edit', distinctKey: file.path }
  const verbLower = (item.verb || '').replace(/[_-]+/g, ' ').trim().toLowerCase()
  const key = item.path || item.arg
  if (EDIT_VERB_RE.test(verbLower)) return { bucket: 'edit', ...(key ? { distinctKey: key } : {}) }
  if (READ_VERB_RE.test(verbLower)) return { bucket: 'read', ...(key ? { distinctKey: key } : {}) }
  if (SPAWN_VERB_RE.test(verbLower) || SPAWN_NAME_RE.test((item.name || '').trim().toLowerCase())) {
    const batch = Number(/^(\d+) agents?\b/.exec(item.arg || '')?.[1] ?? 1)
    return { bucket: 'spawn', weight: Number.isFinite(batch) && batch > 0 ? batch : 1 }
  }
  return { bucket: CAT_BUCKET[classifyToolItem(item).category] ?? 'other' }
}

function formatBucketPhrase(bucket: TimelineBucket, n: number): string {
  const s = n === 1 ? '' : 's'
  switch (bucket) {
    case 'edit': return `Edited ${n} file${s}`
    case 'command': return `Ran ${n} command${s}`
    case 'read': return `Read ${n} file${s}`
    case 'swarm': return `Immortals · ${n} action${s}`
    case 'spawn': return n === 1 ? 'Started an agent' : `Started ${n} agents`
    case 'search': return `Ran ${n} search${n === 1 ? '' : 'es'}`
    case 'web': return `${n} web lookup${s}`
    case 'mcp': return `${n} MCP call${s}`
    case 'skill': return `Used ${n} skill${s}`
    case 'agent': return `${n} agent step${s}`
    case 'other': return `Used ${n} tool${s}`
  }
}

function buildLiveHeadlinePhrase(blocks: readonly Block[], tools: readonly ToolItem[]): string {
  const workingTool = tools.findLast(item => item.state === 'working')
  if (workingTool && isSwarmToolName(workingTool.name)) {
    const p = swarmPreviewOf(workingTool)
    return `${p.verb} ${p.target}`.trim()
  }
  if (workingTool) {
    const file = fileToolOf(workingTool)
    if (file?.kind === 'patch' || file?.kind === 'outline') {
      const base = file.path.split(/[\\/]/).pop() || file.path
      return `${file.kind === 'patch' ? 'Patching' : 'Outlining'} ${base}`
    }
  }
  return liveActivityPhrase(blocks)
}

function buildSettledHeadline(blocks: readonly Block[], tools: readonly ToolItem[], members: number): string {
  if (tools.length === 0) {
    if (members > 0) return members === 1 ? 'Started 1 agent' : `Started ${members} agents`
    if (blocks.some(b => b.kind === 'thinking')) return 'Thought it through'
    return blocks.some(b => b.kind === 'notice' && b.error) ? 'Runtime error' : 'Runtime notice'
  }
  const buckets = new Map<TimelineBucket, Set<string>>(), kept = new Set<string>()
  let spawnedByCalls = 0, workers = 0, target = ''
  for (let i = 0; i < tools.length; i++) {
    const item = tools[i]!, notRead = keptOnComputer(item)
    if (notRead !== undefined) { kept.add(notRead); continue }
    const { bucket, distinctKey, weight } = bucketOfTool(item)
    if (bucket === 'swarm' && !toolHasFailed(item) && item.state === 'done') {
      const spawn = swarmSpawnSummaryOf(item)
      if (spawn) { workers += spawn.count; target = spawn.displayTarget }
    }
    if (bucket === 'spawn') spawnedByCalls += weight ?? 1
    let set = buckets.get(bucket)
    if (!set) { set = new Set(); buckets.set(bucket, set) }
    set.add(distinctKey || `call:${i}`)
  }
  const ranked = [...buckets.entries()]
    .map(([b, keys]) => [b, b === 'spawn' ? Math.max(keys.size, members, spawnedByCalls) : keys.size] as const)
    .sort((a, b) => {
      if (workers && (a[0] === 'swarm' || b[0] === 'swarm')) return a[0] === 'swarm' ? -1 : 1
      if (a[0] === 'other' && b[0] !== 'other') return 1
      if (b[0] === 'other' && a[0] !== 'other') return -1
      return b[1] !== a[1] ? b[1] - a[1] : BUCKET_PRIORITY[a[0]] - BUCKET_PRIORITY[b[0]]
    })
  const parts = ranked.slice(0, 3).map(([bucket, count]) =>
    bucket === 'swarm' && workers > 0
      ? (workers === 1 ? `Started ${target}` : `${workers} workers started`)
      : formatBucketPhrase(bucket, count))
  const overflow = ranked.slice(3).reduce((sum, [, count]) => sum + count, 0)
  if (overflow > 0) parts.push(`+${overflow} more`)
  if (kept.size > 0) parts.push(`${parts.length ? 'kept' : 'Kept'} ${kept.size === 1 ? [...kept][0] || 'a result' : `${kept.size} files`} on ${localMachineLabel()}`)
  return parts.join(' · ')
}

/** Pure aggregate summary for a group of activity blocks (reused in header & tests). */
export function summarizeToolTimeline(blocks: readonly Block[], running: boolean): ToolTimelineStats {
  const tools: ToolItem[] = []
  let stepCount = 0, adds = 0, dels = 0, failures = 0, totalDurationSec = 0, hasDiffTools = false, members = 0
  for (const block of blocks) {
    if (block.kind === 'tools') {
      stepCount += block.items.length
      for (const item of block.items) {
        tools.push(item)
        const failed = toolHasFailed(item)
        if (failed) failures += 1
        const file = fileToolOf(item)
        if (file && (file.kind === 'edit' || file.kind === 'write' || file.kind === 'patch')) hasDiffTools = true
        if (!failed) {
          const st = fileToolStats(item)
          if (st) { adds += st.adds; dels += st.dels }
        }
        totalDurationSec += parseDurationSeconds(item.dur)
      }
    } else {
      stepCount += 1
      if (block.kind === 'notice' && block.error) failures += 1
      else if (block.kind === 'agents') {
        members += block.members.length
        for (const m of block.members) if (m.status === 'failed') failures += 1
      }
    }
  }
  return {
    stepCount, toolCount: tools.length, adds, dels, failures, totalDurationSec,
    durationLabel: formatTotalDuration(totalDurationSec),
    headline: running ? buildLiveHeadlinePhrase(blocks, tools) : buildSettledHeadline(blocks, tools, members),
    hasDiffTools,
  }
}

interface PreviewEntry {
  readonly key: string
  readonly state: 'working' | 'done' | 'failed'
  readonly category: string
  readonly icon: ReturnType<typeof classifyToolItem>['icon']
  readonly badge: string
  readonly target: string
  readonly metaPill?: string
  readonly metaTone?: 'neutral' | 'ok' | 'failed' | 'working' | 'accent'
  readonly dur?: string
}

function selectLivePreviewEntries(tools: readonly ToolItem[]): PreviewEntry[] {
  const working: ToolItem[] = []
  let recentSettled: ToolItem | undefined
  for (const item of tools) {
    if (item.state === 'working') working.push(item)
    else recentSettled = item
  }
  if (working.length === 0) return []
  const chosen: ToolItem[] = []
  if (recentSettled && working.length < 3) chosen.push(recentSettled)
  chosen.push(...working.slice(-(3 - chosen.length)))
  return chosen.map(item => {
    const semantic = classifyToolItem(item, toolLabelOf(item.verb))
    return {
      key: item.id,
      state: toolState(item),
      category: semantic.category,
      icon: semantic.icon,
      badge: semantic.badge,
      target: semantic.category === 'shell' && semantic.command ? `$ ${commandGist(semantic.command)}` : semantic.target,
      ...(semantic.metaPill ? { metaPill: semantic.metaPill, ...(semantic.metaTone ? { metaTone: semantic.metaTone } : {}) } : {}),
      ...(item.dur && item.dur !== '0.0s' && item.state !== 'working' ? { dur: item.dur } : {}),
    }
  })
}

function StepRow({ kind, state, dot, children }: {
  readonly kind: string; readonly state: string; readonly dot?: boolean; readonly children: ReactElement
}): ReactElement {
  return <div className="tool-timeline__step" data-kind={kind} data-state={state}>
    {dot && <span className="tool-timeline__node" aria-hidden="true" />}
    <div className="tool-timeline__content">{children}</div>
  </div>
}

const TimelineBlockStep = memo(function TimelineBlockStep({ block }: { readonly block: Block }): ReactElement | null {
  if (block.kind === 'thinking') {
    const excerpt = thinkingHeadingOf(block.text) || thinkingTailOf(block.text)
    const state = block.streaming ? 'working' : 'thinking'
    return <StepRow kind="thinking" state={state} dot={state === 'working'}>
      <details className="thinkrow tool-timeline__think">
        <summary>
          <span className="frow__icon"><Icon name="brain" size={13} /></span>
          <span className="frow__label">Reasoning</span>
          {excerpt && <><span className="frow__sep">·</span><span className="frow__excerpt">{excerpt}{block.streaming ? ' …' : ''}</span></>}
        </summary>
        <div className="thinkrow__body">{block.text}</div>
      </details>
    </StepRow>
  }
  if (block.kind === 'tools') {
    return <>
      {block.items.map(item => {
        const failed = toolHasFailed(item), state = toolState(item)
        return <StepRow key={item.id} kind="tool" state={state} dot={state === 'working' || state === 'failed'}>
          {isSwarmToolName(item.name) ? <SwarmToolCard item={item} failed={failed} inTimeline /> : <ToolCallRow item={item} label={toolLabelOf(item.verb)} />}
        </StepRow>
      })}
    </>
  }
  if (block.kind === 'agents') {
    const state = block.members.some(m => m.status === 'failed') ? 'failed'
      : block.members.some(m => m.status === 'working' || m.status === 'running') ? 'working' : 'done'
    return <StepRow kind="agents" state={state} dot={state === 'working' || state === 'failed'}>
      <AgentsCard members={block.members} />
    </StepRow>
  }
  if (block.kind === 'checkpoint') {
    return <StepRow kind="checkpoint" state="checkpoint">
      <div className="frow frow--sys tool-timeline__checkpoint">
        <span className="frow__icon"><Icon name="clock" size={13} /></span>
        <span className="frow__label">Checkpoint</span>
        <span className="frow__sep">·</span>
        <span className="frow__excerpt">turn {block.turn} end · <span className="add">+{block.adds}</span> <span className="del">−{block.dels}</span> cumulative</span>
      </div>
    </StepRow>
  }
  if (block.kind === 'notice') {
    const state = block.error ? 'failed' : 'done'
    const long = block.text.length > 320 || block.text.split('\n').length > 4
    return <StepRow kind="notice" state={state} dot={state === 'failed'}>
      {long ? (
        <details className="activity-notice">
          <summary><span>{block.text.split('\n')[0]!.slice(0, 160)}</span><Icon name="chevron" size={12} /></summary>
          <OutputViewer text={block.text} label="Activity details" />
        </details>
      ) : (
        <div className={`frow frow--sys${block.error ? ' frow--err' : ''}`}>
          {!block.error && <span className="frow__icon"><Icon name="info" size={13} /></span>}
          <span className="frow__excerpt frow__excerpt--wrap" title={block.text.length > 160 ? block.text : undefined}>{block.text}</span>
        </div>
      )}
    </StepRow>
  }
  return null
})

/** Deduplicate saved artifacts by ID, keeping only the latest version (or last occurrence on ties). */
export function dedupeArtifacts(tools: readonly ToolItem[]): ArtifactRef[] {
  const byId = new Map<string, ArtifactRef>()
  const order: string[] = []
  for (const item of tools) {
    const artifact = artifactOfTool(item)
    if (!artifact) continue
    const existing = byId.get(artifact.id)
    if (!existing) { byId.set(artifact.id, artifact); order.push(artifact.id) }
    else if (artifact.version >= existing.version) {
      byId.set(artifact.id, existing.embed && artifact.embed === undefined ? { ...artifact, embed: true } : artifact)
    }
  }
  return order.map(id => byId.get(id)!)
}

export const ToolTimelineGroup = memo(function ToolTimelineGroup({ blocks, active, turnActive, defaultOpen = false }: {
  readonly blocks: readonly Block[]
  readonly active: boolean
  readonly turnActive: boolean
  readonly defaultOpen?: boolean
}): ReactElement {
  const { tools, liveAgents, hasThinkingStream } = useMemo(() => {
    const t: ToolItem[] = []
    let live = 0, thinking = false
    for (const b of blocks) {
      if (b.kind === 'tools') t.push(...b.items)
      else if (b.kind === 'thinking' && b.streaming) thinking = true
      else if (b.kind === 'agents') for (const m of b.members) if (m.status === 'working' || m.status === 'running') live += 1
    }
    return { tools: t, liveAgents: live, hasThinkingStream: thinking }
  }, [blocks])
  const running = active || hasThinkingStream || tools.some(i => i.state === 'working') || (turnActive && liveAgents > 0)
  const [expanded, setExpanded] = useState(defaultOpen)
  const [inspected, setInspected] = useState(defaultOpen)
  const [diffCmd, setDiffCmd] = useState<ToolTimelineDiffCommand>({ mode: 'default', rev: 0 })

  const stats = useMemo(() => summarizeToolTimeline(blocks, running), [blocks, running])
  const livePreview = useMemo(() => (running && !expanded ? selectLivePreviewEntries(tools) : []), [running, expanded, tools])
  const artifacts = useMemo(() => dedupeArtifacts(tools), [tools])
  const hasSwarm = tools.some(i => isSwarmToolName(i.name))
  const showBulkToolbar = stats.toolCount > 4
  const hasDiff = stats.adds > 0 || stats.dels > 0

  const summaryTitle = useMemo(() => {
    const meta: string[] = []
    if (stats.adds > 0 || stats.dels > 0) meta.push([stats.adds > 0 ? `+${stats.adds}` : '', stats.dels > 0 ? `−${stats.dels}` : ''].filter(Boolean).join(' '))
    if (stats.stepCount > 0) meta.push(`${stats.stepCount} ${stats.stepCount === 1 ? 'step' : 'steps'}`)
    if (stats.durationLabel) meta.push(stats.durationLabel)
    if (stats.failures > 0) meta.push(`${stats.failures} failed`)
    return meta.length > 0 ? `${stats.headline} · ${meta.join(' · ')}` : stats.headline
  }, [stats])

  const errorNoticeOnly = !running && blocks.length > 0
    && blocks.every((b): b is Extract<Block, { readonly kind: 'notice' }> => b.kind === 'notice' && b.error)
  if (errorNoticeOnly) {
    return <div className="tool-timeline-wrap tool-timeline tool-timeline--inline-error" data-failed="true">
      {blocks.map(notice => {
        const trimmed = notice.text.trim(), lines = trimmed.split('\n')
        if (trimmed.length > 260 || lines.length > 3) {
          return <details key={notice.id} className="tool-timeline__inline-error-fold">
            <summary className="tool-timeline__inline-error-summary">
              <span className="tool-timeline__inline-error-line">{(lines.find(l => l.trim()) ?? trimmed).slice(0, 180)}</span>
              <span className="tool-timeline__chev" aria-hidden="true"><Icon name="chevron" size={12} /></span>
            </summary>
            <div className="tool-timeline__inline-error-body"><OutputViewer text={notice.text} label="Error details" /></div>
          </details>
        }
        return <p key={notice.id} className="tool-timeline__inline-error" {...(active ? { role: 'alert' } : {})}>{trimmed || notice.text}</p>
      })}
    </div>
  }

  return <div
    className={`tool-timeline-wrap tool-timeline${running ? ' is-running' : ''}${stats.failures > 0 ? ' has-failures' : ''}`}
    data-immortals={hasSwarm || undefined}
    data-running={running || undefined}
    data-expanded={expanded || undefined}
    data-failed={stats.failures > 0 || undefined}
  >
    <details
      className={`activity-group${running ? ' is-running' : ''}`}
      open={expanded}
      onToggle={e => { const open = e.currentTarget.open; setExpanded(open); if (open) setInspected(true) }}
    >
      <summary className="tool-timeline__header" title={summaryTitle}>
        {running ? (
          <>
            <span className="tool-timeline__mark-wrap" aria-hidden="true"><XerxesThinkingMark size={13} active={running} className="tool-timeline__mark" /></span>
            <span className="tool-timeline__headline tool-timeline__headline--live">
              <span className="tool-timeline__working">Working</span>
              <span className="tool-timeline__sep" aria-hidden="true">·</span>
              <span className="tool-timeline__phrase">{stats.headline}</span>
            </span>
          </>
        ) : (
          <span className="tool-timeline__headline">
            {stats.headline}
            {liveAgents > 0 && <span className="tool-timeline__pending"> · {liveAgents} agent{liveAgents === 1 ? '' : 's'} still running</span>}
          </span>
        )}
        {stats.failures > 0 && (
          <span className="tool-timeline__failed"><span className="tool-timeline__sep" aria-hidden="true">·</span><span>{stats.failures} failed</span></span>
        )}
        {!running && !expanded && hasDiff && (
          <span className="tool-timeline__recap" aria-label={`${stats.adds} additions, ${stats.dels} deletions`}>
            {stats.adds > 0 && <span className="add">+{stats.adds}</span>}
            {stats.dels > 0 && <span className="del">−{stats.dels}</span>}
          </span>
        )}
        <span className="tool-timeline__chev" aria-hidden="true"><Icon name="chevron" size={12} /></span>
      </summary>

      <div className="activity-group__body tool-timeline__body">
        {(expanded || inspected) && (
          <ToolTimelineDiffContext.Provider value={diffCmd}>
            {(stats.stepCount > 0 || showBulkToolbar) && (
              <div className="tool-timeline__toolbar">
                <span className="tool-timeline__toolbar-meta">
                  {hasDiff && (
                    <span className="tool-timeline__meta tool-timeline__meta--diff" aria-label={`${stats.adds} additions, ${stats.dels} deletions`}>
                      {stats.adds > 0 && <span className="add">+{stats.adds}</span>}
                      {stats.dels > 0 && <span className="del">−{stats.dels}</span>}
                    </span>
                  )}
                  {hasDiff && (stats.stepCount > 0 || stats.durationLabel) && <span className="tool-timeline__meta-sep" aria-hidden="true">·</span>}
                  {stats.stepCount > 0 && <span className="tool-timeline__meta tool-timeline__meta--steps">{stats.stepCount} {stats.stepCount === 1 ? 'step' : 'steps'}</span>}
                  {stats.stepCount > 0 && stats.durationLabel && <span className="tool-timeline__meta-sep" aria-hidden="true">·</span>}
                  {stats.durationLabel && <span className="tool-timeline__meta tool-timeline__meta--dur">{stats.durationLabel}</span>}
                </span>
                {showBulkToolbar && stats.hasDiffTools && (
                  <div className="tool-timeline__toolbar-actions">
                    <button type="button" className="tool-timeline__action" onClick={() => setDiffCmd(p => ({ mode: p.mode === 'expand' ? 'collapse' : 'expand', rev: p.rev + 1 }))}>
                      {diffCmd.mode === 'expand' ? 'Collapse all diffs' : 'Expand all diffs'}
                    </button>
                  </div>
                )}
              </div>
            )}
            <div className="tool-timeline__rail">{blocks.map(block => <TimelineBlockStep key={block.id} block={block} />)}</div>
          </ToolTimelineDiffContext.Provider>
        )}
      </div>
    </details>
    {hasSwarm && <ImmortalsBoardLink />}
    {!expanded && running && livePreview.length > 0 && (
      <div className="tool-timeline__live-strip" aria-label="Live tool progress">
        {livePreview.map(entry => (
          <div key={entry.key} className="tool-timeline__live-row" data-state={entry.state} data-category={entry.category}>
            {(entry.state === 'working' || entry.state === 'failed') && <span className="tool-timeline__live-dot" aria-hidden="true" />}
            <span className="tool-timeline__live-icon" aria-hidden="true"><Icon name={entry.icon} size={12} /></span>
            <span className="tool-timeline__live-badge">{entry.badge}</span>
            {entry.target && <code className="tool-timeline__live-target" title={entry.target}>{entry.target}</code>}
            {entry.metaPill && <span className="tool-timeline__live-meta" data-tone={entry.metaTone ?? 'neutral'}>{entry.metaPill}</span>}
            {entry.dur && <span className="tool-timeline__live-dur">{entry.dur}</span>}
          </div>
        ))}
      </div>
    )}
    {!expanded && artifacts.length > 0 && (
      <div className="tool-timeline__outside">{artifacts.map(artifact => <ArtifactCard key={artifact.id} artifact={artifact} />)}</div>
    )}
  </div>
})
