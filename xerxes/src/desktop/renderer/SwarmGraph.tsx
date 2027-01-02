// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { memo, useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type ReactElement } from 'react'
import { XerxesLogoMark } from './BrandMark.js'
import { Icon } from './Icon.js'
import { usePerfPaused } from './pageVisibility.js'
import {
  computeSwarmTimeline, exportSwarmGraphGif, layoutBattlefieldGraph, layoutMentionsGraph, normalizeSwarmGraphMode,
  type BattlefieldZone, type ExportSwarmGraphGifResult, type PositionedMentionEdge, type PositionedMentionNode,
  type SwarmGraphMemberNode, type SwarmGraphModeInput, type SwarmGraphViewMode, type SwarmReplayPacing, type SwarmReplaySpeed,
} from './swarmGraphModel.js'
import type { SwarmBoardMessage, SwarmStatusSnapshot } from './swarmState.js'
import { SimurghSprite } from './XerxesSprites.js'

export interface SwarmGraphProps {
  readonly status: SwarmStatusSnapshot | null
  readonly messages: readonly SwarmBoardMessage[]
  readonly onInspectMember?: (name: string) => void
  readonly initialMode?: SwarmGraphModeInput
  readonly initialStep?: number
  readonly initialHideInactive?: boolean
  readonly initialExpandAll?: boolean
  readonly initialPacing?: SwarmReplayPacing
  readonly initialSpeed?: SwarmReplaySpeed
  readonly initialPinnedMember?: string | null
  readonly onExportGif?: () => Promise<ExportSwarmGraphGifResult> | ExportSwarmGraphGifResult
}

const SPEED_OPTIONS: readonly SwarmReplaySpeed[] = [0.5, 1, 2, 4]
const DENSE_MENTIONS_EDGE_THRESHOLD = 14
const roleCaption = (role: SwarmGraphMemberNode['role']): string =>
  role === 'coordinator' ? 'Coordinator' : role === 'narrator' ? 'Narrator' : role === 'monitor' ? 'Monitor' : 'Worker'
const stateCaption = (s: SwarmGraphMemberNode['state']): string => (s === 'error' ? 'needs attention' : s === 'killed' ? 'stopped' : s)
const isActivateKey = (e: KeyboardEvent<SVGElement>): boolean => e.key === 'Enter' || e.key === ' '

function Marker({ id, refX, size, d, cls }: { id: string; refX: string; size: string; d: string; cls: string }): ReactElement {
  return (
    <marker id={id} viewBox="0 0 10 10" refX={refX} refY="5" markerWidth={size} markerHeight={size} orient="auto-start-reverse">
      <path d={d} className={cls} />
    </marker>
  )
}

export const SwarmGraph = memo(function SwarmGraph({
  status, messages, onInspectMember, initialMode = 'battlefield', initialStep,
  initialHideInactive = false, initialExpandAll = false, initialPacing = 'even',
  initialSpeed = 1, initialPinnedMember = null, onExportGif,
}: SwarmGraphProps): ReactElement {
  const perfPaused = usePerfPaused()
  const timeline = useMemo(() => computeSwarmTimeline(status, messages), [status, messages])
  const totalPosts = timeline.totalPosts
  const clampedInitial = initialStep === undefined ? totalPosts : Math.max(0, Math.min(totalPosts, Math.trunc(initialStep)))

  const [mode, setMode] = useState<SwarmGraphViewMode>(() => normalizeSwarmGraphMode(initialMode))
  const [step, setStep] = useState<number>(clampedInitial)
  const [pinnedToLive, setPinnedToLive] = useState<boolean>(initialStep === undefined || clampedInitial >= totalPosts)
  const [playing, setPlaying] = useState<boolean>(false)
  const [hideInactive, setHideInactive] = useState<boolean>(initialHideInactive)
  const [expandAll, setExpandAll] = useState<boolean>(initialExpandAll)
  const [pacing, setPacing] = useState<SwarmReplayPacing>(initialPacing)
  const [speed, setSpeed] = useState<SwarmReplaySpeed>(initialSpeed)
  const [hoveredMember, setHoveredMember] = useState<string | null>(null)
  const [pinnedMember, setPinnedMember] = useState<string | null>(initialPinnedMember)
  const [exportStatus, setExportStatus] = useState<'idle' | 'exporting' | 'saved' | 'error'>('idle')
  const [exportNote, setExportNote] = useState<string>('')
  const [stageWidth, setStageWidth] = useState<number>(680)
  const stageRef = useRef<HTMLDivElement>(null)
  const markerPrefix = useId().replace(/[^a-zA-Z0-9_-]/g, '')

  useEffect(() => {
    if (pinnedToLive || step > totalPosts) setStep(totalPosts)
  }, [totalPosts, pinnedToLive, step])

  useEffect(() => {
    const node = stageRef.current
    if (!node || typeof ResizeObserver === 'undefined') return
    const update = (): void => { const n = Math.round(node.clientWidth); if (n >= 300) setStageWidth(n) }
    update()
    const obs = new ResizeObserver(update)
    obs.observe(node)
    return () => obs.disconnect()
  }, [])

  useEffect(() => {
    if (!playing || perfPaused) return
    if (step >= totalPosts) { setPlaying(false); setPinnedToLive(true); return }
    const timer = setTimeout(() => {
      setStep(prev => { const next = Math.min(totalPosts, prev + 1); if (next >= totalPosts) { setPlaying(false); setPinnedToLive(true) } return next })
    }, timeline.stepDelayMs(step + 1, pacing, speed))
    return () => clearTimeout(timer)
  }, [playing, perfPaused, step, totalPosts, pacing, speed, timeline])

  useEffect(() => {
    if (exportStatus !== 'saved' && exportStatus !== 'error') return
    const timer = setTimeout(() => { setExportStatus('idle'); setExportNote('') }, 3200)
    return () => clearTimeout(timer)
  }, [exportStatus])

  const effectiveStep = pinnedToLive ? totalPosts : Math.max(0, Math.min(totalPosts, step))
  const frame = useMemo(() => timeline.frameAt(effectiveStep), [timeline, effectiveStep])
  const isLive = effectiveStep === totalPosts && (pinnedToLive || !playing)
  const mentionsLayout = useMemo(() => mode === 'mentions' ? layoutMentionsGraph(frame, { hideInactive, expandAll, width: Math.max(460, stageWidth), height: 410 }) : null, [mode, frame, hideInactive, expandAll, stageWidth])
  const battlefieldLayout = useMemo(() => mode === 'battlefield' ? layoutBattlefieldGraph(frame, { width: Math.max(660, stageWidth), height: 510 }) : null, [mode, frame, stageWidth])
  const effectivePinned = useMemo(() => pinnedMember && mentionsLayout?.nodes.some(n => n.member.name === pinnedMember) ? pinnedMember : null, [pinnedMember, mentionsLayout])
  const focus = hoveredMember ?? effectivePinned
  const isDense = mode === 'mentions' && mentionsLayout !== null && mentionsLayout.edges.length > DENSE_MENTIONS_EDGE_THRESHOLD
  const hoveredNode = useMemo(() => hoveredMember ? frame.members.find(m => m.name === hoveredMember) ?? null : null, [hoveredMember, frame.members])

  const { connectedToFocus, focusedEdgeCount, orderedEdges } = useMemo(() => {
    if (!mentionsLayout) return { connectedToFocus: null as Set<string> | null, focusedEdgeCount: 0, orderedEdges: [] as PositionedMentionEdge[] }
    const related = focus ? new Set<string>([focus]) : null
    let count = 0
    const ambient: PositionedMentionEdge[] = [], emphasized: PositionedMentionEdge[] = []
    for (const pe of mentionsLayout.edges) {
      const hit = focus !== null && (pe.edge.from === focus || pe.edge.to === focus)
      if (hit) { count += 1; related?.add(pe.edge.from); related?.add(pe.edge.to) }
      if (hit || (!isLive && pe.edge.isActive)) emphasized.push(pe)
      else ambient.push(pe)
    }
    return { connectedToFocus: related, focusedEdgeCount: count, orderedEdges: [...ambient, ...emphasized] }
  }, [mentionsLayout, focus, isLive])

  const jumpTo = (next: number): void => {
    const c = Math.max(0, Math.min(totalPosts, Math.trunc(next)))
    setPlaying(false); setStep(c); setPinnedToLive(c >= totalPosts)
  }
  const togglePlay = (): void => {
    if (!totalPosts) return
    if (playing) { setPlaying(false); return }
    if (effectiveStep >= totalPosts) setStep(0)
    setPinnedToLive(false); setPlaying(true)
  }
  const jumpToLive = (): void => { setPlaying(false); setStep(totalPosts); setPinnedToLive(true) }

  const handleExportGif = async (): Promise<void> => {
    if (!totalPosts || exportStatus === 'exporting') return
    setExportStatus('exporting'); setExportNote('')
    try {
      const res = onExportGif ? await onExportGif() : exportSwarmGraphGif({ timeline, mode, pacing, speed, hideInactive, expandAll, title: status?.title || 'Xerxes Immortals' })
      setExportStatus(res.ok ? 'saved' : 'error')
      setExportNote(res.ok ? `Saved ${res.filename}` : res.error || 'GIF export failed')
    } catch (err) {
      setExportStatus('error'); setExportNote(err instanceof Error ? err.message : 'GIF export failed')
    }
  }

  const progressPct = totalPosts > 0 ? Math.round((effectiveStep / totalPosts) * 1000) / 10 : 100
  const hasContent = frame.members.length > 0 || totalPosts > 0
  const svgMinWidth = mode === 'battlefield' && battlefieldLayout ? Math.min(battlefieldLayout.width, 560) : mentionsLayout ? Math.min(mentionsLayout.width, 440) : 0
  const needsHorizontalScroll = hasContent && svgMinWidth > 0 && stageWidth < svgMinWidth

  const renderMentionEdge = (pe: PositionedMentionEdge): ReactElement => {
    const hit = focus !== null && (pe.edge.from === focus || pe.edge.to === focus)
    const dimmed = focus !== null && !hit, hi = hit || (!isLive && pe.edge.isActive), ambDense = isDense && focus === null && !hi
    const markerId = hi ? `${markerPrefix}-arrow-active` : pe.dashed ? `${markerPrefix}-arrow-broadcast` : `${markerPrefix}-arrow-mention`
    const showBadge = !ambDense && !pe.dashed && (pe.edge.count > 1 || (hit && focusedEdgeCount <= 12))
    const sw = hi ? (hit && focusedEdgeCount > 16 ? 1.65 : Math.max(2.1, pe.strokeWidth)) : ambDense ? 1.3 : Math.max(1.35, pe.strokeWidth)
    return (
      <g key={pe.edge.id} className="swarm-graph__edge" data-kind={pe.edge.kind} data-active={hi ? 'true' : undefined} data-dense={ambDense ? 'true' : undefined} data-dimmed={dimmed ? 'true' : undefined}>
        <path d={pe.path} fill="none" strokeWidth={sw} strokeDasharray={pe.dashed ? '4 3' : undefined} markerEnd={`url(#${markerId})`} />
        {showBadge && (
          <g className="swarm-graph__edge-label" transform={`translate(${pe.labelX}, ${pe.labelY})`}>
            <rect x={-9} y={-7} width={18} height={14} rx={4} />
            <text x={0} y={0} textAnchor="middle" dominantBaseline="central">{pe.edge.count}</text>
          </g>
        )}
      </g>
    )
  }

  const renderMentionNode = (node: PositionedMentionNode): ReactElement => {
    const { member: m } = node, dimmed = connectedToFocus !== null && !connectedToFocus.has(m.name), isPinned = effectivePinned === m.name
    const x = node.x - node.width / 2, y = node.y - node.height / 2, sx = x + 10, sy = node.y - 7
    const badge = m.allCount > 0 ? `@all ${m.allCount}` : '', bw = badge ? Math.max(38, badge.length * 6.3 + 12) : 0
    const togglePin = (): void => setPinnedMember(c => (c === m.name ? null : m.name))
    return (
      <g key={m.name} className="swarm-graph__node" role="button" tabIndex={0} aria-pressed={isPinned}
        aria-label={`${m.name} (${roleCaption(m.role)}, ${stateCaption(m.state)}, ${m.postCount} posts)`}
        data-coordinator={m.isCoordinator ? 'true' : undefined} data-state={m.state}
        data-no-mention={m.postedWithoutMention ? 'true' : undefined} data-active-sender={!isLive && m.isActiveSender ? 'true' : undefined}
        data-hovered={hoveredMember === m.name ? 'true' : undefined} data-pinned={isPinned ? 'true' : undefined} data-dimmed={dimmed ? 'true' : undefined}
        onMouseEnter={() => setHoveredMember(m.name)} onMouseLeave={() => setHoveredMember(c => (c === m.name ? null : c))}
        onFocus={() => setHoveredMember(m.name)} onBlur={() => setHoveredMember(c => (c === m.name ? null : c))}
        onClick={e => { e.stopPropagation(); togglePin() }}
        onKeyDown={e => { if (isActivateKey(e)) { e.preventDefault(); e.stopPropagation(); togglePin() } }}
      >
        <title>{`@${m.name} · ${roleCaption(m.role)} · ${stateCaption(m.state)} · ${m.postCount} posts`}</title>
        <rect className="swarm-graph__pill" x={x} y={y} width={node.width} height={node.height} rx={Math.max(node.rx, Math.round(node.height / 2))} strokeDasharray={m.postedWithoutMention ? '3 3' : undefined} />
        <g transform={`translate(${sx}, ${sy})`}><SimurghSprite role={m.spriteRole} state={m.spriteState} size={14} animate={false} /></g>
        <circle className="swarm-graph__node-dot" data-state={m.state} cx={sx + 16.5} cy={sy + 2} r={2.5} />
        <text className="swarm-graph__node-label" x={sx + 23} y={node.y} dominantBaseline="central">{node.displayLabel}</text>
        {badge && (
          <g className="swarm-graph__all-badge" transform={`translate(${x + node.width - bw + 6}, ${y - 10})`}>
            <rect x={0} y={0} width={bw} height={15} rx={7.5} />
            <text x={bw / 2} y={7.5} textAnchor="middle" dominantBaseline="central">{badge}</text>
          </g>
        )}
      </g>
    )
  }

  const renderZone = (z: BattlefieldZone): ReactElement => {
    if (z.id === 'coordinator') {
      const slot = z.slots[0], clickable = Boolean(slot && onInspectMember)
      const prog = Math.max(0, Math.min(1, z.progressRatio ?? 0)), act = Math.max(0, Math.min(1 - prog, z.activeRatio ?? 0))
      const tx = z.x + 16, ty = z.y + 68, tw = z.width - 32, dw = prog > 0 ? Math.max(4, Math.round(tw * prog)) : 0, aw = act > 0 ? Math.max(3, Math.round(tw * act)) : 0
      const re = z.x + z.width - 16
      return (
        <g key={z.id} className="swarm-battlefield__zone swarm-battlefield__zone--command" data-zone={z.id} data-tone={z.tone} data-hovered={slot && hoveredMember === slot.member.name ? 'true' : undefined}>
          <rect className="swarm-battlefield__zone-outer" x={z.x} y={z.y} width={z.width} height={z.height} rx={z.radius} />
          <g className="swarm-battlefield__coord" role={clickable ? 'button' : undefined} tabIndex={clickable ? 0 : undefined} aria-label={`Coordinator (${z.sublabel})`}
            onMouseEnter={() => slot && setHoveredMember(slot.member.name)} onMouseLeave={() => setHoveredMember(null)}
            onFocus={() => slot && setHoveredMember(slot.member.name)} onBlur={() => setHoveredMember(null)}
            onClick={() => slot && onInspectMember?.(slot.member.name)}
            onKeyDown={e => { if (clickable && slot && isActivateKey(e)) { e.preventDefault(); onInspectMember?.(slot.member.name) } }}
          >
            <title>{slot ? `@${slot.member.name} · Coordinator · ${z.sublabel}` : `Coordinator · ${z.sublabel}`}</title>
            {slot && <g transform={`translate(${z.x + 16}, ${z.y + 17})`}><SimurghSprite role="coordinator" state={slot.member.spriteState} size={14} animate={false} /></g>}
            <text className="swarm-battlefield__coord-title" x={z.x + 38} y={z.y + 24} dominantBaseline="central">{z.label}</text>
            <text className="swarm-battlefield__status-tag" x={re - 12} y={z.y + 24} textAnchor="end" dominantBaseline="central">{z.statusTag}</text>
            <circle className="swarm-battlefield__status-dot" data-tone={z.tone} cx={re - 3} cy={z.y + 24} r={3} />
            <text className="swarm-battlefield__coord-sub" x={z.x + 38} y={z.y + 46} dominantBaseline="central">{z.sublabel}</text>
            {frame.totalWorkers > 0 && (
              <>
                <text className="swarm-battlefield__coord-pct" x={re} y={z.y + 46} textAnchor="end" dominantBaseline="central">{`${Math.round(prog * 100)}%`}</text>
                <rect className="swarm-battlefield__progress-track" x={tx} y={ty} width={tw} height={3.5} rx={1.75} />
                {dw > 0 && <rect className="swarm-battlefield__progress-done" x={tx} y={ty} width={dw} height={3.5} rx={1.75} />}
                {aw > 0 && <rect className="swarm-battlefield__progress-active" x={tx + dw} y={ty} width={Math.min(aw, Math.max(0, tw - dw))} height={3.5} rx={dw > 0 ? 0 : 1.75} />}
              </>
            )}
          </g>
        </g>
      )
    }
    const clickable = Boolean(onInspectMember)
    return (
      <g key={z.id} className="swarm-battlefield__zone" data-zone={z.id} data-tone={z.tone}>
        <rect className="swarm-battlefield__zone-outer" x={z.x} y={z.y} width={z.width} height={z.height} rx={z.radius} />
        <circle className="swarm-battlefield__status-dot" data-tone={z.tone} cx={z.x + 16} cy={z.y + 17} r={3} />
        <text className="swarm-battlefield__zone-title" x={z.x + 26} y={z.y + 17} dominantBaseline="central">{z.label}</text>
        <text className="swarm-battlefield__zone-count" x={z.x + z.width - 14} y={z.y + 17} textAnchor="end" dominantBaseline="central">{z.statusTag}</text>
        <line className="swarm-battlefield__zone-divider" x1={z.x} y1={z.y + 34} x2={z.x + z.width} y2={z.y + 34} />
        {z.slots.map(s => (
          <g key={s.member.name} className="swarm-battlefield__member" role={clickable ? 'button' : undefined} tabIndex={clickable ? 0 : undefined}
            aria-label={`@${s.member.name} (${roleCaption(s.member.role)}, ${stateCaption(s.member.state)})`}
            data-state={s.member.state} data-hovered={hoveredMember === s.member.name ? 'true' : undefined}
            onMouseEnter={() => setHoveredMember(s.member.name)} onMouseLeave={() => setHoveredMember(c => (c === s.member.name ? null : c))}
            onFocus={() => setHoveredMember(s.member.name)} onBlur={() => setHoveredMember(c => (c === s.member.name ? null : c))}
            onClick={() => onInspectMember?.(s.member.name)}
            onKeyDown={e => { if (clickable && isActivateKey(e)) { e.preventDefault(); onInspectMember?.(s.member.name) } }}
          >
            <title>{`@${s.member.name} · ${roleCaption(s.member.role)} · ${stateCaption(s.member.state)}${s.member.currentActivity ? ` · ${s.member.currentActivity}` : ''}`}</title>
            <rect className="swarm-battlefield__slot-plate" x={z.x + 6} y={s.y - 12} width={z.width - 12} height={24} rx={6} />
            <g transform={`translate(${z.x + 14}, ${s.y - s.spriteSize / 2})`}><SimurghSprite role={s.member.spriteRole} state={s.member.spriteState} size={s.spriteSize} animate={false} /></g>
            <text className="swarm-battlefield__member-label" x={z.x + 36} y={s.y} dominantBaseline="central">{s.displayLabel}</text>
            {s.caption && <text className="swarm-battlefield__member-caption" x={z.x + z.width - 26} y={s.y} textAnchor="end" dominantBaseline="central">{s.caption}</text>}
            <circle className="swarm-battlefield__member-dot" data-state={s.member.state} cx={z.x + z.width - 16} cy={s.y} r={3} />
          </g>
        ))}
        {z.overflowCount > 0 && <text className="swarm-battlefield__overflow-text" x={z.x + 14} y={z.y + z.height - 14} dominantBaseline="central">{`+${z.overflowCount} more`}</text>}
      </g>
    )
  }

  return (
    <div className="swarm-graph" data-mode={mode} onKeyDown={e => { if (e.key === 'Escape' && effectivePinned !== null) { e.preventDefault(); e.stopPropagation(); setPinnedMember(null) } }}>
      <div className="swarm-graph__replay" role="region" aria-label="Immortals timeline replay">
        <div className="swarm-graph__transport">
          <button type="button" className="swarm-graph__tbtn" aria-label="Jump to start" title="Jump to start" disabled={totalPosts === 0 || effectiveStep === 0} onClick={() => jumpTo(0)}><span aria-hidden="true">|‹</span></button>
          <button type="button" className="swarm-graph__tbtn" aria-label="Previous step" title="Previous post" disabled={totalPosts === 0 || effectiveStep === 0} onClick={() => jumpTo(effectiveStep - 1)}><span aria-hidden="true">‹</span></button>
          <button type="button" className={`swarm-graph__tbtn swarm-graph__tbtn--play${playing ? ' is-playing' : ''}`} aria-label={playing ? 'Pause replay' : 'Play replay'} title={playing ? 'Pause replay' : 'Play replay'} disabled={totalPosts === 0} onClick={togglePlay}><Icon name={playing ? 'pause' : 'play'} size={12} /></button>
          <button type="button" className="swarm-graph__tbtn" aria-label="Next step" title="Next post" disabled={totalPosts === 0 || effectiveStep >= totalPosts} onClick={() => jumpTo(effectiveStep + 1)}><span aria-hidden="true">›</span></button>
        </div>
        <input type="range" className="swarm-graph__slider" aria-label="Replay timeline"
          aria-valuetext={totalPosts === 0 ? 'No posts' : isLive ? 'Live' : `Post ${effectiveStep} of ${totalPosts}`}
          min={0} max={Math.max(1, totalPosts)} step={1} value={totalPosts === 0 ? 0 : effectiveStep} disabled={totalPosts === 0}
          style={{ ['--swarm-progress' as string]: `${progressPct}%` }} onChange={e => jumpTo(Number(e.target.value))} />
        <button type="button" className="swarm-graph__live" data-live={isLive ? 'true' : undefined} aria-pressed={isLive}
          title={isLive ? 'Following live Immortals updates' : 'Jump back to live head'} onClick={jumpToLive}>
          <span className="swarm-graph__live-dot" aria-hidden="true" /><span>Live</span>
        </button>
      </div>

      <div className="swarm-graph__controls">
        <div className="swarm-graph__summary-col">
          <div className="swarm-graph__summary">
            {isLive ? (
              <><strong>{totalPosts} {totalPosts === 1 ? 'post' : 'posts'}</strong>{totalPosts > 0 && <span className="swarm-graph__duration"> over {timeline.durationLabel}</span>}</>
            ) : (
              <><strong>#{frame.step} / {totalPosts}</strong><span className="swarm-graph__duration"> · {frame.elapsedLabel}</span>{frame.currentMessage && <span className="swarm-graph__step-author"> · @{frame.currentMessage.agent}</span>}</>
            )}
          </div>
          <button type="button" className="swarm-graph__export" aria-label="Export Immortals graph as animated GIF" title="Export GIF"
            disabled={totalPosts === 0 || exportStatus === 'exporting'} onClick={() => void handleExportGif()}>
            <Icon name="download" size={12} />
            <span>{exportStatus === 'exporting' ? 'Exporting…' : exportStatus === 'saved' ? 'Saved GIF' : exportStatus === 'error' ? 'Export failed' : 'Export GIF'}</span>
          </button>
          {exportNote && <span className="swarm-graph__export-note" role={exportStatus === 'error' ? 'alert' : 'status'}>{exportNote}</span>}
        </div>

        <div className="swarm-graph__options">
          <div className="swarm-graph__mode" role="radiogroup" aria-label="Graph view mode">
            {(['battlefield', 'mentions'] as const).map(m => (
              <button key={m} type="button" role="radio" className={`swarm-graph__mode-btn${mode === m ? ' is-selected' : ''}`} aria-checked={mode === m} onClick={() => setMode(m)}>
                {m === 'battlefield' ? 'Map' : 'Mentions'}
              </button>
            ))}
          </div>
          {mode === 'mentions' && ([
            ['Hide inactive', hideInactive, () => setHideInactive(p => !p)],
            ['Expand @all', expandAll, () => setExpandAll(p => !p)],
          ] as const).map(([label, checked, onClick]) => (
            <button key={label} type="button" role="switch" aria-checked={checked} className={`swarm-graph__toggle${checked ? ' is-on' : ''}`} onClick={onClick}>
              <span className="swarm-graph__switch" aria-hidden="true"><span className="swarm-graph__switch-thumb" /></span>
              <span>{label}</span>
            </button>
          ))}
          <select className="swarm-graph__select" aria-label="Replay pacing" value={pacing} onChange={e => setPacing(e.target.value as SwarmReplayPacing)}>
            <option value="even">Even pacing</option><option value="realtime">Real time</option>
          </select>
          <select className="swarm-graph__select swarm-graph__select--speed" aria-label="Replay speed" value={String(speed)}
            onChange={e => { const p = Number(e.target.value) as SwarmReplaySpeed; if (SPEED_OPTIONS.includes(p)) setSpeed(p) }}>
            {SPEED_OPTIONS.map(o => <option key={o} value={String(o)}>{o}×</option>)}
          </select>
        </div>
      </div>

      {mode === 'mentions' && (effectivePinned !== null || isDense) && (
        <div className="swarm-graph__tracebar" role="status">
          {effectivePinned !== null ? (
            <span className="swarm-graph__trace-pill" data-pinned="true">
              <span>Tracing <strong>@{effectivePinned}</strong></span>
              {onInspectMember && (<><span className="swarm-graph__trace-sep" aria-hidden="true">·</span><button type="button" className="swarm-graph__trace-action" onClick={() => onInspectMember(effectivePinned)}>Inspect</button></>)}
              <span className="swarm-graph__trace-sep" aria-hidden="true">·</span>
              <button type="button" className="swarm-graph__trace-clear" onClick={() => setPinnedMember(null)}>Clear</button>
            </span>
          ) : <span className="swarm-graph__trace-hint">Hover or click a member to trace mentions</span>}
        </div>
      )}

      <div className="swarm-graph__stage" ref={stageRef} style={needsHorizontalScroll ? { justifyContent: 'flex-start' } : undefined} onClick={() => { if (effectivePinned !== null) setPinnedMember(null) }}>
        {!hasContent ? (
          <div className="swarm-graph__empty">
            <XerxesLogoMark size={48} className="swarm-graph__logo" decorative />
            <p className="swarm-graph__empty-title">Immortals Graph ready</p>
            <p className="swarm-graph__empty-sub">Start an Immortals run with <code>/immortals &lt;task&gt;</code> to see members, progress and mentions here.</p>
          </div>
        ) : mode === 'battlefield' && battlefieldLayout ? (
          <svg className="swarm-graph__svg swarm-graph__svg--battlefield" viewBox={`0 0 ${battlefieldLayout.width} ${battlefieldLayout.height}`} style={{ minWidth: `${svgMinWidth}px`, margin: 'auto' }}
            role="img" aria-label={`Immortals map showing ${frame.doneCount} of ${frame.totalWorkers} workers completed`}>
            <defs>
              <Marker id={`${markerPrefix}-bf-done`} refX="8.2" size="6.2" d="M 1 1.7 L 9 5 L 1 8.3 L 3 5 z" cls="swarm-graph__marker--done" />
              <Marker id={`${markerPrefix}-bf-msg`} refX="8.2" size="6.2" d="M 1 1.7 L 9 5 L 1 8.3 L 3 5 z" cls="swarm-graph__marker--msg" />
              <Marker id={`${markerPrefix}-bf-wait`} refX="8.2" size="6.2" d="M 1 1.7 L 9 5 L 1 8.3 L 3 5 z" cls="swarm-graph__marker--wait" />
            </defs>
            <g className="swarm-battlefield__zones">{battlefieldLayout.zones.map(renderZone)}</g>
            <g className="swarm-battlefield__dispatches">
              {battlefieldLayout.dispatches.map(d => (
                <g key={d.id} className="swarm-battlefield__vector" data-kind={d.kind}>
                  <path className="swarm-battlefield__vector-path" d={d.path} fill="none" strokeDasharray={d.dashed ? '5 4' : undefined}
                    markerEnd={`url(#${markerPrefix}-bf-${d.kind === 'tasks_done' ? 'done' : d.kind === 'waiting_on' ? 'wait' : 'msg'})`} />
                </g>
              ))}
            </g>
          </svg>
        ) : mentionsLayout ? (
          <svg className="swarm-graph__svg swarm-graph__svg--mentions" viewBox={`0 0 ${mentionsLayout.width} ${mentionsLayout.height}`} style={{ minWidth: `${svgMinWidth}px`, margin: 'auto' }}
            role="img" aria-label={`Immortals Mentions graph with ${mentionsLayout.nodes.length} members and ${mentionsLayout.edges.length} links`}>
            <defs>
              <Marker id={`${markerPrefix}-arrow-mention`} refX="8" size="6.5" d="M 1 2 L 9 5 L 1 8 z" cls="swarm-graph__marker--mention" />
              <Marker id={`${markerPrefix}-arrow-active`} refX="8" size="6.8" d="M 1 2 L 9 5 L 1 8 z" cls="swarm-graph__marker--active" />
              <Marker id={`${markerPrefix}-arrow-broadcast`} refX="8" size="6" d="M 1 2 L 9 5 L 1 8 z" cls="swarm-graph__marker--broadcast" />
            </defs>
            <g className="swarm-graph__edges-layer">{orderedEdges.map(renderMentionEdge)}</g>
            <g className="swarm-graph__nodes-layer">{mentionsLayout.nodes.map(renderMentionNode)}</g>
          </svg>
        ) : null}

        {hoveredNode && (
          <div className="swarm-graph__tooltip" role="tooltip">
            <div className="swarm-graph__tooltip-head">
              <SimurghSprite role={hoveredNode.spriteRole} state={hoveredNode.spriteState} size={16} animate={false} />
              <strong>@{hoveredNode.name}</strong>
              <span className="swarm-graph__tooltip-role">{roleCaption(hoveredNode.role)}</span>
              <span className="swarm-graph__tooltip-state" data-state={hoveredNode.state}>{stateCaption(hoveredNode.state)}</span>
            </div>
            <div className="swarm-graph__tooltip-meta">
              {hoveredNode.model && <span>{hoveredNode.model}</span>}
              <span>{hoveredNode.postCount} posts</span>
              {hoveredNode.allCount > 0 && <span>@all {hoveredNode.allCount}</span>}
              {mode === 'mentions' ? <span>{effectivePinned === hoveredNode.name ? 'Click to clear trace' : 'Click to trace'}</span> : onInspectMember && <span>Click to inspect</span>}
            </div>
            {hoveredNode.currentActivity && <div className="swarm-graph__tooltip-act">{hoveredNode.currentActivity}</div>}
          </div>
        )}
      </div>

      <footer className="swarm-graph__legend" aria-label="Graph legend">
        {mode === 'mentions' ? (
          <>
            <span className="swarm-graph__legend-item"><span className="swarm-graph__swatch swarm-graph__swatch--arrow" aria-hidden="true">→</span><span>@mention, width = count</span></span>
            <span className="swarm-graph__legend-item"><span className="swarm-graph__swatch swarm-graph__swatch--dashed-arrow" aria-hidden="true">⋯→</span><span>via @all</span></span>
            <span className="swarm-graph__legend-item"><span className="swarm-graph__swatch swarm-graph__swatch--dashed-pill" aria-hidden="true" /><span>posted with no mention</span></span>
            <span className="swarm-graph__legend-item"><span className="swarm-graph__legend-badge" aria-hidden="true">@all 2</span><span>@all posts (drawn by Expand @all)</span></span>
          </>
        ) : (
          <>
            <span className="swarm-graph__legend-item"><span className="swarm-graph__swatch swarm-graph__swatch--done" aria-hidden="true" /><span>Completed</span></span>
            <span className="swarm-graph__legend-item"><span className="swarm-graph__swatch swarm-graph__swatch--sent" aria-hidden="true" /><span>Dispatch sent</span></span>
            <span className="swarm-graph__legend-item">
              <span className="swarm-graph__swatch swarm-graph__swatch--wait" aria-hidden="true">
                <svg width="20" height="10" viewBox="0 0 20 10" fill="none" aria-hidden="true">
                  <line x1="1" y1="5" x2="14" y2="5" stroke="var(--x-meta)" strokeWidth="1.5" strokeDasharray="3 2.5" strokeLinecap="round" />
                  <path d="M 12 2.2 L 18 5 L 12 7.8 L 13.5 5 z" fill="var(--x-meta)" />
                </svg>
              </span>
              <span>Awaiting handoff</span>
            </span>
          </>
        )}
      </footer>
    </div>
  )
})
