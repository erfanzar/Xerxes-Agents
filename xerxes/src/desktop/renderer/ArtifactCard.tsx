// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { memo, useEffect, useRef, useState, type ReactElement } from 'react'
import { Icon, type IconName } from './Icon.js'
import { useDesktopNavigation } from './DesktopPanels.js'
import { ArtifactWidgetEmbed, decodeHtmlEntities } from './WidgetFrame.js'
import type { Block, ToolItem } from './types.js'

export interface ArtifactRef { readonly id: string; readonly title: string; readonly version: number; readonly action: 'created' | 'updated'; readonly kind: string; readonly embed?: boolean }

const RESULT = /^(Created|Updated) artifact "(.*)" \(id ([A-Za-z0-9_-]+), version (\d+)\)/s
const AGY_ARTIFACT_TOOLS = new Set(['write_file', 'edit_file', 'write_to_file', 'replace_file_content', 'multi_replace_file_content'])
const AGY_EDIT_TOOLS = new Set(['edit_file', 'replace_file_content', 'multi_replace_file_content'])
const AGY_BRAIN_ARTIFACT_PATH_RE = /(?:^|[\\/])\.gemini[\\/]antigravity(?:-cli)?[\\/]brain[\\/][^\\/]+[\\/]([^\\/]+)$/i
const AGY_BRAIN_ARTIFACT_EXT_RE = /\.(?:md|markdown|html|htm|png|jpe?g|gif|webp|svg)$/i
const KIND_LABELS: Record<string, string> = { markdown: 'Document', html: 'Interactive', image: 'Image', code: 'Code' }
const KIND_ICONS: Record<string, IconName> = { html: 'spark', image: 'eye', code: 'code', markdown: 'file' }

const canonicalToolTail = (name: string | undefined): string => ((typeof name === 'string' ? name : '').split(/[.:/]/).pop() ?? '').trim().replace(/([a-z0-9])([A-Z])/g, '$1_$2').replace(/[\s-]+/g, '_').toLowerCase()
const asRecord = (v: unknown): Readonly<Record<string, unknown>> | null => v !== null && typeof v === 'object' && !Array.isArray(v) ? (v as Readonly<Record<string, unknown>>) : null
const cleanStr = (v: unknown): string => (typeof v === 'string' ? v.trim() : '')
const rawJsonString = (v: unknown): string => typeof v === 'string' ? v : v !== null && v !== undefined && typeof v === 'object' ? JSON.stringify(v) : ''

function parseJsonObject(raw: string | undefined): Readonly<Record<string, unknown>> | null {
  const t = typeof raw === 'string' ? raw.trim() : ''
  if (!t.startsWith('{') || !t.endsWith('}')) return null
  try { return asRecord(JSON.parse(t)) } catch { return null }
}

function kindOfArtifactFilename(filename: string): string {
  const l = filename.toLowerCase()
  return l.endsWith('.html') || l.endsWith('.htm') ? 'html' : /\.(?:png|jpe?g|gif|webp|svg)$/i.test(l) ? 'image' : l.endsWith('.md') || l.endsWith('.markdown') ? 'markdown' : l.endsWith('.txt') ? 'text' : l.includes('.') ? 'code' : 'markdown'
}

function humanizeArtifactTitle(filename: string, content = ''): string {
  const heading = content ? /^\s*#[ \t]+([^\n]+?)[ \t]*#*[ \t]*(?:\n|$)/.exec(content) : null
  if (heading?.[1]?.trim()) return heading[1].trim()
  const stem = filename.replace(/\.(?:md|markdown|html|htm|txt|png|jpe?g|gif|webp|svg)$/i, '').trim()
  if (!stem) return filename || 'Artifact'
  return /[_-]/.test(stem) && stem === stem.toLowerCase()
    ? stem.split(/[_-]+/).filter(Boolean).map(p => p[0]!.toUpperCase() + p.slice(1)).join(' ')
    : stem[0]!.toUpperCase() + stem.slice(1)
}

function brainArtifactFilenameOf(rawPath: string): string {
  const f = AGY_BRAIN_ARTIFACT_PATH_RE.exec(rawPath.trim())?.[1]?.trim() ?? ''
  return f && !f.startsWith('.') && !/\.metadata\.json$/i.test(f) && AGY_BRAIN_ARTIFACT_EXT_RE.test(f) ? f : ''
}

function firstLocationPathOf(locations: unknown): string {
  if (!Array.isArray(locations)) return ''
  for (const entry of locations) {
    if (typeof entry === 'string' && entry.trim()) return entry.trim()
    const r = asRecord(entry), p = cleanStr(r?.path) || cleanStr(r?.uri)
    if (p) return p
  }
  return ''
}

export function parseArtifactResult(result: string): Omit<ArtifactRef, 'kind'> | null {
  const m = RESULT.exec(result.trim())
  return m ? { action: m[1] === 'Created' ? 'created' : 'updated', title: m[2]!, id: m[3]!, version: Number(m[4]) } : null
}

export function artifactOfTool(
  item: Pick<ToolItem, 'name' | 'state' | 'output' | 'input'> & { readonly path?: string; readonly artifactId?: string; readonly artifact_id?: string },
): ArtifactRef | null {
  if (item.state !== 'done') return null
  if (item.name === 'ArtifactTool') {
    const parsed = typeof item.output === 'string' ? parseArtifactResult(item.output) : null
    if (!parsed) return null
    const input = parseJsonObject(item.input)
    return { ...parsed, kind: typeof input?.kind === 'string' ? input.kind : 'markdown', ...(input?.embed === true ? { embed: true } : {}) }
  }
  const tail = canonicalToolTail(item.name), input = parseJsonObject(item.input), output = parseJsonObject(item.output)
  const explicitArtifactId = cleanStr(item.artifact_id) || cleanStr(item.artifactId) || cleanStr(output?.artifact_id) || cleanStr(output?.artifactId)
  if (!AGY_ARTIFACT_TOOLS.has(tail) && !explicitArtifactId) return null
  const rawPath = cleanStr(input?.Path) || cleanStr(input?.path) || cleanStr(input?.file_path) || cleanStr(input?.TargetFile) || cleanStr(item.path)
  const meta = asRecord(input?.ArtifactMetadata) ?? asRecord(input?.artifact_metadata) ?? asRecord(input?.artifactMetadata)
  const brainFilename = rawPath ? brainArtifactFilenameOf(rawPath) : ''
  if (!explicitArtifactId && !meta && !brainFilename) return null
  const baseFromPath = rawPath ? rawPath.replace(/[\\/]+$/, '').split(/[\\/]/).pop() ?? '' : ''
  const filename = explicitArtifactId.startsWith('agy:') ? explicitArtifactId.slice(4) : brainFilename || baseFromPath
  const id = explicitArtifactId || (filename ? `agy:${filename}` : '')
  if (!id) return null
  const content = cleanStr(input?.Content) || cleanStr(input?.content) || cleanStr(input?.CodeContent)
  const explicitTitle = cleanStr(meta?.Title) || cleanStr(meta?.title) || cleanStr(input?.title)
  const isEdit = AGY_EDIT_TOOLS.has(tail) || input?.Append === true || input?.append === true
  return {
    id, title: decodeHtmlEntities(explicitTitle || humanizeArtifactTitle(filename || id.replace(/^agy:/, ''), content)),
    version: 1, action: isEdit ? 'updated' : 'created', kind: cleanStr(input?.kind) || kindOfArtifactFilename(filename || id),
  }
}

export function artifactFromToolResultPayload(payload: Readonly<Record<string, unknown>>, fallbackInput = ''): ArtifactRef | null {
  if (payload.permitted === false || (typeof payload.error === 'string' && payload.error.trim())) return null
  const output = rawJsonString(payload.return_value ?? payload.result ?? payload.output), input = rawJsonString(payload.arguments) || fallbackInput
  const explicitArtifactId = cleanStr(payload.artifact_id) || cleanStr(payload.artifactId)
  const path = cleanStr(payload.path) || cleanStr(asRecord(payload.diff)?.path) || firstLocationPathOf(payload.locations)
  return artifactOfTool({ name: cleanStr(payload.name), state: 'done', input, output, ...(path ? { path } : {}), ...(explicitArtifactId ? { artifact_id: explicitArtifactId } : {}) })
}

export function subscribeArtifactEvents(sessionId: string | undefined, onSaved: (saved: ArtifactRef) => void): () => void {
  const pendingInputs = new Map<string, string>()
  return window.xerxes.onEvent(({ type, payload }) => {
    if (sessionId !== undefined && typeof payload.session_id === 'string' && payload.session_id !== sessionId) return
    const callId = cleanStr(payload.tool_call_id) || cleanStr(payload.id)
    if (type === 'tool_call') {
      const rawArgs = rawJsonString(payload.arguments)
      if (callId && rawArgs) {
        if (pendingInputs.size >= 64) { const oldest = pendingInputs.keys().next().value; if (oldest !== undefined) pendingInputs.delete(oldest) }
        pendingInputs.set(callId, rawArgs)
      }
      return
    }
    if (type !== 'tool_result') return
    const fallbackInput = callId ? (pendingInputs.get(callId) ?? '') : ''
    if (callId) pendingInputs.delete(callId)
    const saved = artifactFromToolResultPayload(payload, fallbackInput)
    if (saved) onSaved(saved)
  })
}

export function latestArtifactId(blocks: readonly Block[]): string | undefined {
  let newest: ArtifactRef | undefined, created: ArtifactRef | undefined, titled: ArtifactRef | undefined, inRound = true
  for (let i = blocks.length - 1; i >= 0; i -= 1) {
    const block = blocks[i]!
    if (block.kind !== 'tools') continue
    for (let j = block.items.length - 1; j >= 0; j -= 1) {
      const tool = block.items[j]!
      if (/^EnterPlanMode(Tool)?$/.test(tool.name)) { inRound = false; continue }
      const artifact = artifactOfTool(tool)
      if (!artifact) continue
      newest ??= artifact
      if (!inRound) continue
      if (/^plan\b/i.test(artifact.title)) titled ??= artifact
      if (artifact.action === 'created') created ??= artifact
    }
    if (!inRound && newest) break
  }
  return (titled ?? created ?? newest)?.id
}

export function ArtifactToast({ sessionId, showingArtifacts }: { sessionId: string; showingArtifacts: boolean }): ReactElement | null {
  const open = useDesktopNavigation(), [toast, setToast] = useState<Omit<ArtifactRef, 'kind'> | null>(null), [paused, setPaused] = useState(false)
  const showing = useRef(showingArtifacts); showing.current = showingArtifacts
  useEffect(() => subscribeArtifactEvents(sessionId, saved => { if (!showing.current) setToast(saved) }), [sessionId])
  useEffect(() => { if (!toast || paused) return; const t = setTimeout(() => setToast(null), 8000); return () => clearTimeout(t) }, [toast, paused])
  if (!toast) return null
  return <div className="artifact-toast" role="status" aria-live="polite" onMouseEnter={() => setPaused(true)} onMouseLeave={() => setPaused(false)}
    onFocus={() => setPaused(true)} onBlur={e => { if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setPaused(false) }}>
    <span className="artifact-toast__icon" aria-hidden="true"><Icon name="file" size={14} /></span>
    <span className="artifact-toast__text"><strong className="artifact-toast__title" title={toast.title}>{toast.title}</strong><span className="artifact-toast__meta">{toast.action === 'created' ? 'New artifact' : `Updated · v${toast.version}`}</span></span>
    <button type="button" className="artifact-card__open" onClick={() => { open('docs', toast.id); setToast(null) }}><span>Open</span><span className="artifact-card__arrow" aria-hidden="true">→</span></button>
    <button type="button" className="artifact-toast__close" aria-label="Dismiss" onClick={() => setToast(null)}><Icon name="close" size={12} /></button>
  </div>
}

export const ArtifactCard = memo(function ArtifactCard({ artifact }: { artifact: ArtifactRef }): ReactElement {
  const open = useDesktopNavigation(), isInteractive = artifact.kind === 'html'
  const [previewOpen, setPreviewOpen] = useState(isInteractive && artifact.embed === true)
  const versionBadge = artifact.version > 1 ? `v${artifact.version}` : artifact.action === 'created' ? 'New' : ''
  return <div className="artifact-card" data-kind={artifact.kind} data-interactive={isInteractive || undefined} data-expanded={previewOpen || undefined} role="group" aria-label={`Artifact: ${artifact.title}`}>
    <div className="artifact-card__row">
      <span className="artifact-card__icon" data-kind={artifact.kind} aria-hidden="true"><Icon name={KIND_ICONS[artifact.kind] ?? 'note'} size={15} /></span>
      <div className="artifact-card__main" title={artifact.title}>
        <strong className="artifact-card__title">{artifact.title}</strong>
        <span className="artifact-card__meta">
          <span className="artifact-card__pill artifact-card__pill--kind" data-kind={artifact.kind}>{KIND_LABELS[artifact.kind] ?? 'Text'}</span>
          {versionBadge && <span className={`artifact-card__pill ${artifact.version > 1 ? 'artifact-card__pill--ver' : 'artifact-card__pill--new'}`}>{versionBadge}</span>}
        </span>
      </div>
      <span className="artifact-card__actions">
        {isInteractive && <button type="button" className="artifact-card__preview" aria-expanded={previewOpen} onClick={() => setPreviewOpen(v => !v)}><Icon name="eye" size={12} /><span>{previewOpen ? 'Hide' : 'Preview'}</span></button>}
        <button type="button" className="artifact-card__open" data-interactive={isInteractive || undefined} aria-label={`Open ${artifact.title}`} onClick={() => { if (isInteractive && previewOpen) setPreviewOpen(false); open('docs', artifact.id) }}><span>Open</span><span className="artifact-card__arrow" aria-hidden="true">→</span></button>
      </span>
    </div>
    {isInteractive && previewOpen && <div className="artifact-card__embed"><ArtifactWidgetEmbed key={`${artifact.id}:${artifact.version}`} artifactId={artifact.id} title={artifact.title} embedded /></div>}
  </div>
})
