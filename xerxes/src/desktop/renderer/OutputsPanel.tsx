// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useCallback, useEffect, useRef, useState, type ReactElement } from 'react'
import { desktopCall } from './desktopRpc.js'
import { useDesktopNavigation } from './DesktopPanels.js'
import { Icon } from './Icon.js'
import { isMacPlatform } from './runModeView.js'
import type { Snapshot } from './store.js'

export interface TaskOutput { readonly path: string; readonly turn: number; readonly size: number; readonly modifiedAt: number }
export interface TaskOutputs { readonly cwd: string; readonly outputs: readonly TaskOutput[] }
const SCRIPT = /\.(py|sh|bash|zsh|js|mjs|cjs|ts|rb|pl|r|ps1|bat|ipynb)$/i
export const fileSize = (bytes: number): string => bytes < 1_000 ? `${bytes} B` : bytes < 1_000_000 ? `${(bytes / 1_000).toFixed(bytes < 10_000 ? 1 : 0)} KB` : `${(bytes / 1_000_000).toFixed(1)} MB`
const ago = (at: number, now: number): string => { const s = Math.max(0, Math.round((now - at) / 1000)), m = Math.round(s / 60), h = Math.round(m / 60); return s < 60 ? 'just now' : m < 60 ? `${m} min ago` : h < 24 ? `${h} h ago` : new Date(at).toLocaleDateString() }

export function taskOutputsView(value: unknown): TaskOutputs | null {
  if (!value || typeof value !== 'object') return null
  const item = value as Record<string, unknown>
  if (typeof item.cwd !== 'string' || !Array.isArray(item.outputs)) return null
  return {
    cwd: item.cwd,
    outputs: item.outputs.flatMap(raw => {
      const { path, turn, size, modified_at: modifiedAt } = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>
      return typeof path === 'string' && path && typeof turn === 'number' && typeof size === 'number' && typeof modifiedAt === 'number' ? [{ path, turn, size, modifiedAt }] : []
    }),
  }
}

export function groupOutputs(outputs: readonly TaskOutput[]): { readonly results: TaskOutput[]; readonly scripts: TaskOutput[] } {
  const byTime = [...outputs].sort((a, b) => b.modifiedAt - a.modifiedAt || a.path.localeCompare(b.path))
  const scratch = (p: string) => SCRIPT.test(p) || /(^|\/)(_|\.)/.test(p) || /(^|\/)__pycache__\//.test(p)
  return { results: byTime.filter(o => !scratch(o.path)), scripts: byTime.filter(o => scratch(o.path)) }
}

export function useTaskOutputs(snap: Snapshot): { readonly outputs: TaskOutputs | null; readonly error: string; readonly refresh: () => void } {
  const [outputs, setOutputs] = useState<TaskOutputs | null>(null), [error, setError] = useState('')
  const task = `${snap.sessionKey}\u0000${snap.currentId}`, latest = useRef(task), online = snap.connection === 'online'
  latest.current = task
  const refresh = useCallback(() => {
    if (!online) return
    const asked = task
    desktopCall(window.xerxes, snap.sessionKey, 'outputs.list', {})
      .then(result => { if (latest.current === asked) { setOutputs(taskOutputsView(result)); setError('') } })
      .catch((failure: unknown) => {
        if (latest.current !== asked) return
        const msg = failure instanceof Error ? failure.message : String(failure)
        if (/no active session/i.test(msg)) { setOutputs({ cwd: snap.cwd, outputs: [] }); setError('') }
        else setError(/unknown method/i.test(msg) ? 'The Outputs list needs the latest runtime.' : msg)
      })
  }, [online, snap.sessionKey, snap.cwd, task])
  useEffect(() => { setOutputs(null) }, [task])
  useEffect(() => { if (!snap.turnActive) refresh() }, [refresh, snap.turnActive])
  return { outputs, error, refresh }
}

function OutputRow({ output, cwd, now }: { output: TaskOutput; cwd: string; now: number }): ReactElement {
  const navigate = useDesktopNavigation(), [failure, setFailure] = useState('')
  const slash = output.path.lastIndexOf('/'), name = output.path.slice(slash + 1), folder = slash > 0 ? output.path.slice(0, slash) : ''
  const host = (typeof window === 'undefined' ? {} : window.xerxes) as { fileAction?: (a: 'open' | 'reveal', p: string, c: string) => Promise<{ ok: boolean; error?: string }> }
  const act = (action: 'open' | 'reveal') => { setFailure(''); void host.fileAction?.(action, output.path, cwd).then(r => { if (!r.ok) setFailure(r.error ?? 'Could not open the file.') }).catch((e: unknown) => setFailure(e instanceof Error ? e.message : String(e))) }
  return <li className="output-row"><button type="button" className="output-row__main" title={`Preview ${output.path}`} onClick={() => navigate('files', output.path)}><Icon name="file" size={15} /><span className="output-row__text"><span className="output-row__name">{name}</span><span className="output-row__meta">{[folder, fileSize(output.size), `turn ${output.turn}`, ago(output.modifiedAt, now)].filter(Boolean).join(' · ')}</span></span></button>{host.fileAction && <span className="output-row__actions"><button type="button" className="btn btn--ghost" onClick={() => act('open')} title="Open in its default app">Open</button><button type="button" className="btn btn--ghost" onClick={() => act('reveal')} title={isMacPlatform() ? 'Show in Finder' : 'Reveal in folder'}>Show</button></span>}{failure && <p className="output-row__error" role="alert">{failure}</p>}</li>
}

export function OutputsList({ snap }: { snap: Snapshot }): ReactElement {
  const { outputs, error, refresh } = useTaskOutputs(snap), now = Date.now()
  if (error) return <><p className="usage__error" role="alert">{error}</p><button type="button" className="btn" disabled={snap.connection !== 'online'} onClick={refresh}>Retry</button></>
  if (!outputs) return <p className="usage__empty" role="status">{snap.connection === 'online' ? 'Looking for the files this task wrote…' : 'Outputs appear when the runtime is connected.'}</p>
  if (!outputs.outputs.length) return <p className="usage__empty">Nothing written yet. Files this task creates, by any tool or script, appear here.</p>
  const { results, scripts } = groupOutputs(outputs.outputs)
  return <div className="outputs">{[{ id: 'outputs-results', title: 'Results', sub: `${results.length} file${results.length === 1 ? '' : 's'}`, list: results }, { id: 'outputs-scripts', title: 'Scripts and scratch files', sub: String(scripts.length), list: scripts }].map(s => s.list.length > 0 && <section key={s.id} className="usage__section" aria-labelledby={s.id}><header className="usage__head"><h3 id={s.id}>{s.title}</h3><span className="usage__sub">{s.sub}</span></header><ul className="output-list">{s.list.map(o => <OutputRow key={o.path} output={o} cwd={outputs.cwd} now={now} />)}</ul></section>)}</div>
}

export const OutputsPanel = ({ snap }: { snap: Snapshot }): ReactElement => <div className="usage"><OutputsList snap={snap} /></div>
