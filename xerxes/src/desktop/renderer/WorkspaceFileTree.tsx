// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState, type ReactElement } from 'react'
import { desktopCall, desktopError, records, text, type RpcRecord } from './desktopRpc.js'
import { Icon, type IconName } from './Icon.js'

const isDir = (row: RpcRecord): boolean => row.meta === 'dir' || row.kind === 'directory'
const rowName = (row: RpcRecord): string => (text(row.label) || text(row.value)).replace(/\/$/, '').split('/').at(-1) ?? ''

export function sortTreeRows(rows: readonly RpcRecord[]): RpcRecord[] {
  const key = (row: RpcRecord): string => rowName(row).replace(/^\./, '').toLowerCase()
  return [...rows].sort((a, b) => Number(isDir(b)) - Number(isDir(a)) || key(a).localeCompare(key(b)) || rowName(a).localeCompare(rowName(b)))
}

export function fileAgeOf(iso: string, now = Date.now()): string {
  const at = Date.parse(iso)
  if (!iso || !Number.isFinite(at)) return ''
  const s = Math.max(0, Math.round((now - at) / 1000))
  return s < 60 ? 'now' : s < 3600 ? `${Math.floor(s / 60)}m` : s < 86400 ? `${Math.floor(s / 3600)}h` : `${Math.floor(s / 86400)}d`
}

const FILE_EXTS: ReadonlyArray<readonly [readonly string[], IconName, string]> = [
  [['ts', 'tsx'], 'file', 'ts'], [['js', 'jsx', 'mjs', 'cjs'], 'file', 'js'], [['md', 'mdx', 'txt', 'rst'], 'note', 'doc'],
  [['json', 'jsonc'], 'file', 'json'], [['yml', 'yaml', 'toml', 'ini', 'env'], 'settings', 'config'], [['css', 'scss', 'less'], 'file', 'css'],
  [['lock', 'lockb'], 'shield', 'lock'], [['png', 'jpg', 'jpeg', 'gif', 'svg', 'webp', 'ico', 'icns'], 'eye', 'image'],
  [['sh', 'bash', 'zsh'], 'terminal', 'shell'], [['py', 'rs', 'go', 'rb', 'java', 'c', 'cpp', 'h'], 'file', 'code'],
]

export function fileTypeOf(name: string): { icon: IconName; type: string } {
  const lower = name.toLowerCase(), ext = lower.includes('.') ? lower.slice(lower.lastIndexOf('.') + 1) : ''
  if (lower === 'dockerfile' || lower.startsWith('dockerfile.')) return { icon: 'stack', type: 'docker' }
  if (lower === 'license' || lower.startsWith('license.')) return { icon: 'file', type: 'plain' }
  const hit = FILE_EXTS.find(([exts]) => exts.includes(ext))
  return hit ? { icon: hit[1], type: hit[2] } : { icon: 'file', type: 'plain' }
}

export function WorkspaceFileTree({ sessionKey, path = './', selected, select, level = 1, changed }: {
  sessionKey: string; path?: string; selected: string; select: (path: string) => void; level?: number; changed?: ReadonlyMap<string, 'A' | 'M'>
}): ReactElement {
  const [rows, setRows] = useState<RpcRecord[]>([]), cachedRows = useRef<RpcRecord[]>([]), [offset, setOffset] = useState(0)
  const [more, setMore] = useState(false), [loading, setLoading] = useState(true), [error, setError] = useState(''), [retry, setRetry] = useState(0)
  useEffect(() => {
    let current = true
    setLoading(true); setError('')
    void desktopCall(window.xerxes, sessionKey, 'complete', { path_prefix: path, path_offset: offset })
      .then(result => {
        if (!current) return
        const next = records(result.completions)
        const fresh = offset ? next.filter(r => !cachedRows.current.some(e => e.value === r.value)) : next
        if (offset && next.length && !fresh.length) {
          setError('This workspace runtime cannot page folders. Filter by filename, or update the runtime and reopen Files.'); setMore(false)
        } else setMore(next.length === 50)
        cachedRows.current = sortTreeRows(offset ? [...cachedRows.current, ...fresh] : fresh)
        setRows(cachedRows.current)
      })
      .catch(reason => { if (current) setError(desktopError(reason)) })
      .finally(() => { if (current) setLoading(false) })
    return () => { current = false }
  }, [sessionKey, path, offset, retry])
  return (
    <div role={level === 1 ? 'tree' : 'group'} aria-label={level === 1 ? 'Workspace files' : undefined}>
      {rows.map(row => <FileTreeEntry key={text(row.value)} row={row} sessionKey={sessionKey} selected={selected} select={select} level={level} {...(changed ? { changed } : {})} />)}
      {loading && <p className="studio-muted" role="status">Loading folder…</p>}
      {error && <div role="alert">{error} <button type="button" className="btn" onClick={() => setRetry(v => v + 1)}>Retry folder</button></div>}
      {!loading && !error && !rows.length && <p className="studio-muted">Empty folder</p>}
      {more && !loading && !error && <button type="button" className="btn" onClick={() => setOffset(rows.length)}>Load more entries</button>}
    </div>
  )
}

function FileTreeEntry({ row, sessionKey, selected, select, level, changed }: {
  row: RpcRecord; sessionKey: string; selected: string; select: (path: string) => void; level: number; changed?: ReadonlyMap<string, 'A' | 'M'>
}): ReactElement {
  const path = text(row.value).replace(/^@/, ''), directory = isDir(row), name = rowName(row), type = directory ? null : fileTypeOf(name)
  const rel = path.replace(/^\.\//, '').replace(/\/$/, ''), status = !directory ? changed?.get(rel) : undefined
  const holdsChange = directory && changed !== undefined && [...changed.keys()].some(f => f.startsWith(rel + '/'))
  const [open, setOpen] = useState(false), [loaded, setLoaded] = useState(false)
  const age = !directory && !status ? fileAgeOf(text(row.modified_at)) : ''
  return (
    <div role="none">
      <button type="button" role="treeitem" aria-level={level} aria-expanded={directory ? open : undefined} aria-selected={!directory && selected === path}
        className="file-browser__entry" style={{ paddingLeft: 7 + (level - 1) * 16 }}
        title={(directory ? (open ? 'Collapse folder: ' : 'Expand folder: ') : 'Select file: ') + path}
        onClick={() => (directory ? (setOpen(v => !v), setLoaded(true)) : select(path))}
        onKeyDown={e => {
          if (directory && e.key === 'ArrowRight') { e.preventDefault(); setOpen(true); setLoaded(true) }
          else if (directory && e.key === 'ArrowLeft') { e.preventDefault(); setOpen(false) }
          else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
            e.preventDefault()
            const entries = [...e.currentTarget.closest('[role=tree]')!.querySelectorAll<HTMLButtonElement>('[role=treeitem]')].filter(i => !i.closest('[hidden]'))
            entries[entries.indexOf(e.currentTarget) + (e.key === 'ArrowDown' ? 1 : -1)]?.focus()
          }
        }}>
        <span className="file-tree__icon" data-type={type?.type ?? 'folder'}><Icon name={directory ? 'folder' : type!.icon} size={16} /></span>
        <span className="file-tree__name" data-change={status === 'A' ? 'added' : status === 'M' ? 'modified' : undefined}>{name}</span>
        {status && <span className="file-browser__badge file-tree__badge" data-change={status === 'A' ? 'added' : 'modified'} aria-label={status === 'A' ? 'Added' : 'Modified'}>{status}</span>}
        {holdsChange && <span className="file-tree__dot" aria-label="Contains changes" />}
        {age && <span className="file-tree__age">{age}</span>}
        {directory && <span className={'file-tree__chevron' + (open ? ' is-open' : '')}><Icon name="chevron" size={12} /></span>}
      </button>
      {directory && loaded && <div hidden={!open}><WorkspaceFileTree sessionKey={sessionKey} path={path.endsWith('/') ? path : path + '/'} selected={selected} select={select} level={level + 1} {...(changed ? { changed } : {})} /></div>}
    </div>
  )
}
