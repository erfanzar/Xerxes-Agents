// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** The documents a reply made, shown under it with a picture of the first page. */

import { memo, useEffect, useRef, useState, type ReactElement } from 'react'
import { isElsewhere, madeFileName, madeFileType, type FinishedReply, type MadeFile } from '../../client/madeFiles.js'
import { artifactOfTool } from './ArtifactCard.js'
import { desktopError, record, text } from './desktopRpc.js'
import { useDesktopNavigation } from './DesktopPanels.js'
import { Icon, type IconName } from './Icon.js'
import { fileSize } from './OutputsPanel.js'
import { isMacPlatform } from './runModeView.js'
import { store } from './store.js'
import type { Block } from './types.js'

const SHOWN = 3
const ICONS: readonly (readonly [RegExp, IconName])[] = [[/\.(?:html?)$/i, 'spark'], [/\.(?:png|jpe?g|gif|webp|svg)$/i, 'eye']]

export interface FileLook { readonly state: 'loading' | 'ready' | 'missing'; readonly image: string; readonly opensWith: string; readonly size?: number }
const LOADING: FileLook = { state: 'loading', image: '', opensWith: '' }

export function fileLookOf(value: unknown): FileLook {
  const reply = record(value)
  if (reply.ok !== true) return { state: reply.reason === 'missing' ? 'missing' : 'ready', image: '', opensWith: '' }
  const type = text(reply.media_type), data = text(reply.data)
  return {
    state: 'ready', opensWith: text(reply.opens_with).slice(0, 40), image: /^image\/(?:png|jpeg|gif|webp)$/.test(type) && data ? `data:${type};base64,${data}` : '',
    ...(typeof reply.size === 'number' ? { size: reply.size } : {}),
  }
}

/** Where a file went, said only when it is not simply in the task's own folder. */
export function placeOf(path: string): string {
  const parts = path.split(/[\\/]/).filter(Boolean), folder = parts.at(-2)
  return folder ? isElsewhere(path) ? `in ${folder}` : `in ${parts.slice(0, -1).join('/')}` : ''
}

function useFileLook(file: MadeFile, sessionKey: string): FileLook {
  const [look, setLook] = useState<FileLook>(LOADING)
  useEffect(() => {
    let current = true
    const call = typeof window === 'undefined' ? undefined : window.xerxes?.call
    if (!call) return
    void call('workspace.filePreview', { path: file.path, thumbnail: true, ...(isElsewhere(file.path) ? { allow_global: true } : {}), ...(sessionKey ? { session_key: sessionKey } : {}) })
      .then(fileLookOf).then(next => { if (current) setLook(next) }, () => { if (current) setLook({ ...LOADING, state: 'ready' }) })
    return () => { current = false }
  }, [file.path, file.modified_at, sessionKey])
  return look
}

export function MadeFileView({ file, look, wide, remote, failure, onPreview, onOpen, onShow }: {
  file: MadeFile; look: FileLook; wide: boolean; remote: boolean; failure: string; onPreview: () => void; onOpen?: () => void; onShow?: () => void
}): ReactElement {
  const name = madeFileName(file.path), missing = look.state === 'missing', icon = ICONS.find(([type]) => type.test(name))?.[1] ?? 'file'
  const meta = missing ? 'Moved or deleted' : [madeFileType(name), fileSize(look.size ?? file.size), placeOf(file.path), file.status === 'updated' ? 'updated' : ''].filter(Boolean).join(' · ')
  const showLabel = isMacPlatform() ? 'Show in Finder' : 'Show in folder', actions = !missing && !remote && (onOpen || onShow) && <span className="madefile__actions">
    {onOpen && <button type="button" className="btn" onClick={onOpen}>{look.opensWith ? `Open in ${look.opensWith}` : 'Open'}</button>}
    {onShow && (wide ? <button type="button" className="btn btn--ghost" onClick={onShow}>{showLabel}</button>
      : <button type="button" className="btn btn--ghost madefile__show" aria-label={`${showLabel}: ${name}`} title={showLabel} onClick={onShow}><Icon name="folder" size={15} /></button>)}
  </span>
  return <li className="madefile" data-wide={wide || undefined} data-missing={missing || undefined}>
    <button type="button" className="madefile__main" disabled={missing} aria-label={`Preview ${name}`} title={missing ? undefined : `Preview ${file.path}`} onClick={onPreview}>
      <span className="madefile__picture" data-state={look.image ? 'image' : look.state} aria-hidden="true">{look.image ? <img src={look.image} alt="" draggable={false} /> : <Icon name={icon} size={wide ? 22 : 16} />}</span>
      <span className="madefile__text"><strong className="madefile__name">{name}</strong><span className="madefile__meta">{meta}</span></span>
    </button>
    {actions}
    {failure && <p className="madefile__error" role="alert">{failure}</p>}
  </li>
}

function MadeFileCard({ file, wide }: { file: MadeFile; wide: boolean }): ReactElement {
  const navigate = useDesktopNavigation(), scope = store.getSnapshot(), look = useFileLook(file, scope.sessionKey), [failure, setFailure] = useState('')
  const bridge = typeof window === 'undefined' ? undefined : window.xerxes, act = (action: 'open' | 'reveal') => () => {
    setFailure('')
    void bridge?.fileAction?.(action, file.path, scope.cwd).then(r => { if (!r.ok) setFailure(r.error) }, (error: unknown) => setFailure(desktopError(error)))
  }
  return <MadeFileView file={file} look={look} wide={wide} remote={Boolean(scope.storageScope?.startsWith('ssh:'))} failure={failure} onPreview={() => navigate('files', file.path)}
    {...(bridge?.fileAction && scope.cwd ? { onOpen: act('open'), onShow: act('reveal') } : {})} />
}

export const MadeFiles = memo(function MadeFiles({ files }: { files: readonly MadeFile[] }): ReactElement {
  const [all, setAll] = useState(false), more = files.length > SHOWN + 1 ? files.length - SHOWN : 0, shown = all || !more ? files : files.slice(0, SHOWN)
  return <section className="madefiles" aria-label={files.length === 1 ? 'File made in this reply' : 'Files made in this reply'}>
    <ul className="madefiles__list">{shown.map(file => <MadeFileCard key={file.path} file={file} wide={files.length === 1} />)}</ul>
    {more > 0 && <button type="button" className="btn btn--ghost madefiles__more" aria-expanded={all} onClick={() => setAll(v => !v)}>{all ? 'Show fewer' : `Show ${more} more`}</button>}
  </section>
})

const AUTO_OPEN_KEY = 'xerxes.desktop.open-finished-files.v1'
export const opensFinishedFiles = (): boolean => { try { return localStorage.getItem(AUTO_OPEN_KEY) !== '0' } catch { return true } }
export const setOpensFinishedFiles = (on: boolean): void => { try { localStorage.setItem(AUTO_OPEN_KEY, on ? '1' : '0') } catch { /* the choice lasts until the app closes */ } }

/** An artifact the latest reply created, unless it is a plan, which has its own card. */
export function createdArtifact(blocks: readonly Block[]): string | undefined {
  for (let i = blocks.length - 1; i >= 0; i -= 1) {
    const block = blocks[i]!
    if (block.kind === 'user' && !block.followUp && !block.contextSummary) return undefined
    if (block.kind !== 'tools') continue
    for (const item of [...block.items].reverse()) {
      const artifact = artifactOfTool(item)
      if (artifact && artifact.action === 'created' && !/^(?:plan|goal)\b/i.test(artifact.title)) return artifact.id
    }
  }
  return undefined
}

/** Opens what a reply made beside the chat, once per reply and only where that hides nothing the person is using. */
export function useOpenFinished(finished: FinishedReply | null, room: boolean, open: (panel: 'files' | 'docs', target: string) => void, blocks: () => readonly Block[]): void {
  const seen = useRef(finished?.revision ?? 0)
  useEffect(() => {
    if (!finished || finished.revision === seen.current) return
    seen.current = finished.revision
    if (!room || !opensFinishedFiles()) return
    if (finished.path) { open('files', finished.path); return }
    const artifact = createdArtifact(blocks())
    if (artifact) open('docs', artifact)
  }, [finished?.revision])
}
