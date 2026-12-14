// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createContext, memo, useContext, useEffect, useMemo, useRef, useState, useSyncExternalStore, type ReactElement } from 'react'
import { createPortal } from 'react-dom'
import { chatImageDataUrl, checkChatImagePath, externalUrlOf, fileUrlPath, type ChatImageResult } from '../chatMediaShared.js'
import { ChatLink } from './chatLinks.js'
import { desktopError } from './desktopRpc.js'
import { useDialogFocus } from './dialogFocus.js'
import { Icon } from './Icon.js'
import { store } from './store.js'
import { toolImagesOf } from './toolImages.js'
import type { ToolItem, XerxesBridge } from './types.js'

export interface ChatMediaScopeValue { readonly cwd?: string; readonly sessionKey?: string }
export const ChatMediaScope = createContext<ChatMediaScopeValue | null>(null)
export type ImageSource = { readonly kind: 'data'; readonly url: string } | { readonly kind: 'web'; readonly url: string } | { readonly kind: 'file'; readonly path: string } | { readonly kind: 'refused'; readonly error: string }

const refused = (error: string): ImageSource => ({ kind: 'refused', error })
const fileSource = (path: string): ImageSource => { const c = checkChatImagePath(path); return 'error' in c ? refused(c.error) : { kind: 'file', path: c.path } }

export function imageSourceOf(raw: string): ImageSource {
  const src = raw.trim()
  if (/^data:/i.test(src)) { const r = chatImageDataUrl(src.replaceAll(/\s/g, '')); return r.ok ? { kind: 'data', url: r.url } : refused(r.error) }
  if (/^https?:/i.test(src)) { const u = externalUrlOf(src); return u ? { kind: 'web', url: u } : refused('the link is not a valid web address') }
  if (/^file:/i.test(src)) { const p = fileUrlPath(src); return p ? fileSource(p) : refused('only file URLs on this computer can be shown') }
  return /^[a-z][a-z0-9+.-]*:/i.test(src) && !/^[a-z]:[\\/]/i.test(src) ? refused('only file paths, data URLs and web links can be images') : fileSource(src)
}

const CACHE_LIMIT = 24, cache = new Map<string, ChatImageResult>()
const cacheKey = (path: string, s: ChatMediaScopeValue): string => `${s.sessionKey ?? ''}\0${s.cwd ?? ''}\0${path}`
const scopeFromStore = (): ChatMediaScopeValue => { const s = store.getSnapshot(); return { ...(s.cwd ? { cwd: s.cwd } : {}), ...(s.sessionKey ? { sessionKey: s.sessionKey } : {}) } }

export async function loadChatImage(path: string, scope: ChatMediaScopeValue, bridge: Pick<XerxesBridge, 'imageData'> | undefined = typeof window === 'undefined' ? undefined : window.xerxes): Promise<ChatImageResult> {
  const key = cacheKey(path, scope), hit = cache.get(key)
  if (hit) return hit
  if (!bridge?.imageData) return { ok: false, error: 'this version of the app cannot read image files' }
  let result: ChatImageResult
  try { result = await bridge.imageData({ path, ...(scope.cwd ? { cwd: scope.cwd } : {}), ...(scope.sessionKey ? { session_key: scope.sessionKey } : {}) }) }
  catch (e) { return { ok: false, error: desktopError(e) || 'the image could not be read' } }
  if (result.ok) { cache.set(key, result); while (cache.size > CACHE_LIMIT) { const oldest = cache.keys().next().value; if (oldest === undefined) break; cache.delete(oldest) } }
  return result
}

const Unavailable = ({ reason }: { reason: string }): ReactElement => <span className="chatimg__error" role="note">Image unavailable: {reason}</span>

function ImageLightbox({ url, alt, close }: { url: string; alt: string; close: () => void }): ReactElement {
  const ref = useRef<HTMLDivElement>(null)
  useDialogFocus(ref)
  useEffect(() => { const onKey = (e: KeyboardEvent): void => { if (e.key === 'Escape') { e.preventDefault(); e.stopImmediatePropagation(); close() } }; window.addEventListener('keydown', onKey, true); return () => window.removeEventListener('keydown', onKey, true) }, [close])
  const layer = <div className="atelier chatimg-layer" role="presentation" onClick={close}>
    <div ref={ref} className="chatimg-dialog" role="dialog" aria-modal="true" aria-label={alt || 'Image'} tabIndex={-1} onClick={e => e.stopPropagation()}>
      <img src={url} alt={alt} decoding="async" />
      <div className="chatimg-dialog__bar"><span title={alt}>{alt}</span><button type="button" aria-label="Close image" title="Close (Esc)" onClick={close}><Icon name="close" size={14} /></button></div>
    </div>
  </div>
  return typeof document === 'undefined' ? layer : createPortal(layer, document.body)
}

export function ImageThumbnail({ url, alt }: { url: string; alt: string }): ReactElement {
  const [open, setOpen] = useState(false), [broken, setBroken] = useState(false)
  useEffect(() => { setBroken(false) }, [url])
  return broken ? <Unavailable reason="the image data could not be decoded" /> : <span className="chatimg">
    <button type="button" className="chatimg__open" aria-label={alt ? `Enlarge image: ${alt}` : 'Enlarge image'} title={alt || 'Enlarge image'} onClick={e => { e.stopPropagation(); setOpen(true) }}>
      <img className="chatimg__img" src={url} alt={alt} loading="lazy" decoding="async" onError={() => setBroken(true)} />
    </button>
    {open && <ImageLightbox url={url} alt={alt} close={() => setOpen(false)} />}
  </span>
}

function FileImage({ path, alt }: { path: string; alt: string }): ReactElement {
  const given = useContext(ChatMediaScope)
  const identify = () => cacheKey(path, given ?? scopeFromStore())
  const key = useSyncExternalStore(store.subscribe, identify, identify)
  return <ScopedFileImage key={key} path={path} alt={alt} scope={given ?? scopeFromStore()} />
}

function ScopedFileImage({ path, alt, scope }: { path: string; alt: string; scope: ChatMediaScopeValue }): ReactElement {
  const cachedHit = cache.get(cacheKey(path, scope)), anchor = useRef<HTMLSpanElement>(null)
  const [attempt, setAttempt] = useState(0)
  const [visible, setVisible] = useState(Boolean(cachedHit)), [loaded, setLoaded] = useState<{ readonly path: string; readonly result: ChatImageResult } | null>(cachedHit ? { path, result: cachedHit } : null)
  useEffect(() => {
    if (cachedHit) { setVisible(true); setLoaded({ path, result: cachedHit }); return }
    if (visible) return
    const node = anchor.current
    if (!node || typeof IntersectionObserver === 'undefined') { setVisible(true); return }
    const observer = new IntersectionObserver(entries => { if (entries.some(e => e.isIntersecting)) { setVisible(true); observer.disconnect() } }, { rootMargin: '400px' })
    observer.observe(node); return () => observer.disconnect()
  }, [visible, path, cachedHit])
  useEffect(() => {
    if (!visible || cachedHit) return
    let live = true
    void loadChatImage(path, scope).then(result => { if (live) setLoaded({ path, result }) })
    return () => { live = false }
  }, [visible, path, cachedHit, scope.cwd, scope.sessionKey, attempt])
  const resolved = loaded?.path === path ? loaded.result : cachedHit
  if (!resolved) return <span ref={anchor} className="chatimg__loading" title={path}>Loading image{alt ? `: ${alt}` : ''}…</span>
  if (resolved.ok) return <ImageThumbnail url={resolved.url} alt={alt} />
  return <span className="chatimg__fallback" title={path}>
    <span role="status">{alt || path.split(/[\\/]/).at(-1)} · {resolved.error}</span>
    <button type="button" className="rsec__text" aria-label={`Retry loading ${alt || path}`} onClick={e => {
      e.stopPropagation(); setLoaded(null); setAttempt(n => n + 1)
    }}>Retry</button>
  </span>
}

export const ChatImage = memo(function ChatImage({ src, alt }: { src: string; alt: string }): ReactElement {
  const source = useMemo(() => imageSourceOf(src), [src])
  if (source.kind === 'data') return <ImageThumbnail url={source.url} alt={alt} />
  if (source.kind === 'file') return <FileImage path={source.path} alt={alt} />
  return source.kind === 'web' ? <span className="chatimg__web">Web image (not loaded): <ChatLink label={alt || source.url} href={source.url} /></span> : <Unavailable reason={source.error} />
})

export function ToolImages({ item }: { item: Pick<ToolItem, 'name' | 'input' | 'output'> }): ReactElement | null {
  const images = toolImagesOf(item)
  return images.length ? <div className="toolimages" role="group" aria-label={images.length === 1 ? 'Image' : `${images.length} images`}>{images.map(img => <ChatImage key={img.src.length > 256 ? `${img.src.length}:${img.src.slice(-64)}` : img.src} src={img.src} alt={img.alt} />)}</div> : null
}
