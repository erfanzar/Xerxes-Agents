// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Presentations and Word files as they look, sized to the panel. */

import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactElement, type RefObject } from 'react'
import type { RichPreview } from './FilePreview.js'

type Slides = Extract<RichPreview, { kind: 'slides' }>
type Paper = Extract<RichPreview, { kind: 'page' }>

/** A page that runs no scripts and can load nothing: its pictures travel inside it. */
function sealedPage(preview: Pick<Slides, 'css' | 'images'>, style: string, markup: string): string {
  const body = markup.replace(/\ssrc="([^"]*)"/gi, (_, name: string) => preview.images[name] ? ` src="${preview.images[name]}"` : ' ')
  return `<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'"><style>${preview.css.replaceAll('</', '')}</style>`
    + `<style>${style}img:not([src]){visibility:hidden}</style>${body}`
}
export const slidePage = (preview: Pick<Slides, 'width' | 'height' | 'css' | 'images'>, slide: string): string => sealedPage(preview,
  `html,body{margin:0!important;padding:0!important;width:${preview.width}px;height:${preview.height}px;overflow:hidden!important;background:#fff}.slide{position:relative!important;top:0!important;left:0!important;margin:0!important;display:block!important;visibility:visible!important}`, slide)
export const paperPage = (preview: Pick<Paper, 'width' | 'css' | 'images' | 'html'>): string => sealedPage(preview,
  `html{background:#e9eaec;scrollbar-width:thin}body{box-sizing:content-box;margin:14px auto!important;width:${preview.width}px;background:#fff;color:#000;font-family:Calibri,Carlito,"Helvetica Neue",Arial,sans-serif;box-shadow:0 0 0 1px rgb(0 0 0/.08),0 2px 10px rgb(0 0 0/.12)}img{max-width:100%}table{max-width:100%}td>div{box-sizing:border-box;max-width:100%;padding:0 5px}`, preview.html)

function Slide({ preview, index, width }: { preview: Slides; index: number; width: number }): ReactElement {
  const frame = useRef<HTMLLIElement>(null), [near, setNear] = useState(index < 3), scale = width / preview.width, page = useMemo(() => slidePage(preview, preview.slides[index]!), [preview, index])
  useEffect(() => {
    if (near || !frame.current) return
    if (typeof IntersectionObserver !== 'function') { setNear(true); return }
    const seen = new IntersectionObserver(entries => { if (entries.some(e => e.isIntersecting)) setNear(true) }, { rootMargin: '1200px' })
    seen.observe(frame.current)
    return () => seen.disconnect()
  }, [near])
  return <li ref={frame} className="file-slide" style={{ aspectRatio: `${preview.width} / ${preview.height}` }}>
    {near && width > 0 && <iframe sandbox="" referrerPolicy="no-referrer" tabIndex={-1} srcDoc={page} title={`Slide ${index + 1} of ${preview.totalSlides}`}
      style={{ width: preview.width, height: preview.height, transform: `scale(${scale})` }} />}
    <span className="file-slide__number" aria-hidden="true">{index + 1}</span>
  </li>
}

const nameOf = (path: string): string => path.split('/').filter(Boolean).at(-1) ?? path

/** The size of an element as the panel is resized, zero until it is on screen. */
function useSize<T extends HTMLElement>(): readonly [RefObject<T | null>, number, number] {
  const ref = useRef<T>(null), [size, setSize] = useState<readonly [number, number]>([0, 0])
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    const measure = (): void => setSize([el.clientWidth, el.clientHeight])
    measure()
    if (typeof ResizeObserver !== 'function') return
    const sized = new ResizeObserver(measure)
    sized.observe(el)
    return () => sized.disconnect()
  }, [])
  return [ref, ...size]
}

const PAPER_MARGIN = 28, PAPER_MAX_SCALE = 1.5
export function PaperView({ preview }: { preview: Paper }): ReactElement {
  const [box, width, height] = useSize<HTMLDivElement>(), page = useMemo(() => paperPage(preview), [preview])
  const scale = Math.min(PAPER_MAX_SCALE, width / (preview.width + PAPER_MARGIN))
  return <div ref={box} className="file-paper">
    {scale > 0 && <iframe sandbox="" referrerPolicy="no-referrer" srcDoc={page} title={`Document: ${nameOf(preview.path)}`} style={{ width: width / scale, height: height / scale, transform: `scale(${scale})` }} />}
  </div>
}

export function SlidesView({ preview }: { preview: Slides }): ReactElement {
  const [list, width] = useSize<HTMLOListElement>()
  return <div className="file-slides" role="region" aria-label={`Slides: ${nameOf(preview.path)}`} tabIndex={0}>
    {preview.slides.length < preview.totalSlides && <p className="file-preview-note" role="note">Showing the first {preview.slides.length} of {preview.totalSlides} slides.</p>}
    <ol ref={list} className="file-slides__list">{preview.slides.map((_, i) => <Slide key={i} preview={preview} index={i} width={width} />)}</ol>
  </div>
}
