// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Aligns each surface's static pre-blurred backdrop layer with the window background and bakes blurred JPEGs once. */

const SURFACES = '.atelier .top, .atelier .side, .atelier .chat, .atelier .desktop-rail, .atelier .app__body'

let natural: { readonly width: number; readonly height: number } | undefined
let imageSrc: string | undefined
let loadedImage: HTMLImageElement | undefined
let bakedUrl: string | undefined
let bakedKey = ''
let bakeTimer: ReturnType<typeof setTimeout> | undefined
let started = false
let scheduled = false
let observed = new WeakSet<Element>()
let resizeObserver: ResizeObserver | undefined
let mutationObserver: MutationObserver | undefined

export const isBackdropTrackingActive = (): boolean => started

function stop(): void {
  clearTimeout(bakeTimer); bakeTimer = undefined; scheduled = false
  if (!started) return
  started = false
  resizeObserver?.disconnect(); resizeObserver = undefined
  mutationObserver?.disconnect(); mutationObserver = undefined
  observed = new WeakSet<Element>()
  if (typeof window !== 'undefined') window.removeEventListener('resize', schedule)
}

export function coverRect(image: { width: number; height: number }, viewport: { width: number; height: number }): { x: number; y: number; width: number; height: number } {
  const scale = Math.max(viewport.width / image.width, viewport.height / image.height)
  const width = image.width * scale, height = image.height * scale
  return { x: (viewport.width - width) / 2, y: (viewport.height - height) / 2, width, height }
}

function clearBaked(): void {
  if (typeof document !== 'undefined' && document.documentElement) {
    document.documentElement.removeAttribute('data-backdrop-baked')
    document.documentElement.style.removeProperty('--x-backdrop-baked')
  }
  bakedUrl = undefined; bakedKey = ''
}

async function bake(): Promise<void> {
  if (typeof document === 'undefined' || typeof window === 'undefined' || !document.documentElement) { clearBaked(); return }
  const root = document.documentElement
  const radius = parseFloat(getComputedStyle(root).getPropertyValue('--x-panel-r')) || 0
  const image = loadedImage, width = window.innerWidth, height = window.innerHeight
  if (!image || !natural || radius <= 0 || !imageSrc || root.getAttribute('data-backdrop') !== 'image' || width <= 0 || height <= 0) { clearBaked(); return }
  const key = `${imageSrc.length}:${imageSrc.slice(-48)}:${radius}:${width}x${height}`
  if (key === bakedKey && bakedUrl) return
  const scale = Math.min(0.5, 1400 / Math.max(width, height))
  const w = Math.max(1, Math.round(width * scale)), h = Math.max(1, Math.round(height * scale))
  const sharp = document.createElement('canvas'); sharp.width = w; sharp.height = h
  const cover = coverRect(natural, { width, height })
  sharp.getContext('2d')?.drawImage(image, cover.x * scale, cover.y * scale, cover.width * scale, cover.height * scale)
  const blurred = document.createElement('canvas'); blurred.width = w; blurred.height = h
  const ctx = blurred.getContext('2d')
  if (!ctx) return
  const r = radius * scale
  ctx.filter = `blur(${r}px) saturate(180%)`
  ctx.drawImage(sharp, -2 * r, -2 * r, w + 4 * r, h + 4 * r)
  let url: string
  try { url = blurred.toDataURL('image/jpeg', 0.85) } catch { return }
  if (imageSrc === undefined || loadedImage !== image || !url.startsWith('data:image/')) return
  bakedUrl = url; bakedKey = key
  root.style.setProperty('--x-backdrop-baked', `url("${url}")`)
  root.setAttribute('data-backdrop-baked', '')
}

function update(): void {
  scheduled = false
  if (typeof document === 'undefined' || typeof window === 'undefined' || !document.documentElement) return
  const root = document.documentElement
  if (natural) {
    const c = coverRect(natural, { width: window.innerWidth, height: window.innerHeight })
    root.style.setProperty('--bd-img-x', `${c.x}px`); root.style.setProperty('--bd-img-y', `${c.y}px`)
    root.style.setProperty('--bd-img-w', `${c.width}px`); root.style.setProperty('--bd-img-h', `${c.height}px`)
  }
  root.style.setProperty('--bd-vw', `${window.innerWidth}px`); root.style.setProperty('--bd-vh', `${window.innerHeight}px`)
  for (const el of document.querySelectorAll<HTMLElement>(SURFACES)) {
    const rect = el.getBoundingClientRect()
    el.style.setProperty('--bd-x', `${rect.left}px`); el.style.setProperty('--bd-y', `${rect.top}px`)
    if (!observed.has(el)) { observed.add(el); resizeObserver?.observe(el) }
  }
  clearTimeout(bakeTimer)
  bakeTimer = setTimeout(() => { void bake() }, 150)
}

function schedule(): void { if (!scheduled) { scheduled = true; requestAnimationFrame(update) } }

function start(): void {
  if (started || typeof window === 'undefined' || typeof ResizeObserver === 'undefined') return
  started = true
  resizeObserver = new ResizeObserver(schedule)
  window.addEventListener('resize', schedule)
  if (typeof MutationObserver !== 'undefined' && document.body) {
    mutationObserver = new MutationObserver(records => {
      for (const rec of records) {
        if (rec.target instanceof Element && rec.target.closest('.stream')) continue
        for (const node of rec.addedNodes) {
          if (node instanceof Element && (node.matches(SURFACES) || node.querySelector(SURFACES))) { schedule(); return }
        }
      }
    })
    mutationObserver.observe(document.body, { childList: true, subtree: true })
  }
  schedule()
}

export function trackBackdropImage(src: string | undefined): void {
  if (src && src === imageSrc && loadedImage) { start(); schedule(); return }
  imageSrc = src
  if (loadedImage) { loadedImage.onload = null; loadedImage.src = ''; loadedImage = undefined }
  if (!src) {
    natural = undefined; clearBaked()
    const kind = typeof document !== 'undefined' ? document.documentElement?.getAttribute?.('data-backdrop') : null
    if (kind === 'gradient') { start(); schedule() } else stop()
    return
  }
  start()
  const image = new Image()
  image.onload = () => { if (imageSrc === src) { natural = { width: image.naturalWidth, height: image.naturalHeight }; loadedImage = image; schedule() } }
  const bundled = !src.startsWith('data:') && window.xerxes?.backgroundData
  if (bundled) void bundled(src).then(data => { if (imageSrc === src) image.src = data }).catch(() => { if (imageSrc === src) image.src = src })
  else image.src = src
}
