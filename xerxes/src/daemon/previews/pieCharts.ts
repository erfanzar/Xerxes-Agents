// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Quick Look draws every pie and ring chart as one plain circle. These are read from the deck itself and drawn here, so a
 * preview never shows a share chart without its shares.
 */

import { OoxmlPackage, xmlText } from '../../tools/office/package.js'
import type { SlideDeck } from './quickLook.js'
import { childElement, childElements, descend, ownText, parseXmlTree, type XmlNode } from './xmlTree.js'

interface Slice { readonly name: string; readonly value: number; readonly color: string }
const EMU_PER_PIXEL = 12_700, FALLBACK = ['4472C4', 'ED7D31', 'A5A5A5', 'FFC000', '5B9BD5', '70AD47'], MAX_SLICES = 40

export function withPieCharts(deck: SlideDeck, file: Uint8Array): SlideDeck {
  const pkg = OoxmlPackage.open(file), main = 'ppt/presentation.xml', images: Record<string, string> = { ...deck.images }
  const relations = new Map(pkg.relationsOf(main).map(r => [r.id, r.target]))
  const parts = [...(pkg.text(main) ?? '').matchAll(/<p:sldId\b[^>]*\sr:id="([^"]+)"/gu)].map(m => relations.get(m[1]!))
  if (parts.length !== deck.totalSlides) return deck
  const colors = themeColors(pkg)
  deck.slides.forEach((markup, i) => {
    const part = parts[i], charts = part ? pkg.relationsOf(part).filter(r => r.type.endsWith('/chart')) : []
    if (!part || !charts.length) return
    for (const frame of childElements(descend(parseXmlTree(pkg.text(part) ?? ''), 'sld', 'cSld', 'spTree'), 'graphicFrame')) {
      const id = descend(frame, 'graphic', 'graphicData', 'chart')?.attributes['id'], chart = charts.find(r => r.id === id)?.target
      const plot = chart && descend(parseXmlTree(pkg.text(chart) ?? ''), 'chartSpace', 'chart', 'plotArea')
      const pie = plot ? childElements(plot).find(n => /^(?:pie|pie3D|doughnut)Chart$/u.test(n.name)) : undefined, at = childElement(frame, 'xfrm')
      if (!pie || !at) continue
      const [x, y, w, h] = [childElement(at, 'off')?.attributes['x'], childElement(at, 'off')?.attributes['y'], childElement(at, 'ext')?.attributes['cx'], childElement(at, 'ext')?.attributes['cy']].map(v => Number(v ?? 0) / EMU_PER_PIXEL)
      const image = [...markup.matchAll(/<img src="([^"]+)" style="position:absolute; top:(-?[\d.]+)px; left:(-?[\d.]+)px;/gu)].find(m => Math.abs(Number(m[2]) - y!) < 1.5 && Math.abs(Number(m[3]) - x!) < 1.5)?.[1]
      const slices = readSlices(pie, colors)
      if (image && slices.length) images[image] = `data:image/svg+xml;base64,${Buffer.from(pieSvg(slices, w!, h!, pie.name === 'doughnutChart')).toString('base64')}`
    }
  })
  return { ...deck, images }
}

function themeColors(pkg: OoxmlPackage): ReadonlyMap<string, string> {
  const theme = pkg.target(pkg.target('ppt/presentation.xml', 'slideMaster') ?? '', 'theme'), scheme = theme && descend(parseXmlTree(pkg.text(theme) ?? ''), 'theme', 'themeElements', 'clrScheme')
  return new Map((scheme ? childElements(scheme) : []).map(n => [n.name, childElements(n)[0]?.attributes['val'] ?? childElements(n)[0]?.attributes['lastClr'] ?? '']))
}

function readSlices(pie: XmlNode, theme: ReadonlyMap<string, string>): Slice[] {
  const series = childElement(pie, 'ser')
  const points = (kind: 'cat' | 'val'): Map<number, string> => {
    const holder = childElements(childElement(series, kind))[0], cache = holder && (childElements(holder).find(n => /Cache$/u.test(n.name)) ?? holder)
    return new Map(childElements(cache, 'pt').map(p => [Number(p.attributes['idx']), ownText(childElement(p, 'v'))]))
  }
  const names = points('cat'), own = new Map(childElements(series, 'dPt').map(p => [Number(childElement(p, 'idx')?.attributes['val']), descend(p, 'spPr', 'solidFill')]))
  const slices: Slice[] = []
  for (const [i, raw] of points('val')) {
    const value = Math.abs(Number(raw)), fill = childElements(own.get(i))[0], named = fill?.attributes['val'] ?? ''
    if (!(value > 0) || slices.length >= MAX_SLICES) continue
    const color = fill?.name === 'srgbClr' ? named : theme.get(named) || theme.get(`accent${i % 6 + 1}`) || FALLBACK[i % 6]!
    slices.push({ name: names.get(i) ?? `${i + 1}`, value, color: /^[0-9a-f]{6}$/iu.test(color) ? color : FALLBACK[i % 6]! })
  }
  return slices
}

export function pieSvg(slices: readonly Slice[], width: number, height: number, ring: boolean): string {
  const total = slices.reduce((sum, s) => sum + s.value, 0), text = Math.max(9, Math.min(15, height / 18)), key = Math.min(width * 0.42, 24 + Math.max(...slices.map(s => s.name.length)) * text * 0.56)
  const r = Math.max(10, Math.min(width - key - text * 4, height - text * 4) / 2), cx = (width - key) / 2, cy = height / 2, inner = ring ? r * 0.58 : 0
  const spot = (angle: number, radius: number): string => `${(cx + Math.sin(angle) * radius).toFixed(1)} ${(cy - Math.cos(angle) * radius).toFixed(1)}`
  let from = 0
  const marks = slices.map(s => {
    const share = s.value / total, to = from + Math.min(share, 0.99999) * 2 * Math.PI, middle = (from + to) / 2, large = to - from > Math.PI ? 1 : 0
    const path = `<path d="M${spot(from, r)}A${r} ${r} 0 ${large} 1 ${spot(to, r)}L${ring ? `${spot(to, inner)}A${inner} ${inner} 0 ${large} 0 ${spot(from, inner)}Z` : `${cx} ${cy}Z`}" fill="#${s.color}" stroke="#fff" stroke-width="1.5"/>`
    const [x, y] = spot(middle, ring ? (r + inner) / 2 : r + text * 1.3).split(' ')
    from = to
    return path + (share < 0.03 ? '' : `<text x="${x}" y="${y}" font-weight="bold" text-anchor="middle" dominant-baseline="central" fill="${ring ? '#fff' : '#22272e'}">${Math.round(share * 100)}%</text>`)
  })
  const row = Math.min(text * 1.7, (height - 8) / slices.length), top = cy - row * slices.length / 2
  const legend = slices.map((s, i) => `<rect x="${width - key}" y="${top + i * row + (row - text * 0.7) / 2}" width="${text * 0.7}" height="${text * 0.7}" fill="#${s.color}"/><text x="${width - key + text * 1.1}" y="${top + (i + 0.5) * row}" dominant-baseline="central" fill="#22272e">${xmlText(s.name.length > 40 ? `${s.name.slice(0, 39)}…` : s.name)}</text>`)
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" font-family="Arial, sans-serif" font-size="${text}">${marks.join('')}${legend.join('')}</svg>`
}
