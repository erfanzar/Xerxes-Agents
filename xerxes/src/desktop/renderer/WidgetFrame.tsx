// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Sandboxed Generative UI & Interactive 3D Widget renderer (`<iframe sandbox="allow-scripts">`, offline CSP, revoked `blob:` URLs, `window.Xerxes3D`). */

import { createContext, memo, useCallback, useContext, useEffect, useId, useMemo, useRef, useState, type ReactElement, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { CopyButton } from './CopyButton.js'
import { useDialogFocus } from './dialogFocus.js'
import { Icon } from './Icon.js'
import { desktopCall, desktopError, record, text } from './desktopRpc.js'
import { isPerfPaused, readDocumentTheme, subscribeDocumentTheme, subscribePerfPaused } from './pageVisibility.js'
import { highlightCode } from './richMarkdown.js'
import { store } from './store.js'
import { XERXES_3D_RUNTIME_SCRIPT } from './xerxes3dRuntime.js'

export const WidgetSessionContext = createContext<string>('')
export const WidgetOpenArtifactContext = createContext<((artifactId: string) => void) | null>(null)

export interface WidgetFrameProps {
  readonly html: string; readonly title?: string; readonly mode?: 'inline' | 'panel'
  readonly artifactId?: string; readonly onOpenPanel?: () => void; readonly className?: string; readonly embedded?: boolean
  /** File-backed artifacts re-read first. Restart even unchanged HTML only after the read succeeds. */
  readonly artifactReload?: { readonly request: () => void; readonly revision: number }
  /** Local file preview. Null while declared images are being read. */
  readonly fileImages?: ReadonlyMap<string, Blob> | null
  readonly onFileReady?: () => void
}

const INNER_WIDGET_CSP = "default-src 'none'; script-src 'unsafe-inline' data:; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; base-uri 'none'; form-action 'none';"
const INLINE_MIN_HEIGHT = 120, INLINE_MAX_HEIGHT = 520, INLINE_DEFAULT_HEIGHT = 340, INLINE_3D_DEFAULT_HEIGHT = 360
const THREE_D_HINT_RE = /\bXerxes3D\b|webgl|three(?:\.js)?|perspective\s*\(|rotate3d\s*\(/i
const INLINE_SCRIPT_RE = /<script(\b[^>]*)>([\s\S]*?)<\/script>/gi
const HTML_SKIP_OR_TAG_RE = /<!--[\s\S]*?-->|<script\b[^>]*>[\s\S]*?<\/script>|<style\b[^>]*>[\s\S]*?<\/style>|<textarea\b[^>]*>[\s\S]*?<\/textarea>|<title\b[^>]*>[\s\S]*?<\/title>|<template\b[^>]*>[\s\S]*?<\/template>|<([a-zA-Z][a-zA-Z0-9:-]*)(\s+(?:"[^"]*"|'[^']*'|[^>"'])*)?\s*(\/?)>/gi
const TAG_ATTR_RE = /([a-zA-Z_:][a-zA-Z0-9_.:-]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g
const SUPPORTED_INLINE_EVENTS = new Set('click dblclick mousedown mouseup mousemove mouseenter mouseleave mouseover mouseout pointerdown pointerup pointermove pointerenter pointerleave input change submit reset focus blur keydown keyup keypress wheel touchstart touchmove touchend dragstart dragover drop toggle scroll contextmenu load error'.split(' '))
const NAMED_HTML_ENTITIES: Readonly<Record<string, string>> = {
  '&quot;': '"', '&apos;': "'", '&amp;': '&', '&lt;': '<', '&gt;': '>', '&nbsp;': ' ',
  '&mdash;': '—', '&ndash;': '–', '&rarr;': '→', '&larr;': '←', '&harr;': '↔', '&hellip;': '…',
  '&times;': '×', '&middot;': '·', '&bull;': '•', '&copy;': '©', '&reg;': '®', '&trade;': '™',
}

export function decodeHtmlEntities(raw: string): string {
  return raw.replace(/&(?:#(\d+)|#x([0-9a-fA-F]+)|quot|apos|amp|lt|gt|nbsp|mdash|ndash|rarr|larr|harr|hellip|times|middot|bull|copy|reg|trade);/gi, (full, dec?: string, hex?: string) => {
    if (dec || hex) { const cp = Number.parseInt(dec ?? hex!, dec ? 10 : 16); return Number.isFinite(cp) && cp >= 0 && cp <= 0x10ffff ? String.fromCodePoint(cp) : full }
    return NAMED_HTML_ENTITIES[full.toLowerCase()] ?? full
  })
}

function rewriteInlineEventHandlers(html: string): string {
  const bindings: Array<{ readonly id: string; readonly event: string; readonly code: string }> = []
  let seq = 0
  const rewritten = html.replace(HTML_SKIP_OR_TAG_RE, (full, tagName?: string, rawAttrs?: string, selfClose?: string) => {
    if (!tagName || !rawAttrs || !/\bon[a-z]+\s*=|\bhref\s*=\s*["']?\s*javascript:/i.test(rawAttrs)) return full
    let elemId = '', changed = false
    const rebuiltAttrs: string[] = [], localHandlers: Array<{ readonly event: string; readonly code: string }> = []
    TAG_ATTR_RE.lastIndex = 0
    for (let m: RegExpExecArray | null; (m = TAG_ATTR_RE.exec(rawAttrs)) !== null;) {
      const lower = m[1]!.toLowerCase(), rawVal = m[2] ?? m[3] ?? m[4]
      if (lower === 'data-xev' && rawVal) { elemId = rawVal; rebuiltAttrs.push(m[0]); continue }
      if (lower.startsWith('on') && rawVal !== undefined && SUPPORTED_INLINE_EVENTS.has(lower.slice(2))) {
        const decoded = decodeHtmlEntities(rawVal).trim()
        if (decoded) localHandlers.push({ event: lower.slice(2), code: decoded })
        changed = true; continue
      }
      if (lower === 'href' && rawVal !== undefined && /^\s*javascript:/i.test(rawVal)) {
        const decoded = decodeHtmlEntities(rawVal).replace(/^\s*javascript:/i, '').trim()
        if (decoded) localHandlers.push({ event: 'click', code: `if (event && event.preventDefault) event.preventDefault();\n${decoded}` })
        rebuiltAttrs.push('href="#"'); changed = true; continue
      }
      rebuiltAttrs.push(m[0])
    }
    if (!changed) return full
    if (localHandlers.length > 0) {
      if (!elemId) { elemId = `e${seq++}`; rebuiltAttrs.push(`data-xev="${elemId}"`) }
      for (const h of localHandlers) bindings.push({ id: elemId, event: h.event, code: h.code })
    }
    return `<${tagName}${rebuiltAttrs.length > 0 ? ` ${rebuiltAttrs.join(' ')}` : ''}${selfClose ? ' /' : ''}>`
  })
  if (bindings.length === 0) return rewritten
  const entries = bindings.map(b => `[${JSON.stringify(b.id)}, ${JSON.stringify(b.event)}, function(event) {\n${b.code.replace(/<\/(script)/gi, '<\\/$1')}\n}]`)
  const binderScript = `<script data-xerxes-inline-handlers="1">\n(function(){var handlers=[\n${entries.join(',\n')}\n],boundKeys=Object.create(null);function bindAll(){for(var i=0;i<handlers.length;i++){var key=String(i);if(boundKeys[key])continue;var item=handlers[i],el=document.querySelector('[data-xev="'+item[0]+'"]');if(!el)continue;boundKeys[key]=1;(function(evName,fn){el.addEventListener(evName,function(event){var result=fn.call(this,event);if(result===false&&event&&event.preventDefault)event.preventDefault();});})(item[1],item[2]);}}bindAll();if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',bindAll);})();\n</script>`
  const bodyClose = /<\/body\s*>/i.exec(rewritten)
  return bodyClose ? `${rewritten.slice(0, bodyClose.index)}\n${binderScript}\n${rewritten.slice(bodyClose.index)}` : `${rewritten}\n${binderScript}`
}

function utf8ToBase64(source: string): string {
  if (typeof TextEncoder === 'function' && typeof btoa === 'function') {
    const bytes = new TextEncoder().encode(source)
    let binary = ''
    for (let offset = 0; offset < bytes.length; offset += 0x8000) binary += String.fromCharCode(...bytes.subarray(offset, offset + 0x8000))
    return btoa(binary)
  }
  return Buffer.from(source, 'utf8').toString('base64')
}

function externalizeInlineScripts(html: string): string {
  return html.replace(INLINE_SCRIPT_RE, (full, attrs: string, body: string) => {
    if (/\bsrc\s*=/i.test(attrs) || !body.trim()) return full
    const typeMatch = /\btype\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))/i.exec(attrs)
    const mime = (typeMatch?.[1] ?? typeMatch?.[2] ?? typeMatch?.[3] ?? '').trim().toLowerCase()
    if (mime && mime !== 'text/javascript' && mime !== 'application/javascript' && mime !== 'module') return full
    return `<script${attrs} src="data:text/javascript;base64,${utf8ToBase64(body)}"></script>`
  })
}

const escapeJsString = (v: string): string => v.replaceAll('\\', '\\\\').replaceAll("'", "\\'").replaceAll('<', '\\u003c').replaceAll('>', '\\u003e')

function widgetTokensCss(mode: 'inline' | 'panel', isFullDoc: boolean): string {
  const bodyRule = isFullDoc
    ? `  html, body { margin: 0; padding: 0; ${mode === 'panel' ? 'min-height: 100%; height: auto; background: var(--background); color: var(--foreground);' : 'height: auto; min-height: 0; background: transparent; color: var(--foreground);'} }`
    : `  *, *::before, *::after { box-sizing: border-box; }\n  html, body { margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif; font-size: 13.5px; line-height: 1.5; color: var(--foreground); -webkit-font-smoothing: antialiased; ${mode === 'panel' ? 'min-height: 100%; height: auto; background: var(--background);' : 'height: auto; min-height: 0; overflow-x: clip; background: transparent;'} }`
  return `@layer xerxes-defaults {
  :root { color-scheme: dark; --background: #0f0f13; --content: #131318; --card: #18181f; --sidebar: #111116; --card-border: rgba(255, 255, 255, 0.09); --border: rgba(255, 255, 255, 0.12); --foreground: #ececf1; --muted-foreground: #9ca3af; --placeholder: #6b7280; --code-foreground: #e5e7eb; --primary: #346bf1; --primary-foreground: #ffffff; --secondary: #23232e; --secondary-foreground: #e5e7eb; --accent: #fbbf24; --link: #60a5fa; --success: #34d399; --warning: #fbbf24; --error: #f87171; --chart-1: #60a5fa; --chart-2: #38bdf8; --chart-3: #fbbf24; --chart-4: #34d399; --chart-5: #f472b6; --chart-6: #93c5fd; }
  html.light { color-scheme: light; --background: #fafaf9; --content: #ffffff; --card: #f4f4f5; --sidebar: #f3f3f4; --card-border: rgba(17, 24, 39, 0.10); --border: rgba(17, 24, 39, 0.14); --foreground: #18181b; --muted-foreground: #52525b; --placeholder: #71717a; --code-foreground: #27272a; --primary: #1b4ed8; --primary-foreground: #ffffff; --secondary: #e4e4e7; --secondary-foreground: #18181b; --accent: #d97706; --link: #1d4ed8; --success: #059669; --warning: #d97706; --error: #c81e1e; --chart-1: #1d4ed8; --chart-2: #0369a1; --chart-3: #d97706; --chart-4: #059669; --chart-5: #be185d; --chart-6: #0284c7; }
${bodyRule}
  canvas { display: block; max-width: 100%; }
  .x-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; } .x-col { display: flex; flex-direction: column; gap: 8px; } .x-between { justify-content: space-between; }
  .x-grid { display: grid; gap: 10px; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); } .x-card { background: var(--card); border: 1px solid var(--card-border); border-radius: 10px; padding: 12px; }
  .x-btn { display: inline-flex; align-items: center; justify-content: center; gap: 6px; padding: 5px 10px; border-radius: 7px; border: 1px solid var(--border); background: var(--secondary); color: var(--secondary-foreground); font: 500 12px/1.2 inherit; cursor: pointer; transition: background 120ms ease, border-color 120ms ease, transform 90ms cubic-bezier(0.2, 0.8, 0.2, 1); }
  .x-btn:hover { border-color: var(--primary); } .x-btn:active:not(:disabled) { transform: translateY(1px) scale(0.985); }
  .x-btn:focus-visible, .x-range:focus-visible, a:focus-visible, input:focus-visible, button:focus-visible { outline: 2px solid var(--primary); outline-offset: 2px; }
  .x-btn.is-active, .x-btn--primary { background: var(--primary); border-color: var(--primary); color: var(--primary-foreground); }
  .x-pill { display: inline-flex; align-items: center; gap: 5px; padding: 2px 8px; border-radius: 999px; border: 1px solid var(--card-border); background: var(--card); color: var(--muted-foreground); font-size: 11px; font-weight: 500; }
  .x-range { accent-color: var(--primary); cursor: pointer; } .x-mono { font-family: 'SF Mono', ui-monospace, Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }
  .x-muted { color: var(--muted-foreground); font-size: 12px; } .x-canvas-wrap { position: relative; width: 100%; overflow: hidden; border-radius: 8px; }
  @media (prefers-reduced-motion: reduce) { .x-btn { transition: background 120ms ease, border-color 120ms ease; } .x-btn:active { transform: none; } }
}`
}

function widgetBridgeScript(mode: 'inline' | 'panel', embedId: string): string {
  const safeId = escapeJsString(embedId)
  const reportHeight = mode === 'inline' ? `
  var lastSent = 0, heightRaf = 0;
  function measureHeight() { var b = document.body; if (!b) return 0; var maxB = b.getBoundingClientRect ? b.getBoundingClientRect().height : 0, kids = b.children; for (var i = 0; i < kids.length; i++) { var r = kids[i].getBoundingClientRect ? kids[i].getBoundingClientRect() : null; if (r && r.bottom > maxB) maxB = r.bottom; } return Math.ceil(Math.max(maxB, b.scrollHeight || 0)); }
  function postHeight() { var h = measureHeight(); if (!h || Math.abs(h - lastSent) < 2 || (lastSent >= 520 && h >= 520)) return; lastSent = h; try { window.parent.postMessage({ type: 'xerxes-widget-height', embedId: '${safeId}', height: h }, '*'); } catch (_) {} }
  function scheduleHeight() { if (heightRaf) return; if (typeof requestAnimationFrame === 'function') heightRaf = requestAnimationFrame(function () { heightRaf = 0; postHeight(); }); else postHeight(); }
  window.addEventListener('DOMContentLoaded', postHeight); window.addEventListener('load', postHeight); window.addEventListener('resize', scheduleHeight);
  setTimeout(postHeight, 40); setTimeout(postHeight, 180);
  if (typeof ResizeObserver === 'function') { var ro = new ResizeObserver(scheduleHeight); window.addEventListener('DOMContentLoaded', function () { if (document.body) ro.observe(document.body); }); if (document.body) ro.observe(document.body); }
  if (typeof MutationObserver === 'function') { var mo = new MutationObserver(scheduleHeight); window.addEventListener('DOMContentLoaded', function () { if (document.body) mo.observe(document.body, { childList: true, subtree: true }); }); if (document.body) mo.observe(document.body, { childList: true, subtree: true }); }` : ''

  return `(function () {
  'use strict';
  function installMemoryStorage(name) {
    try { var existing = window[name]; if (existing && typeof existing.getItem === 'function') { existing.getItem('__x_probe'); return; } }
    catch (_) {
      var data = Object.create(null);
      var mem = { get length() { return Object.keys(data).length; }, clear: function () { data = Object.create(null); }, getItem: function (k) { var key = String(k); return Object.prototype.hasOwnProperty.call(data, key) ? data[key] : null; }, key: function (i) { var keys = Object.keys(data); return i >= 0 && i < keys.length ? keys[i] : null; }, removeItem: function (k) { delete data[String(k)]; }, setItem: function (k, v) { data[String(k)] = String(v); } };
      try { Object.defineProperty(window, name, { configurable: true, enumerable: true, get: function () { return mem; } }); } catch (_e) {}
    }
  }
  installMemoryStorage('localStorage'); installMemoryStorage('sessionStorage');
  var dynSeq = 0, pendingDyn = [], flushDynScheduled = false;
  var dynEvents = { click:1,dblclick:1,mousedown:1,mouseup:1,mousemove:1,mouseenter:1,mouseleave:1,mouseover:1,mouseout:1,pointerdown:1,pointerup:1,pointermove:1,pointerenter:1,pointerleave:1,input:1,change:1,submit:1,reset:1,focus:1,blur:1,keydown:1,keyup:1,keypress:1,wheel:1,touchstart:1,touchmove:1,touchend:1,dragstart:1,dragover:1,drop:1,toggle:1,scroll:1,contextmenu:1 };
  function encodeUtf8Base64(src) {
    if (typeof TextEncoder === 'function' && typeof btoa === 'function') { var bytes = new TextEncoder().encode(src), bin = ''; for (var i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000)); return btoa(bin); }
    return btoa(unescape(encodeURIComponent(src)));
  }
  function flushDynamicBindings() {
    flushDynScheduled = false; if (!pendingDyn.length) return;
    var batch = pendingDyn.splice(0, pendingDyn.length), stmts = [];
    for (var i = 0; i < batch.length; i++) stmts.push('(function(){ var el = document.querySelector(\\'[data-xev-d=' + JSON.stringify(batch[i].id) + ']\\'); if (!el) return; ' + batch[i].lines.join(' ') + ' })();');
    var tag = document.createElement('script');
    tag.src = 'data:text/javascript;base64,' + encodeUtf8Base64('(function(){ var s = document.currentScript; ' + stmts.join('\\n') + ' if (s && s.parentNode) s.parentNode.removeChild(s); })();');
    (document.head || document.documentElement).appendChild(tag);
  }
  function bindDynamicEl(el) {
    if (!el || el.nodeType !== 1 || !el.attributes) return;
    var found = [], attrs = Array.prototype.slice.call(el.attributes);
    for (var i = 0; i < attrs.length; i++) {
      var a = attrs[i], lname = a.name.toLowerCase();
      if (lname.indexOf('on') === 0 && dynEvents[lname.slice(2)]) { var code = (a.value || '').trim(); el.removeAttribute(a.name); if (code) found.push([lname.slice(2), code]); }
      else if (lname === 'href' && /^\\s*javascript:/i.test(a.value || '')) { var jcode = (a.value || '').replace(/^\\s*javascript:/i, '').trim(); el.setAttribute('href', '#'); if (jcode) found.push(['click', 'if (event && event.preventDefault) event.preventDefault();\\n' + jcode]); }
    }
    if (!found.length) return;
    var id = el.getAttribute('data-xev-d'); if (!id) { id = 'd' + (++dynSeq); el.setAttribute('data-xev-d', id); }
    var lines = [];
    for (var j = 0; j < found.length; j++) lines.push('el.addEventListener(' + JSON.stringify(found[j][0]) + ', function(event){ var r = (function(event){\\n' + found[j][1] + '\\n}).call(this, event); if (r === false && event && event.preventDefault) event.preventDefault(); });');
    pendingDyn.push({ id: id, lines: lines });
    if (!flushDynScheduled) { flushDynScheduled = true; Promise.resolve().then(flushDynamicBindings); }
  }
  function scanDynamicTree(node) { if (!node || node.nodeType !== 1) return; bindDynamicEl(node); if (node.querySelectorAll) { var all = node.querySelectorAll('*'); for (var i = 0; i < all.length; i++) bindDynamicEl(all[i]); } }
  if (typeof MutationObserver === 'function') {
    new MutationObserver(function (records) { for (var i = 0; i < records.length; i++) { var rec = records[i]; if (rec.type === 'attributes') { bindDynamicEl(rec.target); continue; } for (var j = 0; j < rec.addedNodes.length; j++) scanDynamicTree(rec.addedNodes[j]); } })
      .observe(document.documentElement, { childList: true, subtree: true, attributes: true });
  }
  window.addEventListener('DOMContentLoaded', function () { scanDynamicTree(document.body); });
  window.addEventListener('message', function (event) {
    var data = event && event.data;
    if (!data || typeof data !== 'object' || data.type !== 'xerxes-widget-theme') return;
    var isLight = data.theme === 'light';
    document.documentElement.classList.toggle('light', isLight);
    document.documentElement.setAttribute('data-theme', isLight ? 'light' : 'dark');
    window.dispatchEvent(new Event('themechange'));
  });${reportHeight}
})();`
}

function applyHtmlThemeAttributes(htmlOpenTag: string, theme: 'dark' | 'light'): string {
  let tag = /\bdata-theme\s*=/i.test(htmlOpenTag)
    ? htmlOpenTag.replace(/\bdata-theme\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/i, `data-theme="${theme}"`)
    : htmlOpenTag.replace(/>$/, ` data-theme="${theme}">`)
  if (theme !== 'light') return tag
  if (/\bclass\s*=\s*"([^"]*)"/i.test(tag)) return tag.replace(/\bclass\s*=\s*"([^"]*)"/i, (_, e: string) => /\blight\b/.test(e) ? `class="${e}"` : `class="${e.trim()} light"`)
  if (/\bclass\s*=\s*'([^']*)'/i.test(tag)) return tag.replace(/\bclass\s*=\s*'([^']*)'/i, (_, e: string) => /\blight\b/.test(e) ? `class='${e}'` : `class='${e.trim()} light'`)
  return tag.replace(/>$/, ' class="light">')
}

export function wrapWidgetHtml(rawHtml: string, options?: { readonly mode?: 'inline' | 'panel'; readonly theme?: 'dark' | 'light'; readonly embedId?: string }): string {
  const mode = options?.mode ?? 'inline', theme = options?.theme ?? 'dark', embedId = options?.embedId ?? 'widget'
  const isFullDoc = /^\s*(?:<!doctype\s+html\b|<html\b)/i.test(rawHtml.trim())
  const headInject = [
    '<meta charset="utf-8" />', '<meta name="viewport" content="width=device-width, initial-scale=1" />',
    `<meta http-equiv="Content-Security-Policy" content="${INNER_WIDGET_CSP}" />`,
    `<style data-xerxes-widget-tokens="1">\n${widgetTokensCss(mode, isFullDoc)}\n</style>`,
    `<script data-xerxes-widget-bridge="1">\n${widgetBridgeScript(mode, embedId)}\n</script>`,
    `<script data-xerxes-3d="1">\n${XERXES_3D_RUNTIME_SCRIPT}\n</script>`,
  ].join('\n')
  const wrapBare = (body: string) => `<!doctype html>\n<html lang="en" data-theme="${theme}"${theme === 'light' ? ' class="light"' : ''}>\n<head>\n${headInject}\n</head>\n<body>\n${body}\n</body>\n</html>`
  let assembled: string
  if (!isFullDoc) {
    assembled = wrapBare(rawHtml)
  } else {
    let doc = rawHtml
    const htmlMatch = /<html\b[^>]*>/i.exec(doc)
    if (htmlMatch) doc = doc.slice(0, htmlMatch.index) + applyHtmlThemeAttributes(htmlMatch[0], theme) + doc.slice(htmlMatch.index + htmlMatch[0].length)
    const headMatch = /<head\b[^>]*>/i.exec(doc), afterHtml = headMatch ? null : /<html\b[^>]*>/i.exec(doc)
    assembled = headMatch ? `${doc.slice(0, headMatch.index + headMatch[0].length)}\n${headInject}\n${doc.slice(headMatch.index + headMatch[0].length)}`
      : afterHtml ? `${doc.slice(0, afterHtml.index + afterHtml[0].length)}\n<head>\n${headInject}\n</head>\n${doc.slice(afterHtml.index + afterHtml[0].length)}` : wrapBare(doc)
  }
  return externalizeInlineScripts(rewriteInlineEventHandlers(assembled))
}

function makeBlobUrl(wrapped: string): string | null {
  if (typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function' || typeof Blob === 'undefined') return null
  return URL.createObjectURL(new Blob([wrapped], { type: 'text/html;charset=utf-8' }))
}

export const WidgetFrame = memo(function WidgetFrame(props: WidgetFrameProps): ReactElement {
  const { html, title: rawTitle, mode = 'inline', artifactId, onOpenPanel, className, embedded = false } = props
  const title = rawTitle ? decodeHtmlEntities(rawTitle) : rawTitle
  const openArtifactFromContext = useContext(WidgetOpenArtifactContext)
  const embedId = `xw-${useId().replace(/[^a-zA-Z0-9_-]/g, '')}`
  const is3d = useMemo(() => THREE_D_HINT_RE.test(html), [html])

  const [theme, setTheme] = useState<'dark' | 'light'>(() => readDocumentTheme())
  const initialThemeRef = useRef<'dark' | 'light'>(theme)
  const [localReload, setLocalReload] = useState(0)
  const reloadNonce = props.artifactReload?.revision ?? localReload
  const reload = props.artifactReload?.request ?? (() => setLocalReload(n => n + 1))
  const [showSource, setShowSource] = useState(false)
  const [fullscreen, setFullscreen] = useState(false)
  const [inViewport, setInViewport] = useState(true)
  const [inlineHeight, setInlineHeight] = useState<number>(() => is3d ? INLINE_3D_DEFAULT_HEIGHT : INLINE_DEFAULT_HEIGHT)
  const [blobUrl, setBlobUrl] = useState('')
  const [modalBlobUrl, setModalBlobUrl] = useState('')
  // Mount local documents with their contents in one step. A separate
  // about:blank -> blob: navigation can stall on a reopened file tab.
  const isFile = props.fileImages !== undefined
  const fileDocument = useMemo(() => isFile
    ? wrapWidgetHtml(html, { mode, theme: initialThemeRef.current, embedId })
    : undefined, [isFile, html, mode, embedId])

  const rootRef = useRef<HTMLElement>(null), iframeRef = useRef<HTMLIFrameElement>(null)
  const modalRef = useRef<HTMLDivElement>(null), modalIframeRef = useRef<HTMLIFrameElement>(null)
  const pushImages = useCallback((frame: HTMLIFrameElement | null) => {
    if (props.fileImages) frame?.contentWindow?.postMessage({ type: 'xerxes-file-images', images: props.fileImages }, '*')
  }, [props.fileImages])
  useEffect(() => {
    if (!props.onFileReady) return
    const ready = (event: MessageEvent) => {
      if (event.source && event.source === iframeRef.current?.contentWindow && event.data?.type === 'xerxes-file-ready') props.onFileReady?.()
    }
    window.addEventListener('message', ready)
    return () => window.removeEventListener('message', ready)
  }, [props.onFileReady])
  useEffect(() => { pushImages(iframeRef.current); pushImages(modalIframeRef.current) }, [pushImages])
  useDialogFocus(modalRef, fullscreen)

  const openPanelHandler = useMemo(() => onOpenPanel ?? (artifactId && openArtifactFromContext ? () => openArtifactFromContext(artifactId) : null), [onOpenPanel, artifactId, openArtifactFromContext])

  useEffect(() => {
    if (isFile) return
    if (showSource) { setBlobUrl(''); return }
    const url = makeBlobUrl(wrapWidgetHtml(html, { mode, theme: initialThemeRef.current, embedId }))
    if (!url) return
    setBlobUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [html, mode, embedId, reloadNonce, showSource, isFile])

  useEffect(() => {
    if (!fullscreen || isFile) { setModalBlobUrl(''); return }
    const url = makeBlobUrl(wrapWidgetHtml(html, { mode: 'panel', theme: readDocumentTheme(), embedId: `${embedId}-fs` }))
    if (!url) return
    setModalBlobUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [fullscreen, html, embedId, reloadNonce, isFile])

  const pushTheme = useCallback((frame: HTMLIFrameElement | null, nextTheme: 'dark' | 'light') => { try { frame?.contentWindow?.postMessage({ type: 'xerxes-widget-theme', theme: nextTheme }, '*') } catch {} }, [])
  const pushPause = useCallback((frame: HTMLIFrameElement | null, paused: boolean) => { try { frame?.contentWindow?.postMessage({ type: 'xerxes-widget-pause', paused }, '*') } catch {} }, [])

  useEffect(() => subscribeDocumentTheme(() => {
    const next = readDocumentTheme(); initialThemeRef.current = next; setTheme(next)
    pushTheme(iframeRef.current, next); pushTheme(modalIframeRef.current, next)
  }), [pushTheme])

  useEffect(() => {
    if (mode !== 'inline' || typeof IntersectionObserver === 'undefined' || !rootRef.current) return
    const observer = new IntersectionObserver(entries => { if (entries[0]) setInViewport(entries[0].isIntersecting) }, { rootMargin: '120px' })
    observer.observe(rootRef.current)
    return () => observer.disconnect()
  }, [mode])

  useEffect(() => {
    const sync = () => { const hostPaused = isPerfPaused(); pushPause(iframeRef.current, hostPaused || (!inViewport && mode === 'inline')); pushPause(modalIframeRef.current, hostPaused) }
    sync()
    return subscribePerfPaused(sync)
  }, [inViewport, mode, pushPause, blobUrl, modalBlobUrl])

  useEffect(() => {
    if (mode !== 'inline' || typeof window === 'undefined') return
    const onMessage = (event: MessageEvent) => {
      if (iframeRef.current && event.source !== iframeRef.current.contentWindow) return
      const payload = event.data as { type?: unknown; embedId?: unknown; height?: unknown } | null
      if (!payload || typeof payload !== 'object' || payload.type !== 'xerxes-widget-height' || payload.embedId !== embedId) return
      if (typeof payload.height === 'number' && Number.isFinite(payload.height)) setInlineHeight(Math.max(INLINE_MIN_HEIGHT, Math.min(INLINE_MAX_HEIGHT, Math.ceil(payload.height))))
    }
    window.addEventListener('message', onMessage)
    return () => window.removeEventListener('message', onMessage)
  }, [mode, embedId])

  useEffect(() => {
    if (!fullscreen || typeof window === 'undefined') return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); setFullscreen(false) } }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [fullscreen])

  const rootClasses = ['widget-frame', mode === 'panel' ? 'widget-frame--panel' : 'widget-frame--inline', embedded ? 'widget-frame--embedded' : '', showSource ? 'is-source' : '', className ?? ''].filter(Boolean).join(' ')
  const frameTitle = title || (is3d ? 'Interactive 3D scene' : 'Interactive widget')

  return (
    <section ref={rootRef} className={rootClasses} data-mode={mode} data-3d={is3d ? 'true' : undefined} data-artifact-id={artifactId || undefined} aria-label={frameTitle}>
      {mode === 'inline' && (
        <header className="widget-frame__bar">
          <span className="widget-frame__badge" data-3d={is3d ? 'true' : undefined}>{is3d ? '3D' : 'Interactive'}</span>
          {!embedded && title && <span className="widget-frame__title" title={title}>{title}</span>}
          <span className="widget-frame__spacer" />
          <div className="widget-frame__actions">
            <button type="button" className="widget-frame__btn" title="Reload widget" aria-label="Reload widget" onClick={reload}><Icon name="retry" size={12} /><span className="widget-frame__btn-label">Reload</span></button>
            <button type="button" className={`widget-frame__btn${showSource ? ' is-active' : ''}`} aria-pressed={showSource} title={showSource ? 'Show interactive preview' : 'Inspect HTML source'} onClick={() => setShowSource(v => !v)}><Icon name={showSource ? 'eye' : 'code'} size={12} /><span className="widget-frame__btn-label">{showSource ? 'Preview' : 'Source'}</span></button>
            {!embedded && openPanelHandler && <button type="button" className="widget-frame__btn" title="Open in Artifacts panel" onClick={openPanelHandler}><Icon name="half" size={12} /><span className="widget-frame__btn-label">Open in panel</span></button>}
            <button type="button" className="widget-frame__btn widget-frame__btn--icon" title="Fullscreen view" aria-label="Fullscreen view" onClick={() => setFullscreen(true)}><Icon name="expand" size={12} /></button>
          </div>
        </header>
      )}
      <div className="widget-frame__stage">
        {mode === 'panel' && <button type="button" className="widget-frame__panel-expand" title="Fullscreen view" aria-label="Fullscreen view" onClick={() => setFullscreen(true)}><Icon name="expand" size={12} /></button>}
        {showSource ? (
          <div className="widget-frame__source">
            <div className="widget-frame__source-bar"><span>html</span><CopyButton text={html} label="Copy widget source" /></div>
            <pre className="widget-frame__code"><code>{highlightCode(html, 'html')}</code></pre>
          </div>
        ) : (
          <iframe ref={iframeRef} className="widget-frame__iframe" title={frameTitle} sandbox="allow-scripts" src={isFile ? undefined : blobUrl || undefined} srcDoc={fileDocument}
            style={mode === 'inline' ? { height: `${inlineHeight}px` } : undefined}
            onLoad={() => { pushImages(iframeRef.current); pushTheme(iframeRef.current, theme); pushPause(iframeRef.current, isPerfPaused() || (!inViewport && mode === 'inline')) }} />
        )}
      </div>
      {fullscreen && typeof document !== 'undefined' && createPortal(
        <div className="atelier widget-modal-layer">
          <div className="widget-frame__modal-backdrop" onClick={e => { if (e.target === e.currentTarget) setFullscreen(false) }}>
            <div ref={modalRef} className="widget-frame__modal" role="dialog" aria-modal="true" aria-label={`${frameTitle} (fullscreen)`} tabIndex={-1}>
              <header className="widget-frame__bar widget-frame__modal-bar">
                <span className="widget-frame__badge" data-3d={is3d ? 'true' : undefined}>{is3d ? '3D' : 'Interactive'}</span>
                <span className="widget-frame__title" title={frameTitle}>{frameTitle}</span>
                <span className="widget-frame__spacer" />
                <div className="widget-frame__actions">
                  <button type="button" className="widget-frame__btn" title="Reload widget" onClick={reload}><Icon name="retry" size={12} /><span>Reload</span></button>
                  <button type="button" className="widget-frame__btn widget-frame__btn--icon" title="Close fullscreen (Esc)" aria-label="Close fullscreen" onClick={() => setFullscreen(false)}><Icon name="close" size={13} /></button>
                </div>
              </header>
              <iframe key={localReload} ref={modalIframeRef} className="widget-frame__iframe widget-frame__iframe--modal" title={`${frameTitle} (fullscreen)`} sandbox="allow-scripts" src={isFile ? undefined : modalBlobUrl || undefined} srcDoc={fileDocument}
                onLoad={() => { pushImages(modalIframeRef.current); pushTheme(modalIframeRef.current, theme); pushPause(modalIframeRef.current, isPerfPaused()) }} />
            </div>
          </div>
        </div>,
        document.body,
      )}
    </section>
  )
})

interface LoadedArtifactWidget { readonly title: string; readonly kind: string; readonly content: string; readonly revision: number }

function EmbedShell({ variant, embedded, artifactId, badge, title, actions, role, live, children }: {
  variant: string; embedded: boolean; artifactId: string; badge: string; title: string; actions?: ReactNode; role?: 'status' | 'alert'; live?: 'polite'; children: ReactNode
}): ReactElement {
  return (
    <div className={`widget-frame widget-frame--inline widget-frame--${variant}${embedded ? ' widget-frame--embedded' : ''}`} data-artifact-id={artifactId} {...(role ? { role } : {})} {...(live ? { 'aria-live': live } : {})}>
      <header className="widget-frame__bar"><span className="widget-frame__badge">{badge}</span>{!embedded && <span className="widget-frame__title">{title}</span>}<span className="widget-frame__spacer" />{actions}</header>
      {children}
    </div>
  )
}

interface ArtifactWidgetProps { readonly artifactId: string; readonly title?: string; readonly embedded?: boolean }

export function ArtifactWidgetEmbed(props: ArtifactWidgetProps): ReactElement {
  const sessionKey = useContext(WidgetSessionContext) || store.getSnapshot().sessionKey
  // Two threads can both own agy:chart.html. Never keep the previous iframe
  // alive under the next thread while waiting for its daemon response.
  return <SessionArtifactWidget key={`${sessionKey}\0${props.artifactId}`} {...props} sessionKey={sessionKey} />
}

function SessionArtifactWidget(props: ArtifactWidgetProps & { readonly sessionKey: string }): ReactElement {
  const { artifactId, title: rawTitle, embedded = false } = props
  const title = rawTitle ? decodeHtmlEntities(rawTitle) : rawTitle
  const { sessionKey } = props
  const openArtifact = useContext(WidgetOpenArtifactContext)
  const [loaded, setLoaded] = useState<LoadedArtifactWidget | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [reloadNonce, setReloadNonce] = useState(0)

  useEffect(() => {
    if (typeof window === 'undefined' || !window.xerxes?.onEvent) return
    const agyFilename = artifactId.startsWith('agy:') ? artifactId.slice('agy:'.length) : ''
    return window.xerxes.onEvent(({ type, payload }) => {
      if (type !== 'tool_result' || payload.permitted === false) return
      const name = text(payload.name), resultText = text(payload.result)
      if (name === 'ArtifactTool') { if (resultText.includes(`id ${artifactId},`)) setReloadNonce(n => n + 1); return }
      if (agyFilename && (name === 'write_file' || name === 'edit_file' || name === 'FileWriteTool' || name === 'FileEditTool')) {
        if (resultText.includes(agyFilename) || text(payload.arguments).includes(agyFilename)) setReloadNonce(n => n + 1)
      }
    })
  }, [artifactId])

  useEffect(() => {
    if (typeof window === 'undefined' || !window.xerxes?.call) { setLoading(false); return }
    let live = true
    setLoading(true); setError('')
    void desktopCall(window.xerxes, sessionKey, 'artifacts.read', { id: artifactId })
      .then(result => {
        if (!live) return
        const art = record(result.artifact), content = text(art.content)
        if (art.id !== artifactId) throw new Error('The requested artifact was not returned')
        if (!content) throw new Error('Artifact content is empty')
        setLoaded({ title: decodeHtmlEntities(text(art.title) || title || artifactId), kind: text(art.kind) || 'html', content, revision: reloadNonce })
        setLoading(false)
      })
      .catch(reason => { if (live) { setLoaded(null); setError(desktopError(reason)); setLoading(false) } })
    return () => { live = false }
  }, [artifactId, sessionKey, title, reloadNonce])

  const openPanel = useMemo(() => (openArtifact ? () => openArtifact(artifactId) : undefined), [openArtifact, artifactId])
  const openBtn = !embedded && openPanel ? <button type="button" className="widget-frame__btn" onClick={openPanel}><Icon name="half" size={12} /><span>Open in panel</span></button> : null

  if (loading && !loaded) return <EmbedShell variant="loading" embedded={embedded} artifactId={artifactId} badge="Interactive" title={title || `Artifact ${artifactId}`} actions={openBtn} role="status" live="polite"><div className="widget-frame__shimmer"><span className="widget-frame__shimmer-line" /><span className="widget-frame__shimmer-line is-short" /></div></EmbedShell>
  if (error || !loaded) return (
    <EmbedShell variant="error" embedded={embedded} artifactId={artifactId} badge="Artifact" title={title || artifactId} role="alert" actions={<div className="widget-frame__actions"><button type="button" className="widget-frame__btn" onClick={() => setReloadNonce(n => n + 1)}><Icon name="retry" size={12} /><span>Retry</span></button>{openBtn}</div>}>
      <p className="widget-frame__error-text">{error || 'Unable to load interactive artifact.'}</p>
    </EmbedShell>
  )
  if (loaded.kind !== 'html') return <EmbedShell variant="fallback" embedded={embedded} artifactId={artifactId} badge={loaded.kind} title={title || loaded.title} actions={openBtn}><p className="widget-frame__error-text">Open in the Artifacts panel to read this {loaded.kind} document.</p></EmbedShell>
  return <WidgetFrame html={loaded.content} title={title || loaded.title} mode="inline" artifactId={artifactId} {...(embedded ? { embedded: true } : {})} {...(openPanel ? { onOpenPanel: openPanel } : {})}
    {...(artifactId.startsWith('agy:') ? { artifactReload: { request: () => setReloadNonce(n => n + 1), revision: loaded.revision } } : {})} />
}
