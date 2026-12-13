// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { createElement, type ReactElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { ValidationError } from '../src/core/errors.js'
import { Shell } from '../src/desktop/renderer/App.js'
import { Markdown, parseEmbedLine } from '../src/desktop/renderer/markdown.js'
import { Store, type Snapshot } from '../src/desktop/renderer/store.js'
import { ArtifactWidgetEmbed, WidgetFrame, WidgetOpenArtifactContext, WidgetSessionContext, wrapWidgetHtml } from '../src/desktop/renderer/WidgetFrame.js'
import { XERXES_3D_RUNTIME_SCRIPT } from '../src/desktop/renderer/xerxes3dRuntime.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { lintHarness } from '../src/extensions/harnessLint.js'
import { SkillRegistry, parseSkillMarkdown } from '../src/extensions/skills.js'
import { ArtifactStore } from '../src/session/artifacts.js'
import { CLAUDE_WORKFLOW_TOOL_DEFINITIONS, ClaudeWorkflowTools } from '../src/tools/claudeTools/workflow.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'
import { withTempDir } from './support/tempWorkspace.js'

const RENDERER_DIR = join(import.meta.dir, '..', 'src', 'desktop', 'renderer')
const SKILL_PATH = join(import.meta.dir, '..', 'skills', 'generative-ui', 'SKILL.md')
const render = (el: ReactElement): string => renderToStaticMarkup(el)
const expectNoHex = (html: string): void => { expect(html.match(/#[0-9a-fA-F]{6}\b/g) ?? []).toEqual([]) }
const baseSnapshot = (overrides: Partial<Snapshot>): Snapshot => ({ ...new Store().getSnapshot(), connection: 'online', cwd: '/repo', model: 'kimi', sessionKey: 'sess-1', mcpStatus: {}, permissionMode: '', snippets: {}, ...overrides })
const decodeDataScripts = (html: string): string => [...html.matchAll(/src="data:text\/javascript;base64,([^"]+)"/g)].map(m => Buffer.from(m[1] ?? '', 'base64').toString('utf8')).join('\n')

test('XERXES_3D_RUNTIME_SCRIPT executes cleanly and renders all 3D primitives, particles, labels, and orbit controls', () => {
  const calls: string[] = [], listeners = new Map<string, Array<(event: unknown) => void>>()
  const rec = (name: string) => () => calls.push(name)
  const mockCtx = {
    fillStyle: '', strokeStyle: '', lineWidth: 1, lineJoin: 'round', lineCap: 'round', font: '', textAlign: 'center', textBaseline: 'middle',
    setTransform: rec('setTransform'), clearRect: rec('clearRect'), fillRect: rec('fillRect'), beginPath: rec('beginPath'), moveTo: rec('moveTo'),
    lineTo: rec('lineTo'), closePath: rec('closePath'), fill: rec('fill'), stroke: rec('stroke'), arc: rec('arc'), rect: rec('rect'),
    roundRect: rec('roundRect'), fillText: rec('fillText'), save: rec('save'), restore: rec('restore'), setLineDash: rec('setLineDash'),
    measureText: (s: string) => ({ width: s.length * 6 }), createRadialGradient: () => ({ addColorStop: () => {} }),
  }
  const mockCanvas = {
    width: 600, height: 360, clientWidth: 600, clientHeight: 360, style: { cursor: '', touchAction: '' },
    getBoundingClientRect: () => ({ width: 600, height: 360 }), getContext: (k: string) => (k === '2d' ? mockCtx : null),
    addEventListener: (t: string, fn: (e: unknown) => void) => { const list = listeners.get(t) ?? []; list.push(fn); listeners.set(t, list) },
    removeEventListener: (t: string, fn: (e: unknown) => void) => { listeners.set(t, (listeners.get(t) ?? []).filter(i => i !== fn)) },
  }
  const fakeWindow: Record<string, unknown> = { devicePixelRatio: 2, addEventListener: () => {}, removeEventListener: () => {} }
  new Function('window', 'globalThis', XERXES_3D_RUNTIME_SCRIPT)(fakeWindow, fakeWindow)

  const engine = fakeWindow.Xerxes3D as { __version: string; createScene: (c: unknown, o?: Record<string, unknown>) => Record<string, (...a: unknown[]) => unknown> }
  expect(engine.__version).toBe('1.0')
  const scene = engine.createScene(mockCanvas, { background: 'cosmic', distance: 5, autoRotate: 0.3 })
  scene.grid({ size: 6, divisions: 6 }); scene.axes({ size: 2 }); scene.box({ size: 0.6, position: [-1.5, 0, 0] })
  scene.sphere({ radius: 0.45, position: [1.5, 0, 0] }); scene.torus({ radius: 0.8, tube: 0.2, position: [0, 0, -1.2] })
  scene.torusKnot({ radius: 1.0, tube: 0.25, color: '#a855f7', colorB: '#fbbf24' }); scene.icosahedron({ radius: 0.4, detail: 1, position: [0, 1.4, 0] })
  scene.cylinder({ radiusTop: 0.2, radiusBottom: 0.3, height: 0.8, position: [0, -1.2, 0] }); scene.cone({ radius: 0.3, height: 0.7, position: [1, -1, 0] })
  scene.plane({ width: 1, height: 1, position: [0, -1.4, 0] }); scene.mesh({ vertices: [[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces: [[0, 1, 2]] }, { doubleSided: true })
  scene.line([[0, 0, 0], [1, 1, 1]], { dashed: true }); scene.particles({ count: 24, radius: 2.2, glow: true }); scene.label([0, 1.6, 0], 'Simurgh Knot')

  let tickCount = 0
  scene.animate(() => { tickCount += 1 })
  expect(tickCount).toBe(1)
  expect(calls.filter(c => c === 'fill').length).toBeGreaterThan(100)
  expect(calls.filter(c => c === 'arc').length).toBeGreaterThan(20)
  expect(calls).toContain('fillText')

  const beforeCam = scene.getCamera() as { azimuth: number; distance: number }
  listeners.get('pointerdown')?.[0]?.({ clientX: 100, clientY: 100 })
  listeners.get('pointermove')?.[0]?.({ clientX: 160, clientY: 120 })
  listeners.get('pointerup')?.[0]?.({})
  listeners.get('wheel')?.[0]?.({ deltaY: 80, preventDefault: () => {} })
  const movedCam = scene.getCamera() as { azimuth: number; distance: number }
  expect(movedCam.azimuth).not.toBe(beforeCam.azimuth)
  expect(movedCam.distance).toBeGreaterThan(beforeCam.distance)
  listeners.get('dblclick')?.[0]?.({})
  const resetCam = scene.getCamera() as { azimuth: number; distance: number }
  expect(resetCam.azimuth).toBeCloseTo(beforeCam.azimuth, 5)
  expect(resetCam.distance).toBeCloseTo(beforeCam.distance, 5)
  scene.dispose()
  expect(listeners.get('pointerdown')).toEqual([])
})

test('wrapWidgetHtml injects offline CSP, theme tokens, Xerxes3D runtime, and inline auto-height bridge', () => {
  const bare = wrapWidgetHtml('<div class="x-card">Hello</div><script>window.__demo = 1;</script>', { mode: 'inline', theme: 'dark', embedId: 'emb-42' })
  expectMarkupContainsAll(bare, ['<!doctype html>', "default-src 'none'; script-src 'unsafe-inline' data:; style-src 'unsafe-inline'; img-src data: blob:; font-src data:;", '--background:', '--primary:', '--chart-6:', 'html.light', 'src="data:text/javascript;base64,', '<div class="x-card">Hello</div>'])
  expectMarkupContainsAll(decodeDataScripts(bare), ['global.Xerxes3D', 'xerxes-widget-theme', "window.dispatchEvent(new Event('themechange'))", "type: 'xerxes-widget-height', embedId: 'emb-42'", 'window.__demo = 1;'])

  const full = wrapWidgetHtml('<!doctype html><html lang="en"><head><title>Demo</title></head><body><canvas id="c"></canvas></body></html>', { mode: 'panel', theme: 'light', embedId: 'panel-1' })
  expectMarkupContainsAll(full, ['class="light"', 'data-theme="light"', '<title>Demo</title>', '@layer xerxes-defaults'])
  expect(full).not.toContain('font-size: 13.5px')
  expect(full).not.toMatch(/[^-]height:\s*100%/)
  const fullScripts = decodeDataScripts(full)
  expect(fullScripts).toContain('global.Xerxes3D')
  expect(fullScripts).not.toContain('xerxes-widget-height')

  const interactive = wrapWidgetHtml(
    `<button id="b" onclick="selectTab(&quot;metrics&quot;)">Metrics</button><input id="r" type="range" oninput="setVal(this.value)" /><a id="a" href="javascript:jump(2)">Jump</a><template><button onclick="fromTemplate()">Tpl</button></template><script>const tpl = '<button onclick="keepInScript()">Keep</button>';</script>`,
    { mode: 'panel', theme: 'dark', embedId: 'int-1' },
  )
  expect(interactive).not.toMatch(/<button id="b"[^>]*\bonclick=/i)
  expect(interactive).not.toMatch(/<input[^>]*\boninput=/i)
  expect(interactive).not.toMatch(/<a[^>]*href="javascript:/i)
  expectMarkupContainsAll(interactive, ['<template><button onclick="fromTemplate()">Tpl</button></template>', 'data-xev="e0"', 'data-xev="e1"', 'data-xev="e2"'])
  expectMarkupContainsAll(decodeDataScripts(interactive), ['selectTab("metrics")', 'setVal(this.value)', 'jump(2)', 'keepInScript()', "installMemoryStorage('localStorage')", 'bindDynamicEl', 'flushDynamicBindings'])
})

test('WidgetFrame uses strict sandbox="allow-scripts", detects 3D badge, avoids literal hex colors, and revokes blob URLs', async () => {
  const html3d = render(createElement(WidgetOpenArtifactContext.Provider, { value: () => {} }, createElement(WidgetFrame, { html: '<canvas id="c"></canvas><script>Xerxes3D.createScene("#c").torusKnot()</script>', title: 'Cosmic Torus Knot', mode: 'inline', artifactId: 'art3d00001' })))
  expectMarkupContainsAll(html3d, ['sandbox="allow-scripts"', 'data-3d="true"', '>3D<', 'Cosmic Torus Knot', 'Open in panel', 'Source', 'Reload'])
  expect(html3d).not.toContain('allow-same-origin')
  expectNoHex(html3d)

  const htmlPlain = render(createElement(WidgetFrame, { html: '<div class="x-card">Interactive calculator</div>', title: 'Calculator', mode: 'panel' }))
  expectMarkupContainsAll(htmlPlain, ['sandbox="allow-scripts"', 'widget-frame--panel', 'widget-frame__panel-expand'])
  for (const absent of ['widget-frame__bar', 'data-3d="true"', 'Open in panel']) expect(htmlPlain).not.toContain(absent)
  expectNoHex(htmlPlain)

  const source = await readFile(join(RENDERER_DIR, 'WidgetFrame.tsx'), 'utf8')
  expectMarkupContainsAll(source, ['URL.createObjectURL', 'URL.revokeObjectURL', "'artifacts.read'"])
  expect(source).not.toContain('allow-same-origin')
})

test('ArtifactWidgetEmbed renders loading state cleanly with context and zero hex literals', () => {
  const html = render(createElement(WidgetSessionContext.Provider, { value: 'sess-9' }, createElement(WidgetOpenArtifactContext.Provider, { value: () => {} }, createElement(ArtifactWidgetEmbed, { artifactId: 'abc1234567', title: 'Orbital Explorer' }))))
  expectMarkupContainsAll(html, ['data-artifact-id="abc1234567"', 'Orbital Explorer', 'Open in panel'])
  expectNoHex(html)
})

test('markdown renders <xerxes-embed>, <agent-embed>, ```widget, ```html-widget, and ```3d inline while keeping ```html as code', () => {
  expect(parseEmbedLine('<xerxes-embed artifact="a1b2c3d4"></xerxes-embed>')).toEqual({ artifactId: 'a1b2c3d4' })
  expect(parseEmbedLine('<xerxes-embed artifact="a1b2c3d4" title="My Sim"></xerxes-embed>')).toEqual({ artifactId: 'a1b2c3d4', title: 'My Sim' })
  expect(parseEmbedLine('<agent-embed src="artifact://z9y8x7w6"></agent-embed>')).toEqual({ artifactId: 'z9y8x7w6' })
  expect(parseEmbedLine('<agent-embed src="file:///opt/demo/.gemini/antigravity-cli/brain/83077c62-1572-4755-a9d0-b21533b609c1/orbital%20scene.html" title="Orbital"></agent-embed>')).toEqual({ artifactId: 'agy:orbital scene.html', title: 'Orbital' })
  expect(parseEmbedLine('<agent-embed src="artifact://agy:widget.html"></agent-embed>')).toEqual({ artifactId: 'agy:widget.html' })
  for (const bad of [
    '<agent-embed src="file:///etc/passwd"></agent-embed>',
    '<agent-embed src="file:///opt/demo/.gemini/antigravity-cli/brain/sess-1/..%2Fsecret.html"></agent-embed>',
    '<agent-embed src="file:///opt/demo/.gemini/antigravity-cli/brain/sess-1/notes.md"></agent-embed>',
    '<agent-embed src="https://evil.example/x.html"></agent-embed>',
  ]) expect(parseEmbedLine(bad)).toBeNull()

  const md = [
    'Here is an interactive artifact:', '', '<xerxes-embed artifact="art12345" title="Simurgh Scene"></xerxes-embed>', '',
    '<agent-embed src="artifact://art67890"></agent-embed>', '', '```widget Interactive Slider', '<div class="x-row"><input type="range" /></div>', '```', '',
    '```html-widget', '<div class="x-card">Widget HTML</div>', '```', '', '```3d Quick Knot', 'const s = Xerxes3D.createScene(canvas); s.torusKnot(); s.animate();', '```', '',
    'And a plain HTML code sample:', '', '```html', '<div class="example">Plain code only</div>', '```',
  ].join('\n')
  const rendered = render(createElement(Markdown, { text: md }))
  expectMarkupContainsAll(rendered, ['data-artifact-id="art12345"', 'Simurgh Scene', 'data-artifact-id="art67890"', 'Interactive Slider', 'Quick Knot', 'data-3d="true"', 'sandbox="allow-scripts"', 'data-lang="html"'])
  expect((rendered.match(/<iframe /g) ?? []).length).toBe(3)

  const unclosed = render(createElement(Markdown, { text: '```widget\n<div>partial' }))
  expect(unclosed).not.toContain('<iframe ')
  expect(unclosed).toContain('data-lang="widget"')

  expectMarkupContainsAll(render(createElement(Markdown, { text: '<agent-embed src="file:///opt/demo/.gemini/antigravity-cli/brain/sess-1/render.png" title="3D Render"></agent-embed>' })), ['Loading image: 3D Render', '/opt/demo/.gemini/antigravity-cli/brain/sess-1/render.png'])
})

test('ArtifactTool accepts optional embed boolean and returns inline embed hint for html artifacts', async () => {
  const artifactDef = CLAUDE_WORKFLOW_TOOL_DEFINITIONS.find(tool => tool.function.name === 'ArtifactTool')
  expect(artifactDef).toBeDefined()
  expect((artifactDef!.function.parameters as { properties: Record<string, { type?: string }> }).properties.embed?.type).toBe('boolean')

  await withTempDir(async dir => {
    const workflow = new ClaudeWorkflowTools({ artifactStore: new ArtifactStore({ root: dir }) }, new ToolRegistry())
    const created = await workflow.execute('ArtifactTool', { action: 'create', title: '3D Knot', kind: 'html', embed: true, content: '<canvas id="c"></canvas><script>Xerxes3D.createScene("#c").torusKnot()</script>' }, { agentId: 'default', sessionId: 'sess-genui' })
    expect(typeof created).toBe('string')
    expect(created as string).toMatch(/^Created artifact "3D Knot" \(id [a-z0-9]+, version 1\)\./)
    expect(created as string).toContain('<xerxes-embed artifact="')
    await expect(workflow.execute('ArtifactTool', { action: 'create', title: 'Bad embed', kind: 'html', embed: 'yes', content: '<p>x</p>' }, { agentId: 'default', sessionId: 'sess-genui' })).rejects.toThrow(ValidationError)
  }, 'xerxes-genui-')
})

test('bundled generative-ui skill loads cleanly with zero lint findings', async () => {
  const raw = await readFile(SKILL_PATH, 'utf8')
  expect(lintHarness([{ path: SKILL_PATH, content: raw }])).toEqual([])
  const parsed = parseSkillMarkdown(raw, SKILL_PATH)
  expect(parsed.metadata.name).toBe('generative-ui')
  expect(parsed.metadata.tags).toContain('3d')
  expectMarkupContainsAll(parsed.instructions, ['License: Apache-2.0', 'window.Xerxes3D', '<xerxes-embed artifact=', 'ArtifactTool'])
  const registry = new SkillRegistry()
  await registry.discover(join(import.meta.dir, '..', 'skills'))
  expect(registry.get('generative-ui')).toBeDefined()
})

test('WorkspaceGate omits the decorative mark and Offline renders the AgentOrb with zero hex literals', () => {
  const gateHtml = render(createElement(Shell, { snap: baseSnapshot({ noWorkspace: true }) }))
  expect(gateHtml).not.toContain('wsgate__mark')
  expect(gateHtml).toContain('Open your first workspace')
  expectNoHex(gateHtml)
  const offlineHtml = render(createElement(Shell, { snap: baseSnapshot({ connection: 'offline', blocks: [] }) }))
  expectMarkupContainsAll(offlineHtml, ['offline__mark', 'class="agent-orb"'])
  expectNoHex(offlineHtml)
})
