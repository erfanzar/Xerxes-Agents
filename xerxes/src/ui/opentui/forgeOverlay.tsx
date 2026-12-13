// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { forgePackage, type ForgePackage, type ForgeParameter } from '../lib/forge.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import type { Theme } from '../theme.js'
import { DialogEmpty, FullScreenCanvasShell, type KeyboardHint } from './dialogChrome.js'
import { consumeKey, StatusMessage, stepIndex, useAliveRef, useScrollIntoView } from './overlayKit.js'
import { Box, Text } from './primitives.js'
import { RecordForm, type RecordField } from './recordForm.js'
import { isPlainLetter } from './settingsFormLayout.js'

const DEF_FIELDS: RecordField[] = [{ key: 'name', label: 'Package name', help: 'A reusable template name, for example release-note.' }, { key: 'version', label: 'Version', help: 'Use a new version such as 1.0.0. Saved versions are immutable.' }, { key: 'description', label: 'Description', help: 'Explain what this package produces.' }, { key: 'template', label: 'Template', help: 'Text with {{parameter}} placeholders. Add their declarations in review.' }]
const PARAM_FIELDS: RecordField[] = [{ key: 'name', label: 'Parameter name', help: 'Matches {{name}} in the template.' }, { key: 'description', label: 'Parameter description' }, { key: 'required', label: 'Required?', help: 'Enter yes or no.' }, { key: 'useDefault', label: 'Use a default?', help: 'Enter yes or no. An empty default is different from no default.' }, { key: 'default', label: 'Default value', help: 'Used only when Use a default is yes.' }]
type Definition = { values: Record<string, string>; parameters: ForgeParameter[] }
type Mode = 'browse' | 'define' | 'review' | 'parameter' | 'run' | 'remove' | 'output'
const EMPTY_DEF = (): Definition => ({ values: { name: '', version: '1.0.0', description: '', template: '' }, parameters: [] })
const fmtParam = (p: ForgeParameter) => `${p.name} · ${p.required ? 'required' : 'optional'}${p.default === undefined ? '' : ` · default: ${p.default}`} — ${p.description}`
const drafts = new Map<string, Definition>()

export function ForgeOverlay({ t, sessionId, onClose }: { t: Theme; sessionId: string; onClose: () => void }) {
  const gateway = useOptionalGateway(), fullHeight = Math.max(12, Math.floor(useTerminalDimensions().height))
  const [rows, setRows] = useState<ForgePackage[]>([]), [selected, setSelected] = useState(0), [detail, setDetail] = useState<ForgePackage | null>(null)
  const [mode, setMode] = useState<Mode>('browse'), [removal, setRemoval] = useState<Pick<ForgePackage, 'name' | 'version'> | null>(null)
  const [definition, setDefinition] = useState<Definition>(() => drafts.get(sessionId) ?? EMPTY_DEF())
  const [paramIdx, setParamIdx] = useState(0), [param, setParam] = useState<Record<string, string>>({}), [inputs, setInputs] = useState<Record<string, string>>({}), [output, setOutput] = useState('')
  const [busy, setBusy] = useState(false), [loading, setLoading] = useState(false), [inspecting, setInspecting] = useState(false), [error, setError] = useState(''), [refresh, setRefresh] = useState(0)
  const alive = useAliveRef(), action = useRef(false), scroll = useRef<ScrollBoxRenderable | null>(null)
  const active = rows[selected], removalMatches = !!removal && removal.name === active?.name && removal.version === active.version && removal.name === detail?.name && removal.version === detail.version
  const remember = (next: Definition) => { drafts.set(sessionId, next); setDefinition(next) }
  useEffect(() => { if (mode === 'remove' && !removalMatches) { setRemoval(null); setMode('browse') } }, [mode, removalMatches])
  useEffect(() => {
    let cur = true
    if (!gateway) { setError('Connect to a daemon to use Forge.'); return }
    setLoading(true)
    void gateway.rpc('forge.list', {}).then(res => {
      if (!cur) return
      if (!res?.ok || !Array.isArray(res.packages)) throw new Error(String(res?.error || 'Could not load Forge packages'))
      setRows(res.packages.map(v => forgePackage(v))); setSelected(v => Math.min(v, Math.max(0, res.packages!.length - 1))); setError('')
    }).catch(e => { if (cur) setError(String(e)) }).finally(() => { if (cur) setLoading(false) })
    return () => { cur = false }
  }, [gateway, refresh])
  useEffect(() => {
    let cur = true; setDetail(null); setInspecting(Boolean(active && gateway))
    if (!gateway || !active) return
    void gateway.rpc('forge.inspect', { name: active.name, version: active.version }).then(res => {
      if (!cur) return
      if (!res?.ok) throw new Error(String(res?.error || 'Could not inspect package'))
      const parsed = forgePackage(res.package, true)
      if (parsed.name !== active.name || parsed.version !== active.version) throw new Error('Package changed. Refresh before continuing.')
      setDetail(parsed); setError('')
    }).catch(e => { if (cur) setError(String(e)) }).finally(() => { if (cur) setInspecting(false) })
    return () => { cur = false }
  }, [gateway, active?.name, active?.version, refresh])
  useEffect(() => { scroll.current?.scrollTo(0) }, [selected, mode])
  useScrollIntoView(scroll, mode === 'review' ? `parameter-${paramIdx}` : null, [paramIdx, mode])
  const perform = async (method: 'forge.define' | 'forge.run' | 'forge.undefine') => {
    if (!gateway || action.current || (method !== 'forge.define' && !detail) || (method === 'forge.undefine' && !removalMatches)) return
    action.current = true; setBusy(true); setError('')
    try {
      const params = method === 'forge.define' ? { ...definition.values, parameters: definition.parameters, confirm: true } : method === 'forge.undefine' ? { ...removal, confirm: true } : { name: detail!.name, version: detail!.version, input: inputs }
      const res = await gateway.rpc(method, params)
      if (!res?.ok) throw new Error(String(res?.error || 'Forge request failed'))
      if (!alive.current) return
      if (method === 'forge.run') { if (typeof res.output !== 'string') throw new Error('Forge did not return text output'); setOutput(res.output); setMode('output') }
      else { if (method === 'forge.define') { drafts.delete(sessionId); setDefinition(EMPTY_DEF()) }; setMode('browse'); setRefresh(v => v + 1) }
    } catch (e) { if (alive.current) setError(String(e)) } finally { action.current = false; if (alive.current) setBusy(false) }
  }
  const editParam = (idx: number) => {
    const p = definition.parameters[idx]
    setParamIdx(idx); setParam(p ? { name: p.name, description: p.description, required: p.required ? 'yes' : 'no', useDefault: p.default === undefined ? 'no' : 'yes', default: p.default ?? '' } : { name: '', description: '', required: 'yes', useDefault: 'no', default: '' })
    setMode('parameter'); setError('')
  }
  const saveParam = () => {
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(param.name ?? '') || !['yes', 'no'].includes(param.required ?? '') || !['yes', 'no'].includes(param.useDefault ?? '')) { setError('Use a valid parameter name and yes/no for both options.'); return }
    if (definition.parameters.some((p, i) => i !== paramIdx && p.name === param.name)) { setError('Parameter names must be unique.'); return }
    const next = [...definition.parameters]
    next[paramIdx] = { name: param.name!, description: param.description ?? '', required: param.required === 'yes', ...(param.useDefault === 'yes' ? { default: param.default ?? '' } : {}) }
    remember({ ...definition, parameters: next }); setMode('review'); setError('')
  }
  useKeyboard(key => {
    if (key.eventType === 'release' || mode === 'define' || mode === 'parameter' || mode === 'run') return
    consumeKey(key); if (busy) return
    const n = key.name
    if (n === 'escape') { setError(''); if (mode === 'browse') onClose(); else setMode('browse'); return }
    if (isPageUpKey(key) || isPageDownKey(key)) { scroll.current?.scrollBy(isPageUpKey(key) ? -8 : 8); return }
    if (n === 'home' || n === 'end') { scroll.current?.scrollTo(n === 'home' ? 0 : Number.MAX_SAFE_INTEGER); return }
    if (mode === 'remove') { if (isPlainLetter(key, 'y')) void perform('forge.undefine'); else if (isPlainLetter(key, 'n')) setMode('browse'); return }
    if (mode === 'review') {
      if (n === 'a') editParam(definition.parameters.length)
      else if (n === 'e') editParam(paramIdx)
      else if (n === 'up' || n === 'down') setParamIdx(v => stepIndex(v, n === 'up' ? -1 : 1, definition.parameters.length))
      else if (n === 'd') { remember({ ...definition, parameters: definition.parameters.filter((_, i) => i !== paramIdx) }); setParamIdx(0) }
      else if (n === 'b') setMode('define')
      else if (key.ctrl && n === 's') void perform('forge.define')
      return
    }
    if (mode === 'output') { if (n === 'b') setMode('run'); return }
    if (n === 'up' || n === 'down') setSelected(v => stepIndex(v, n === 'up' ? -1 : 1, rows.length))
    else if (n === 'n') { setMode('define'); setError('') }
    else if (n === 'r') setRefresh(v => v + 1)
    else if (isPlainLetter(key, 'd') && detail && active?.name === detail.name && active.version === detail.version) { setRemoval({ name: detail.name, version: detail.version }); setMode('remove') }
    else if ((isAcceptKey(key) || n === 'x') && detail) { setInputs(Object.fromEntries(detail.parameters.filter(p => p.default !== undefined).map(p => [p.name, p.default!]))); setMode('run'); setError('') }
  })
  const count = Math.max(1, Math.min(6, Math.floor(fullHeight / 5))), start = Math.max(0, selected - count + 1), isForm = mode === 'define' || mode === 'parameter' || mode === 'run'
  const title = mode === 'browse' ? 'Forge packages' : mode === 'define' ? 'Define package' : mode === 'review' ? 'Review definition' : mode === 'parameter' ? 'Parameter' : mode === 'run' ? `Run · ${detail?.name}` : mode === 'remove' ? 'Remove package?' : 'Package output'
  const hints: KeyboardHint[] = [...(mode === 'browse' ? [{ key: '↑↓', label: 'select' }, { key: 'Enter', label: 'run' }, { key: 'N', label: 'new/draft' }, { key: 'D', label: 'remove' }, { key: 'R', label: 'refresh' }, { key: '⌃b/⌃f', label: 'page' }] : mode === 'review' ? [{ key: 'A', label: 'add parameter' }, { key: '↑↓', label: 'select' }, { key: 'E', label: 'edit' }, { key: 'D', label: 'remove' }, { key: 'B', label: 'definition' }, { key: 'Ctrl+S', label: 'save' }] : mode === 'output' ? [{ key: 'B', label: 'inputs' }, { key: '⌃b/⌃f', label: 'page' }] : [{ key: 'Y', label: 'remove' }, { key: 'N', label: 'cancel' }]), { key: 'Esc', label: mode === 'browse' ? 'close' : 'back' }]
  return (
    <FullScreenCanvasShell {...(isForm ? {} : busy ? { footer: <Text color={t.ds.secondary}>Working…</Text> } : { keyboardHints: hints })} t={t} title={title} titleMeta="Reusable text templates · no shell execution">
      {error ? <box flexShrink={0} maxHeight={2} overflow="hidden"><StatusMessage t={t} text={error} tone="warn" /></box> : null}
      {mode === 'define' ? <RecordForm busy={busy} fields={DEF_FIELDS} onBack={() => setMode('browse')} onChange={(k, v) => remember({ ...definition, values: { ...definition.values, [k]: v } })} onSubmit={() => { setMode('review'); setError('') }} submitLabel="review" t={t} values={definition.values} />
        : mode === 'parameter' ? <RecordForm busy={busy} fields={PARAM_FIELDS} onBack={() => setMode('review')} onChange={(k, v) => setParam(p => ({ ...p, [k]: v }))} onSubmit={saveParam} submitLabel="keep parameter" t={t} values={param} />
        : mode === 'run' ? <RecordForm busy={busy} fields={detail?.parameters.map(p => ({ key: p.name, label: p.name + (p.required ? ' · required' : ' · optional'), help: p.description + (p.default === undefined ? '' : ` Default: ${p.default}`) })) ?? []} onBack={() => setMode('browse')} onChange={(k, v) => setInputs(p => ({ ...p, [k]: v }))} onSubmit={() => void perform('forge.run')} submitLabel="run" t={t} values={inputs} />
        : <>
          {mode === 'browse' && rows.length > 0 ? <Box flexDirection="column" flexShrink={0} width="100%">{rows.slice(start, start + count).map((r, i) => <Box backgroundColor={selected === start + i ? t.ds.selected : undefined} key={`${r.name}@${r.version}`} onMouseDown={() => { if (!busy) setSelected(start + i) }} paddingX={1}><Text bold={selected === start + i} color={selected === start + i ? t.color.accent : t.color.text} wrap="truncate-end">{selected === start + i ? '> ' : '  '}{r.name} · {r.version}</Text></Box>)}</Box> : null}
          <Box {...(mode === 'browse' && rows.length > 0 && fullHeight >= 24 ? { borderColor: t.ds.hairline, borderSides: ['top' as const], marginTop: 1, paddingTop: 1 } : {})} flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0} width="100%">
            <scrollbox contentOptions={{ flexDirection: 'column' }} ref={scroll} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }}>
              {mode === 'browse' ? detail ? <Box flexDirection="column" flexShrink={0}><Text bold color={t.color.accent} wrap="wrap">{detail.name} · {detail.version}</Text><Text color={t.color.text} wrap="wrap">{detail.description}</Text><Text color={t.ds.meta}>Created {detail.createdAt}</Text>{detail.parameters.length > 0 ? <Box flexDirection="column" flexShrink={0} marginTop={1}><Text bold color={t.ds.secondary}>PARAMETERS</Text>{detail.parameters.map(p => <Text color={t.ds.secondary} key={p.name} wrap="wrap">{`  ${fmtParam(p)}`}</Text>)}</Box> : null}<Box flexDirection="column" flexShrink={0} marginTop={1}><Text bold color={t.ds.secondary}>TEMPLATE</Text><Text color={t.color.text} wrap="wrap">{detail.template}</Text></Box></Box>
                : <DialogEmpty description="N defines a reusable text template. R retries discovery." symbol="≡" t={t} title={loading || inspecting ? 'Loading packages…' : error ? 'Package unavailable.' : 'No Forge packages.'} />
                : mode === 'review' ? <><Text bold color={t.color.accent} wrap="wrap">{definition.values.name} · {definition.values.version}</Text><Text color={t.color.text} wrap="wrap">{definition.values.description}</Text><Box flexDirection="column" flexShrink={0} marginTop={1}><Text bold color={t.ds.secondary}>TEMPLATE</Text><Text color={t.color.text} wrap="wrap">{definition.values.template}</Text></Box><Box flexDirection="column" flexShrink={0} marginTop={1}><Text color={t.ds.secondary}>Parameters · {definition.parameters.length}</Text>{definition.parameters.map((p, i) => <box flexShrink={0} id={`parameter-${i}`} key={p.name}><Text color={i === paramIdx ? t.color.accent : t.color.text} wrap="wrap">{i === paramIdx ? '> ' : '  '}{fmtParam(p)}</Text></box>)}</Box><Box flexShrink={0} marginTop={1}><Text color={t.color.warn} wrap="wrap">Ctrl+S confirms saving this immutable version.</Text></Box></>
                : mode === 'remove' ? <Text color={t.color.warn} wrap="wrap">Remove {removal?.name}@{removal?.version}? This deletes the saved package version. Y confirms; N or Escape cancels.</Text>
                : <Text color={t.color.text} wrap="wrap">{output || '(empty output)'}</Text>}
            </scrollbox>
          </Box>
        </>}
    </FullScreenCanvasShell>
  )
}
