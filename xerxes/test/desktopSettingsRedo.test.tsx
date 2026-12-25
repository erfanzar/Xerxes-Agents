// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import { GoogleMcpCatalogView } from '../src/desktop/renderer/GoogleMcpCatalog.js'
import { McpServerRow } from '../src/desktop/renderer/McpEditor.js'
import { matchingSettingsTabs } from '../src/desktop/renderer/Overlays.js'
import { SettingsSwitch, SettingsSwitchRow } from '../src/desktop/renderer/panelPrimitives.js'

const noop = (): void => {}

test('Settings switches use one native Space/Enter button and disable it while busy', () => {
  for (const checked of [false, true]) {
    const changes: boolean[] = []
    const props = { title: 'Send alerts', checked, onChange: (value: boolean) => changes.push(value) }
    const html = renderToStaticMarkup(<SettingsSwitchRow {...props} description="Show desktop alerts" busy={checked} status="Ready" />)
    expect(html.match(/<button\b/g)).toHaveLength(1)
    expect(html).toContain('type="button"')
    expect(html).toContain('role="switch"')
    expect(html).toContain('aria-label="Send alerts"')
    expect(html).toContain(`aria-checked="${checked}"`)
    expect(html).toContain(`aria-busy="${checked}"`)
    expect(html.includes('disabled=""')).toBe(checked)
    expect(html).toContain('role="status">Ready')
    // Native buttons synthesize a click for both keys. A separate key handler would double-toggle.
    const button = SettingsSwitch(props)
    expect(button.type).toBe('button')
    expect(button.props).not.toHaveProperty('onKeyDown')
    expect(button.props).not.toHaveProperty('onKeyUp')
    const { props: attributes } = button
    if (!attributes || typeof attributes !== 'object' || !('onClick' in attributes) || typeof attributes.onClick !== 'function') throw new Error('Missing activation handler')
    attributes.onClick()
    expect(changes).toEqual([!checked])
  }
})

test('MCP and both Google services use the same source, status and trailing action group', () => {
  const html = renderToStaticMarkup(<>
    {(['user', 'project', 'runtime'] as const).map(source => <McpServerRow key={source}
      row={{ source, name: source, enabled: true, saved: source !== 'runtime', live: true, pending: false, connected: true, tools: 1, resources: 0, prompts: 0 }}
      summary="Online" confirming={false} disabled={false} edit={noop} confirm={noop} save={noop} />)}
    <GoogleMcpCatalogView status={{ ok: true, configured: true, gmail: 'connected', calendar: 'disconnected' }}
      busy={false} unavailable="" error="" onAction={noop} onConfigure={noop} />
  </>)
  const rows = html.split('<div class="row settings-action-row">').slice(1)
  expect(rows).toHaveLength(5)
  for (const [index, row] of rows.entries()) {
    const [main, actions] = row.split('<div class="settings-row-actions">')
    expect(main).toMatch(/^<div class="row__main"><div class="row__t">.*class="settings-source">.*class="row__s">/)
    expect(main).not.toContain('<button')
    expect(actions?.startsWith('<button')).toBe(index !== 1 && index !== 2)
  }
  expect(html.match(/class="settings-source">Google</g)).toHaveLength(2)
})

test('Settings search finds live conversation and dictation alongside other controls', () => {
  const queries = {
    voice: ['live voice', 'live conversation', 'speaking voice', 'dictation', 'wake word'],
    general: ['terminal font', 'memory guard', 'auto-compact', 'launch at login'], personalization: ['saved notes', 'import ChatGPT', 'export JSON'],
    permissions: ['approval shortcuts', 'permission mode'], terminals: ['interrupt', 'terminal input'], macos: ['startup reminder', 'screen recording'],
    models: ['access duration', 'Responses API', 'credential source'], intelligence: ['reasoning effort', 'default for new agents'],
    agents: ['copy preset'], channels: ['receive messages', 'Telegram'], mcp: ['Google Calendar', 'Gmail', 'private network', 'streamable HTTP'],
    lsp: ['language id', 'extensions'], hub: ['Cloudflare Worker', 'Tailscale', 'phone label'],
  }
  for (const [page, terms] of Object.entries(queries)) {
    for (const term of terms) expect(matchingSettingsTabs(term).map(tab => tab.id)).toContain(page)
  }
})

test('Settings inputs limit hints to labeled filters, model selection, MCP key names and retained provider fields', async () => {
  for (const panel of ['Overlays', 'VoiceSettings', 'MemoryGuardSetting', 'CompactionSetting', 'PersonalizationPanel', 'PersonalizationImport', 'TerminalsPanel',
    'MacPermissionsPanel', 'RunModeSection', 'RemoteProviders', 'ProviderAccountsCenter', 'AgentIntelligenceCard', 'ChannelsPanel', 'McpEditor', 'GoogleMcpCatalog', 'LspPanel', 'HubPhonePanel']) {
    const source = await Bun.file(new URL(`../src/desktop/renderer/${panel}.tsx`, import.meta.url)).text()
    const all = panel === 'Overlays' ? source.split('export function ModelPicker')[0]! : source
    // The provider profile form, cached-model editor and account center keep the owner's original Models and
    // providers UI; they are pinned to their exact hints below instead of being held to the redesigned-control rule.
    const retainedStart = all.indexOf('export function ProviderForm'), retainedEnd = all.indexOf('const PERMISSION_MODES')
    if (panel === 'Overlays') expect(retainedStart > 0 && retainedEnd > retainedStart).toBe(true)
    const settings = panel === 'Overlays' ? all.slice(0, retainedStart) + all.slice(retainedEnd) : panel === 'ProviderAccountsCenter' ? '' : all
    const allowed = SETTINGS_HINTS[panel] ?? []
    const fields = hintFields(settings)
    expect({ panel, hints: fields.map(match => match[1]) }).toEqual({ panel, hints: allowed.map(field => field.hint) })
    for (const [index, { field, label }] of allowed.entries()) {
      expect(settings).toContain(label)
      expect(fields[index]?.[0]).toContain(field)
    }
    if (panel === 'McpEditor') expect(settings).toContain("const label = local ? 'Environment variable' : 'HTTP header'")
    if (panel === 'Overlays') expect(placeholders(all.slice(retainedStart, retainedEnd))).toEqual(RETAINED_PROVIDER_HINTS)
    if (panel === 'ProviderAccountsCenter') expect(placeholders(all)).toEqual(RETAINED_ACCOUNT_HINTS)
  }
})

// Examples belong on the MCP key name only, never on a secret value. Require visible
// labels or search names independent of the hints, which disappear as users type.
const SETTINGS_HINTS: Record<string, { field: string; label: string; hint: string }[]> = {
  Overlays: [{ field: 'aria-label="Filter settings sections"', label: 'type="search" aria-label="Filter settings sections"', hint: '"Filter"' }],
  PersonalizationPanel: [{ field: 'aria-label="Filter saved notes"', label: 'type="search" aria-label="Filter saved notes"', hint: '"Filter by text, category, scope or source"' }],
  AgentIntelligenceCard: [{
    field: '<ScrollableCombobox id={`tier-models-${id}`}', label: '<label htmlFor={`tier-models-${id}`} className="tiercard__label">Model</label>',
    hint: '"Choose or type a model ID"',
  }],
  McpEditor: [{
    field: '<input id={`mcp-key-${id}`} name="key"', label: '<label htmlFor={`mcp-key-${id}`}>{label} {i + 1}</label>',
    hint: "{local ? 'API_KEY' : 'Authorization'}",
  }],
}

const hintFields = (source: string) =>
  Array.from(source.matchAll(/<(?:input|textarea|ScrollableCombobox)\b(?:(?!\/>|<)[\s\S])*?\bplaceholder\s*=\s*("[^"]*"|'[^']*'|\{[^}]*\})/g))
const placeholders = (source: string) => hintFields(source).map(match => match[1])

/** Exact placeholders of the retained provider form; any change to that UI must be deliberate. */
const RETAINED_PROVIDER_HINTS = [
  '"e.g. openrouter"',
  '"e.g. openai, z-ai, moonshot (optional)"',
  "{editing ? 'leave blank to keep the stored key' : known?.apiKeyEnv ? `leave blank to use $${known.apiKeyEnv}",
  '"Leave blank to use the first model this key offers"',
  '"Filter discovered models…"',
  '{known?.baseUrl ? `Provider default — ${known.baseUrl}',
  "{f.fallback === undefined ? 'Unknown' : String(f.fallback)}",
]

/** Exact placeholders of the retained provider account center. */
const RETAINED_ACCOUNT_HINTS = [
  '"Account label (work, personal…)"',
  '"Gemini API key"',
  '"Model id, e.g. gemini-2.5-flash"',
  '"Account label (work, personal…)"',
]
