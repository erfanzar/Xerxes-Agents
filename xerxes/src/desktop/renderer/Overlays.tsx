// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Overlay surfaces: settings modal, ⌘K command palette, and composer popovers. */

import { createPortal } from 'react-dom'
import { Fragment, createContext, useContext, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type Dispatch, type KeyboardEvent as ReactKeyboardEvent, type MouseEvent as ReactMouseEvent, type ReactElement, type ReactNode, type RefObject, type SetStateAction } from 'react'

import { DEFAULT_FONT_SIZE, DEFAULT_STYLE, FONT_LABELS, FONT_SIZES, STYLE_LABELS, STYLES, loadAppearance, saveAppearance, styleFromSaved, withAppearanceTransition, type StyleChoice } from './appearance.js'
import { chooseStyle } from './appearanceSync.js'
import { BACKDROP_PRESETS, BUNDLED_BACKGROUNDS, DEFAULT_BLUR, DEFAULT_CHAT_OPACITY, DEFAULT_PANEL_OPACITY, applyBackdrop, backdropFromImage, loadBackdrop, saveBackdrop, transparencySupported, type Backdrop } from './backdrop.js'
import { DESKTOP_VERSION } from './buildInfo.js'
import { desktopError } from './desktopRpc.js'
import { handleDialogEscape, useDialogFocus } from './dialogFocus.js'
import { opensFinishedFiles, setOpensFinishedFiles } from './MadeFiles.js'
import { SESSION_DENSITIES, UI_SCALES, applySessionDensity, applyTerminalFont, applyUiScale, loadSessionDensity, loadTerminalFont, loadUiScale, parseTerminalFont, type SessionDensity } from './displayPrefs.js'
import { isVscodeHost } from './host.js'
import { BUILT_IN_PALETTE_NAME, DEFAULT_PALETTE_NAME, PALETTES, loadPalette, paletteVariant, savePalette, type Palette } from './palettes.js'
import { SettingsActionRow, SettingsFold, SettingsRow, SettingsSection, SettingsSwitchRow, readStorage, writeStorage } from './panelPrimitives.js'
import { isMacPlatform } from './runModeView.js'
import { canRemoveProviderProfile, providerRowState, store, type Snapshot } from './store.js'
import { CHAT_GROUPINGS, setChatGrouping, setSidebarViewMode, useThreadInbox, type ChatGrouping, type SidebarViewMode } from './threadInbox.js'
import { AgentIntelligenceCard } from './AgentIntelligenceCard.js'
import { ChannelsCard } from './ChannelsPanel.js'
import { CompactionSetting } from './CompactionSetting.js'
import { useDesktopNavigation } from './DesktopPanels.js'
import { HubPhoneCard } from './HubPhonePanel.js'
import { GoogleMcpCatalog } from './GoogleMcpCatalog.js'
import { Icon, type IconName } from './Icon.js'
import { LspCard } from './LspPanel.js'
import { MacPermissionsCard } from './MacPermissionsPanel.js'
import { McpEditor, McpSaveError, McpServerRow, saveMcpServer } from './McpEditor.js'
import { MemoryGuardSetting } from './MemoryGuardSetting.js'
import { PersonalizationPanel } from './PersonalizationPanel.js'
import { ProviderAccountsCenter, accountKindLabel } from './ProviderAccountsCenter.js'
import { RemoteProviders } from './RemoteProviders.js'
import { useShowsAgentChoices } from './agentChoices.js'
import { modelName } from './modelSources.js'
import { ModelsSettings } from './ModelsSettings.js'
import { RunModeSection } from './RunModeSection.js'
import { ScrollableCombobox } from './ScrollableCombobox.js'
import { T3Icon, type T3IconName } from './T3Icons.js'
import { TerminalsCard } from './TerminalsPanel.js'
import { USAGE_GROUP_LABEL, usageGroupOf, type UsageGroupKind } from './UsagePanel.js'
import { VoiceSettings } from './VoiceSettings.js'
import { ChipChoice, moveCardRadio } from './XChoice.js'
import type { CachedModel, ModelChoice, PermissionMode, ProviderRow, SettingsTab } from './types.js'
import { VSCODE_APPEARANCE_DEFAULTS, normalizeVscodeFontSize, normalizeVscodePalette, normalizeVscodeSessionDensity, normalizeVscodeUiScale, type VscodeUiScale } from '../vscodeAppearanceShared.js'

/** Concise third-party trademark and non-affiliation notice surfaced in Settings. */
export const THIRD_PARTY_TRADEMARK_NOTICE =
  'Xerxes-Agents is an independent, unofficial open-source project and is not affiliated with, endorsed by, or sponsored by Google (Google Antigravity, Gemini), Anthropic (Claude, Claude Code), OpenAI (Codex), or xAI (Grok). All product names, trademarks, and brands are property of their respective owners.'

// ── Shared helpers ──────────────────────────────────────────────────────

const rootAttr = (attr: string, dataKey?: string): string | null =>
  typeof document === 'undefined' ? null : (document.documentElement.getAttribute?.(attr) ?? (dataKey ? document.documentElement.dataset?.[dataKey] ?? null : null))

function useRootObserver(attrs: readonly string[], onChange: () => void, active = true): void {
  const cb = useRef(onChange); cb.current = onChange
  const key = attrs.join(',')
  useEffect(() => {
    if (!active || typeof MutationObserver === 'undefined' || typeof document === 'undefined') return
    const observer = new MutationObserver(() => cb.current())
    observer.observe(document.documentElement, { attributes: true, attributeFilter: key.split(',') })
    return () => observer.disconnect()
  }, [active, key])
}

const ControlRow = ({ id, htmlFor, label, note, className = 'settings-row-control', children }: { id?: string; htmlFor?: string; label: ReactNode; note: ReactNode; className?: string; children: ReactNode }): ReactElement => (
  <div className={`row ${className}`}>
    <div className="row__main"><label {...(id !== undefined ? { id } : {})} {...(htmlFor !== undefined ? { htmlFor } : {})} className="row__t">{label}</label><p className="row__s">{note}</p></div>
    {children}
  </div>
)
const DotRow = ({ dot, title, subtitle }: { dot: string; title: ReactNode; subtitle: ReactNode }): ReactElement => (
  <div className="row"><span className={`dot ${dot}`} /><div className="row__main"><div className="row__t">{title}</div><div className="row__s">{subtitle}</div></div></div>
)
const Switch = ({ checked, label, disabled, onClick }: { checked: boolean; label: string; disabled?: boolean; onClick: () => void }): ReactElement => (
  <button type="button" className={`switch${checked ? ' is-on' : ''}`} role="switch" aria-checked={checked} aria-label={label} {...(disabled !== undefined ? { disabled } : {})} onClick={onClick} />
)
const SectionBlock = ({ id, title, children }: { id: string; title: string; children: ReactNode }): ReactElement => (
  <section className="settings-section-block" aria-labelledby={id}><h3 id={id} className="row__t settings-section">{title}</h3>{children}</section>
)
const AboutRows = (): ReactElement => (
  <div className="rowlist settings-group">
    <SettingsRow title="Xerxes Agents" subtitle={`Version ${DESKTOP_VERSION} · Open-source under Apache License 2.0`} />
    <SettingsRow title="Third-party trademarks" subtitle={THIRD_PARTY_TRADEMARK_NOTICE} />
  </div>
)
const PickerKeyHints = (): ReactElement => <span className="keyhints"><span><kbd>↑↓</kbd> select</span><span><kbd>⏎</kbd> use</span><span><kbd>Esc</kbd> close</span></span>
const ChoiceRowBody = ({ name, desc, current }: { name: string; desc?: string; current: boolean }): ReactElement => (
  <><span className={`dot ${current ? 'dot--live' : 'dot--idle'}`} /><span className="mrow__name">{name}</span><span className="mrow__tags">{desc ? <span className="mrow__desc">{desc}</span> : null}{current ? <span className="tag tag--fast"><Icon name="check" size={11} /> current</span> : null}</span></>
)
function handleListKey(e: ReactKeyboardEvent, count: number, setCursor: Dispatch<SetStateAction<number>>, onEnter: () => void, onEscape: () => void): void {
  if (e.nativeEvent.isComposing || e.defaultPrevented) return
  if (e.key === 'ArrowDown') { e.preventDefault(); setCursor(v => Math.min(v + 1, Math.max(count - 1, 0))) }
  else if (e.key === 'ArrowUp') { e.preventDefault(); setCursor(v => Math.max(v - 1, 0)) }
  else if (e.key === 'Enter') { if (e.target instanceof HTMLButtonElement) return; e.preventDefault(); onEnter() }
  else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); onEscape() }
}

// ── Settings modal ──────────────────────────────────────────────────────

type SettingsGroup = 'App' | 'Advanced'

const SETTINGS_TABS: ReadonlyArray<{ id: SettingsTab; label: string; icon: T3IconName; group: SettingsGroup }> = (
  [
    ['general', 'General', 'sliders', 'App'], ['models', 'Models', 'sparkles', 'App'],
    ['permissions', 'Permissions', 'shieldCheck', 'App'], ['mcp', 'Connections', 'server', 'App'],
    ['voice', 'Voice', 'mic', 'App'], ['personalization', 'Personalization', 'pin', 'App'],
    ['intelligence', 'Agent intelligence', 'workflow', 'Advanced'], ['agents', 'Agent presets', 'bot', 'Advanced'],
    ['channels', 'Channels', 'messagesSquare', 'Advanced'], ['hub', 'Hub & phone', 'globe', 'Advanced'], ['terminals', 'Terminals', 'terminalSquare', 'Advanced'],
    ['lsp', 'Language servers', 'codeEditor', 'Advanced'], ['macos', 'macOS permissions', 'monitor', 'Advanced'],
  ] as const
).map(([id, label, icon, group]) => ({ id, label, icon, group }))

const SETTINGS_TERMS: Record<SettingsTab, string> = {
  personalization: 'personal memory memories profile preferences background experience workflow communication recall saved remember forget corrections suggest new suggestions learning notes project global import export json chatgpt user.md claude code codex scan review add edit replace accept dismiss category scope sources filter refresh download used recently chat search this mac paste answer copy prompt preview',
  general: 'appearance theme dark light system style vibes neo palette color colour interface text size zoom ui scale background image blur opacity sidebar layout inbox projects session list density compact comfortable terminal font glyph notifications sound alerts send test launch at login startup stream thinking reasoning plan this task behavior safety memory guard limit command gb auto-compact compaction threshold context tokens setup checklist workspace daemon reconnect creator presets display about version license trademark legal affiliation disclaimer',
  permissions: 'approval shortcuts ask allow once session safety sandbox tools policy access permission mode accept all auto manual plan first read-only deny required confirmation',
  terminals: 'shell profile font session commands running output inspect retained history refresh interrupt stop process send input terminal id exit code hide ctrl+c kill details pid',
  voice: 'start live conversation call speaking speech dictation transcription language provider microphone input shortcut dictionary apple parakeet offline local model download fillers female male speaker voices background wake artemis xerxes hey hands-free corrections words spelling',
  macos: 'microphone recording dictation accessibility automation privacy screen full disk access app management system settings startup reminder remind request open refresh re-check relaunch restart',
  models: 'api key base url endpoint responses customized input context maximum output tokens limits login sign in account provider discovery discovered fetch models profile add edit remove activate current model new tasks private hybrid cloud local download start worker lead remote forwarding relay via mac ssh claude codex gemini antigravity share local providers access duration primary profile subscription length cap revoke sync all credential source google cloud adc model id label restart',
  intelligence: 'reasoning effort thinking tiers memory context compaction default for new agents light balanced smart provider profile model id workflow steps task own reset clear save revert',
  agents: 'preset instructions copy default use here built-in custom project creator mode draft create duplicate identifier display name system prompt subagents tools composition view edit delete open folder',
  channels: 'telegram discord slack whatsapp email signal messaging gateways adapter enable disable connect refresh credentials receive send messages through',
  mcp: 'model context protocol tools google gmail calendar mail events sign in sign out oauth client id secret scopes connections status reconnect refresh add edit remove enable disable user project runtime transport local command arguments executable stdio streamable http sse url headers environment variables allow private network access timeout server name configuration save',
  lsp: 'lsp diagnostics code completion navigation server name enabled add edit remove release host refresh command arguments environment variables language id extensions timeout executable json save stop reload',
  hub: 'mobile pair pairing phone label qr devices connection connect disconnect local remote ssh hosts port server password keys linked projects unlink start stop setup public url browser copy revoke remove refresh forget address tailscale serve e2ee cloudflare worker relay encryption network access rotate sync transport location computer web app',
}
const SETTINGS_NAV_GROUPS: ReadonlyArray<SettingsGroup> = ['App', 'Advanced']
const VSCODE_SECTIONS: ReadonlyArray<{ id: SettingsTab; label: string }> = [
  { id: 'general', label: 'Appearance' }, { id: 'models', label: 'Models' }, { id: 'intelligence', label: 'Intelligence' }, { id: 'permissions', label: 'Permissions' },
]

export function matchingSettingsTabs(query: string): typeof SETTINGS_TABS {
  const words = query.toLowerCase().trim().split(/\s+/)
  return SETTINGS_TABS.filter(tab => words.every(w => `${tab.label} ${tab.group} ${SETTINGS_TERMS[tab.id]}`.toLowerCase().includes(w)))
}

/** Key handler for SettingsModal: closes on Escape or ⌘,/Ctrl+, when Settings is the top modal. */
export function handleSettingsModalKey(
  event: Pick<KeyboardEvent, 'key' | 'metaKey' | 'ctrlKey' | 'altKey' | 'shiftKey' | 'defaultPrevented' | 'preventDefault' | 'stopPropagation' | 'stopImmediatePropagation'>,
  close: () => void,
  options: { readonly isTopDialog: boolean; readonly ownsFocus: boolean },
): boolean {
  if (event.defaultPrevented) return false
  if (options.isTopDialog && (event.metaKey || event.ctrlKey) && !event.altKey && !event.shiftKey && event.key === ',') {
    event.preventDefault(); event.stopPropagation(); event.stopImmediatePropagation(); close(); return true
  }
  if (event.key === 'Escape' && options.ownsFocus) { handleDialogEscape(event, close, true); return true }
  return false
}

export function SettingsModal({ snap }: { snap: Snapshot }): ReactElement | null {
  const ref = useRef<HTMLDivElement>(null), mainRef = useRef<HTMLDivElement>(null), searchInputRef = useRef<HTMLInputElement>(null)
  const filterHintId = useId()
  useDialogFocus(ref, snap.settingsOpen)
  const [tabFilter, setTabFilter] = useState(''), [advancedOpen, setAdvancedOpen] = useState(false)
  const [scrolledSection, setScrolledSection] = useState<SettingsTab | null>(null)
  const vscode = isVscodeHost()

  useEffect(() => { if (!snap.settingsOpen) setTabFilter(''); if (!snap.settingsOpen) setScrolledSection(null) }, [snap.settingsOpen])
  useEffect(() => { setScrolledSection(null) }, [snap.settingsTab])
  useEffect(() => {
    if (!snap.settingsOpen || typeof document === 'undefined') return
    const onKey = (event: KeyboardEvent): void => {
      if (event.defaultPrevented || event.isComposing || !ref.current) return
      const dialogs = document.querySelectorAll<HTMLElement>('[role="dialog"][aria-modal="true"]')
      const isTopDialog = dialogs.length === 0 || dialogs[dialogs.length - 1] === ref.current
      const active = document.activeElement
      const ownsFocus = isTopDialog && (ref.current.contains(active) || active === document.body || active === null)
      if (isTopDialog && !vscode) {
        if (event.key === 'Escape' && active === searchInputRef.current && searchInputRef.current?.value) { event.preventDefault(); event.stopImmediatePropagation(); setTabFilter(''); return }
        const isCmdF = (event.metaKey || event.ctrlKey) && !event.altKey && !event.shiftKey && event.key.toLowerCase() === 'f'
        const target = event.target instanceof HTMLElement ? event.target : null
        const inEditable = target !== null && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' || target.isContentEditable)
        if (isCmdF || (event.key === '/' && !event.metaKey && !event.ctrlKey && !event.altKey && !inEditable)) { event.preventDefault(); searchInputRef.current?.focus(); searchInputRef.current?.select(); return }
      }
      handleSettingsModalKey(event, () => store.closeSettings(), { isTopDialog, ownsFocus })
    }
    document.addEventListener('keydown', onKey, true)
    return () => document.removeEventListener('keydown', onKey, true)
  }, [snap.settingsOpen, vscode])

  useEffect(() => {
    if (!snap.settingsOpen || !mainRef.current) return
    const target = vscode ? mainRef.current.querySelector<HTMLElement>(`[data-settings-section="${snap.settingsTab}"]`) : null
    if (target) target.scrollIntoView?.({ block: 'start' }); else mainRef.current.scrollTo?.({ top: 0 })
  }, [snap.settingsOpen, snap.settingsTab, vscode])

  if (!snap.settingsOpen) return null
  const closeOnBackdrop = (event: ReactMouseEvent<HTMLDivElement>): void => { if (event.target === event.currentTarget) store.closeSettings() }
  const activeTab: SettingsTab = vscode
    ? (scrolledSection ?? (VSCODE_SECTIONS.some(s => s.id === snap.settingsTab) ? snap.settingsTab : 'general'))
    : (SETTINGS_TABS.some(t => t.id === snap.settingsTab) ? snap.settingsTab : 'general')

  const jumpTo = (id: SettingsTab): void => {
    setScrolledSection(id); store.setSettingsTab(id)
    mainRef.current?.querySelector<HTMLElement>(`[data-settings-section="${id}"]`)?.scrollIntoView?.({ block: 'start' })
  }
  const handleScroll = (): void => {
    const container = mainRef.current
    if (!container) return
    const top = container.getBoundingClientRect().top
    let current: SettingsTab = 'general'
    for (const s of VSCODE_SECTIONS) { const el = container.querySelector<HTMLElement>(`[data-settings-section="${s.id}"]`); if (el && el.getBoundingClientRect().top - top <= 48) current = s.id }
    setScrolledSection(prev => (prev === current ? prev : current))
  }

  const activeTabMeta = SETTINGS_TABS.find(t => t.id === activeTab) ?? SETTINGS_TABS[0]!
  const filteredTabs = matchingSettingsTabs(tabFilter)
  const clearFilter = (): void => { setTabFilter(''); searchInputRef.current?.focus() }
  const tabPages: Record<SettingsTab, () => ReactElement> = {
    personalization: () => <PersonalizationPanel snap={snap} />,
    general: () => <GeneralCard snap={snap} />, models: () => <ModelsPage snap={snap} />, intelligence: () => <AgentIntelligenceCard snap={snap} />,
    agents: () => <AgentPresetsCard snap={snap} />, permissions: () => <PermissionsCard snap={snap} />, channels: () => <ChannelsCard snap={snap} />,
    mcp: () => <McpCard key={JSON.stringify([snap.connection, snap.storageScope, snap.sessionKey, snap.currentId, snap.cwd, snap.sessionOpenRevision, snap.acpBinding?.agent_id])} snap={snap} />, terminals: () => <TerminalsCard snap={snap} settings />, lsp: () => <LspCard snap={snap} />,
    hub: () => <HubPhoneCard />, voice: () => <VoiceSettings />, macos: () => <MacPermissionsCard />,
  }

  return (
    <div className="backdrop" onMouseDown={closeOnBackdrop}>
      <div className={vscode ? 'modal modal--single' : 'modal'} ref={ref} role="dialog" aria-modal="true" aria-label="Settings" data-active-tab={activeTab}>
        {vscode ? <>
          <header className="modal__head">
            <span className="xv-settings-head__title">Settings</span>
            <button type="button" className="settings-topbar__close" aria-label="Close settings" onClick={() => store.closeSettings()}><T3Icon name="close" size={14} /></button>
          </header>
          <nav className="xv-settings-jump" aria-label="Jump to settings section">
            {VSCODE_SECTIONS.map(s => <button key={s.id} type="button" className={`xv-settings-jump__pill${activeTab === s.id ? ' is-on' : ''}`} aria-current={activeTab === s.id ? 'location' : undefined} onClick={() => jumpTo(s.id)}>{s.label}</button>)}
          </nav>
          <div className="modal__main" ref={mainRef} onScroll={handleScroll}>
            <div className="xv-settings-body">
              <section className="xv-settings-section" data-settings-section="general"><h2 className="modal__title">Appearance</h2><AppearanceFields vscode /></section>
              <section className="xv-settings-section" data-settings-section="models"><ModelsCard snap={snap} /></section>
              <section className="xv-settings-section" data-settings-section="intelligence"><AgentIntelligenceCard snap={snap} /></section>
              <section className="xv-settings-section" data-settings-section="permissions"><PermissionsCard snap={snap} /></section>
              <section className="xv-settings-section" aria-labelledby="vscode-about-heading"><h2 id="vscode-about-heading" className="modal__title">About</h2><AboutRows /></section>
            </div>
          </div>
        </> : <>
          <nav className="modal__side" aria-label="Settings sections">
            <div className="settings-side__top">
              <div className="settings-search">
                <T3Icon name="search" size={14} />
                <input ref={searchInputRef} type="search" aria-label="Filter settings sections" aria-describedby={filterHintId} placeholder="Filter" value={tabFilter} onChange={e => setTabFilter(e.target.value)}
                  onKeyDown={e => {
                    if (e.nativeEvent.isComposing || !filteredTabs.length) return
                    if (e.key === 'Enter' && tabFilter.trim()) { e.preventDefault(); store.setSettingsTab(filteredTabs[0]!.id); mainRef.current?.focus({ preventScroll: true }) }
                    else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); const tabs = ref.current?.querySelectorAll<HTMLButtonElement>('.settings-nav-groups .mtab'); tabs?.[e.key === 'ArrowUp' ? tabs.length - 1 : 0]?.focus() }
                  }} />
                {tabFilter ? <button type="button" className="settings-search__clear" aria-label="Clear section filter" onClick={clearFilter}><T3Icon name="close" size={12} /></button> : <kbd className="settings-search__kbd" aria-hidden="true">/</kbd>}
              </div>
              <p className="settings-search__hint" id={filterHintId}>Search by topic, section or group</p>
            </div>
            <div className="settings-nav-groups">
              <span className="sr-only" role="status">{tabFilter.trim() ? `${filteredTabs.length} matching sections` : ''}</span>
              {filteredTabs.length === 0 && (
                <div className="settings-nav-recovery"><p className="settings-nav-empty">No matching sections</p><button type="button" className="btn settings-nav-recovery__clear" onClick={clearFilter}>Show all sections</button></div>
              )}
              {SETTINGS_NAV_GROUPS.map(group => {
                const tabs = filteredTabs.filter(t => t.group === group), folds = group === 'Advanced'
                // Open while it holds the page on screen or something the filter found.
                const open = !folds || advancedOpen || Boolean(tabFilter.trim()) || activeTabMeta.group === 'Advanced'
                return tabs.length ? (
                  <div key={group} className="settings-nav-group" role="group" aria-label={group}>
                    {folds && <button type="button" className="settings-nav-group__title settings-nav-group__fold" aria-expanded={open} onClick={() => setAdvancedOpen(v => !v)}>{group}<Icon name={open ? 'caretDown' : 'chevron'} size={10} /></button>}
                    <div className="settings-nav-group__list" hidden={!open}>
                      {tabs.map(tab => (
                        <button key={tab.id} type="button" data-artemis-guide={tab.id} aria-current={activeTab === tab.id ? 'page' : undefined} className={`mtab${activeTab === tab.id ? ' is-on' : ''}`} onClick={() => store.setSettingsTab(tab.id)}>
                          <span className="mtab__icon" aria-hidden="true"><T3Icon name={tab.icon} size={15} /></span><span className="mtab__label">{tab.label}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                ) : null
              })}
            </div>
            <div className="modal__sidefoot">
              <span className={`appr-policy${snap.connection === 'online' ? ' is-online' : ''}`}><span className="appr-policy__dot" aria-hidden="true" />{snap.connection === 'online' ? 'Connected' : 'Reconnecting…'}</span>
            </div>
          </nav>
          <div className="modal__main" ref={mainRef} role="region" aria-label={activeTabMeta.label} tabIndex={-1}>
            <header className="settings-topbar">
              <nav className="settings-topbar__crumb" aria-label="Settings breadcrumb">
                <span className="settings-topbar__root">Settings</span><span className="settings-topbar__sep" aria-hidden="true">/</span>
                <span className="settings-topbar__group">{activeTabMeta.group}</span><span className="settings-topbar__sep" aria-hidden="true">/</span>
                <span className="settings-topbar__current" aria-current="page">{activeTabMeta.label}</span>
              </nav>
              <button type="button" className="settings-topbar__close" aria-label="Close settings dialog" onClick={() => store.closeSettings()}><T3Icon name="close" size={15} /></button>
            </header>
            <div className="settings-page-body">{tabPages[activeTab]()}</div>
          </div>
        </>}
      </div>
    </div>
  )
}

// ── Theme, switches & appearance ────────────────────────────────────────

function resolveVscodeActivePalette(root: HTMLElement): Palette | undefined {
  const name = normalizeVscodePalette(root.getAttribute?.('data-palette-choice') ?? root.getAttribute?.('data-palette'))
  return !name || name === BUILT_IN_PALETTE_NAME ? undefined : PALETTES.find(e => e.name === name)
}

function applyThemeAttrs(root: HTMLElement, normalized: string, systemLight: boolean): void {
  if (normalized === 'system') { root.removeAttribute?.('data-user-theme'); root.setAttribute?.('data-theme', systemLight ? 'light' : 'dark') }
  else { root.setAttribute?.('data-user-theme', normalized); root.setAttribute?.('data-theme', normalized) }
}

function useThemeChoice(): [string, (next: string) => void] {
  const vscode = isVscodeHost()
  const readChoice = (): string => {
    const explicit = rootAttr('data-user-theme')
    if (explicit === 'dark' || explicit === 'light') return explicit
    if (vscode) { const s = rootAttr('data-theme-choice', 'themeChoice'); if (s === 'dark' || s === 'light') return s }
    return 'system'
  }
  const [choice, setChoice] = useState(readChoice)
  useRootObserver(['data-user-theme', 'data-theme-choice'], () => setChoice(readChoice()))
  const set = (next: string): void => {
    if (typeof document === 'undefined') return
    const normalized = next === 'dark' || next === 'light' ? next : 'system', root = document.documentElement
    if (vscode) {
      root.setAttribute?.('data-theme-choice', normalized)
      const c = document.body?.classList
      applyThemeAttrs(root, normalized, Boolean(c?.contains('vscode-light') || c?.contains('vscode-high-contrast-light')))
      applyBackdrop({ kind: 'none' }, root, resolveVscodeActivePalette(root))
      void window.xerxes?.setAppearance?.({ theme: normalized }); setChoice(normalized); return
    }
    withAppearanceTransition(() => {
      if ((root.hasAttribute('data-backdrop') || root.hasAttribute('data-backdrop-colors')) && !loadPalette()) { applyBackdrop({ kind: 'none' }); saveBackdrop({ kind: 'none' }) }
      applyThemeAttrs(root, normalized, window.matchMedia('(prefers-color-scheme: light)').matches)
      applyBackdrop(loadBackdrop()); saveAppearance({ theme: normalized }); setChoice(normalized)
    })
  }
  return [choice, set]
}

const NOTIFICATIONS_KEY = 'xerxes.notifications'
type NotifyOsStatus = { permission: string; alertStyle?: string; message?: string }
const pickOsStatus = (os: NotifyOsStatus | undefined): NotifyOsStatus | null =>
  os ? { permission: os.permission, ...(os.alertStyle ? { alertStyle: os.alertStyle } : {}), ...(os.message ? { message: os.message } : {}) } : null

function useNativeSwitches() {
  const [notifications, setNotifications] = useState(() => readStorage(NOTIFICATIONS_KEY, '1') !== '0')
  const [loginItem, setLoginItem] = useState<boolean | null>(null)
  const [notifyOsStatus, setNotifyOsStatus] = useState<NotifyOsStatus | null>(null)
  const [notifyTestNote, setNotifyTestNote] = useState('')
  const refreshOs = (): void => { if (typeof window !== 'undefined') void window.xerxes?.getNotificationStatus?.().then(s => setNotifyOsStatus(pickOsStatus(s?.os))).catch(() => {}) }
  useEffect(() => {
    if (typeof window === 'undefined') return
    void window.xerxes?.setNotifications?.(notifications)
    void window.xerxes?.getLoginItem?.().then(setLoginItem).catch(() => setLoginItem(null))
    refreshOs(); window.addEventListener('focus', refreshOs)
    return () => window.removeEventListener('focus', refreshOs)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  const toggleNotifications = (): void => {
    const next = !notifications; setNotifications(next); setNotifyTestNote(''); writeStorage(NOTIFICATIONS_KEY, next ? '1' : '0')
    if (typeof window !== 'undefined') void window.xerxes?.setNotifications?.(next)
  }
  const toggleLoginItem = (): void => { if (typeof window !== 'undefined') void window.xerxes?.setLoginItem?.(!loginItem).then(setLoginItem).catch(() => setLoginItem(null)) }
  const runNotificationTest = (): void => {
    if (typeof window === 'undefined') return
    setNotifyTestNote(isMacPlatform() ? 'Checking Notification Center…' : 'Sending…')
    void Promise.all([window.xerxes?.testNotification?.(), window.xerxes?.getNotificationStatus?.()]).then(([sent, status]) => {
      const os = status?.os; if (os) setNotifyOsStatus(pickOsStatus(os))
      setNotifyTestNote(os?.permission === 'disabled' || os?.permission === 'none_style'
        ? (os.message ?? 'Blocked by macOS System Settings — click System Settings to enable Banners for Xerxes Agents.')
        : isMacPlatform()
          ? sent ? 'Confirmed in Notification Center. If you missed the banner, check Focus and the Desktop alert setting.' : 'Could not confirm the test alert in Notification Center. Check Xerxes Agents in System Settings.'
          : sent ? 'System notification sent.' : 'Could not confirm delivery. Check notification settings for Xerxes Agents.')
    }).catch(() => setNotifyTestNote('Could not send test notification.'))
  }
  return { notifications, loginItem, notifyOsStatus, notifyTestNote, toggleNotifications, toggleLoginItem, runNotificationTest }
}

function McpCard({ snap }: { snap: Snapshot }): ReactElement {
  const agents = useShowsAgentChoices(), available = snap.connection === 'online'
  const [busy, setBusy] = useState<'status' | 'reload' | 'save' | null>(available ? 'status' : null), [error, setError] = useState('')
  const [editing, setEditing] = useState<string | null>(null), [notice, setNotice] = useState('')
  const [confirming, setConfirming] = useState<string | null>(null)
  const refresh = async (reload = false): Promise<void> => {
    setBusy(reload ? 'reload' : 'status'); setError('')
    try { if (reload) await store.reloadMcp(); else await store.refreshMcpStatus() }
    catch (err) { setError(desktopError(err)) } finally { setBusy(null) }
  }
  useEffect(() => { if (available) void refresh() }, [])
  const config = available ? snap.mcpConfig : undefined, rows = config?.rows ?? []
  const legacyRows = available && !config ? Object.entries(snap.mcpStatus) : []
  const disabled = busy !== null || !available || editing !== null || !!confirming
  const mutationsDisabled = disabled || !!error || !config?.hasManager || !config.revision
  const saved = (message: string) => { setEditing(null); setNotice(message); void refresh() }
  const change = async (row: typeof rows[number], action: 'toggle' | 'remove') => {
    if (!config?.revision || busy || error || (action === 'remove' && confirming !== row.name)) return
    setBusy('save'); setNotice(''); setConfirming(null)
    try {
      saved(await saveMcpServer(window.xerxes, snap.sessionKey, {
        name: row.name, revision: config.revision, ...(action === 'remove' ? { remove: true } : { changes: { enabled: !row.enabled } }),
      }))
    } catch (err) {
      setBusy(null); setError(err instanceof McpSaveError ? err.message + ' Refresh status before editing.' : 'Refresh server status before trying again.')
    }
  }
  const connectionText = (s: (typeof rows)[number] | Snapshot['mcpStatus'][string]): string => s.connected
    ? `connected · ${s.tools} tools · ${s.resources} resources · ${s.prompts} prompts` : 'not connected'
  return (
    <>
      <h2 className="modal__title">Connections</h2>
      <p className="modal__sub">Give Xerxes access to your mail, calendar and other apps, or add tools through an MCP server. Changes apply from your next message.{agents ? ' For Claude Code, Codex or another external agent, start a new chat with that agent.' : ''}</p>
      <GoogleMcpCatalog snap={snap} />
      <SettingsSection title="Other apps and tools" description="Each one connects through an MCP server.">
      {!available && <p role="status">Connect to the workspace daemon to manage MCP servers.</p>}
      {notice && <p role="status">{notice}</p>}
      {error && <p className="studio-error" role="alert">{error}</p>}
      {busy && <p role="status">{busy === 'save' ? 'Saving settings…' : busy === 'reload' ? 'Reconnecting servers…' : 'Checking server status…'}</p>}
      {config === null && <p role="status">This daemon only reports runtime status. Update the daemon to read saved MCP settings or reconnect from this panel.</p>}
      {config && !config.revision && !config.legacy && !config.reloadBlocked && !config.warnings.length && <p role="status">This daemon reports read-only settings. Restart the workspace runtime with the updated version to manage servers.</p>}
      {config?.legacy && <p role="status">Saved settings are read-only on this daemon version. Update the daemon to apply changes or reconnect from this panel.</p>}
      {config?.warnings.map((warning, index) => <p key={index} className="studio-error" role="alert">{warning}</p>)}
      {config?.reloadBlocked && !config.legacy && !config.warnings.length && <p role="status">Reconnect is unavailable in this session. Check the settings on the daemon host, then refresh.</p>}
      <div className="rowlist">
        {rows.map(s => (
          <McpServerRow key={s.name} row={s} disabled={mutationsDisabled} confirming={confirming === s.name}
            edit={() => { setNotice(''); setEditing(s.name) }} confirm={show => { setNotice(''); setConfirming(show ? s.name : null) }}
            save={action => void change(s, action)} summary={
            `${s.saved ? (s.enabled ? 'Saved · enabled' : 'Saved · disabled') : config?.warnings.length ? 'Not confirmed in saved settings' : 'Not in saved settings'} · ${connectionText(s)}${s.pending ? ' · Reconnect to apply saved changes' : ''}`
          } />
        ))}
        {legacyRows.map(([name, s]) => (
          <SettingsActionRow key={name} title={name} source="Runtime" status={'Read-only · ' + connectionText(s)} />
        ))}
        {!!config?.path && !rows.length && !config.reloadBlocked && !config.warnings.length && !busy && !error && <SettingsRow title="None added yet" />}
      </div>
      <div className="settings-actions">
        <button type="button" className="btn btn--ghost" disabled={disabled} onClick={() => { void refresh() }}>Refresh status</button>
        <button type="button" className="btn btn--ghost" disabled={disabled || !!error || !config?.hasManager || config.reloadBlocked} onClick={() => { void refresh(true) }}>{busy === 'reload' ? 'Reconnecting servers…' : 'Reconnect all servers'}</button>
        {editing === null && <button type="button" className="btn btn--solid" disabled={mutationsDisabled || !config?.path} onClick={() => { setNotice(''); setEditing('') }}>Add server</button>}
      </div>
      {editing !== null && <McpEditor sessionKey={snap.sessionKey} active={rows.map(row => row.name)} {...(editing ? { editName: editing } : {})} cancel={() => setEditing(null)} saved={saved} />}
      {config?.path && <p className="modal__sub settings-footnote">Settings file: <code>{config.path}</code>. Refresh reads saved settings without connecting.{!config.legacy && ' Reconnect applies saved changes.'}</p>}
      </SettingsSection>
    </>
  )
}

const BackdropCard = ({ label, description, paint, on, onPick, tabStop = on }: { tabStop?: boolean; label: string; description: string; paint: string | undefined; on: boolean; onPick: () => void }): ReactElement => (
  <button type="button" role="radio" aria-checked={on} tabIndex={tabStop ? 0 : -1} className={`palette-card backdrop-card${on ? ' is-on' : ''}`} onClick={onPick}>
    <span className={`backdrop-preview${paint === undefined ? ' backdrop-preview--none' : paint === 'transparent' ? ' backdrop-preview--transparent' : ''}`} style={paint && paint !== 'transparent' ? { background: paint } : undefined} aria-hidden>
      <span className="backdrop-preview__side" /><span className="backdrop-preview__main"><span className="palette-preview__bar" /><span className="palette-preview__bar palette-preview__bar--muted" /></span>
    </span>
    <span className="palette-card__label">{label}</span><span className="palette-card__desc">{description}</span>
  </button>
)

function useNeoStyle(): boolean {
  const read = (): boolean => rootAttr('data-style', 'style') === 'neo'
  const [neo, setNeo] = useState(read)
  useRootObserver(['data-style'], () => setNeo(read()))
  return neo
}

function BackdropField(): ReactElement {
  const [current, setCurrent] = useState<Backdrop>(() => typeof document === 'undefined' ? { kind: 'none' } : loadBackdrop())
  const [error, setError] = useState('')
  const [custom, setCustom] = useState(() => current.kind === 'gradient' ? { from: current.from, to: current.to } : { from: '#1b2a6b', to: '#1e3a5f' })
  const fileInput = useRef<HTMLInputElement>(null)
  const choose = (picked: Backdrop): void => {
    const levels = current.kind === 'none' ? {} : { ...(current.chat === undefined ? {} : { chat: current.chat }), ...(current.panels === undefined ? {} : { panels: current.panels }), ...(current.blur === undefined ? {} : { blur: current.blur }) }
    const next: Backdrop = picked.kind === 'none' ? picked : { ...levels, ...picked }
    applyBackdrop(next); setCurrent(next)
    setError(saveBackdrop(next) ? '' : 'That image is too large to keep; it applies to this window only.')
  }
  const tune = (levels: { chat?: number; panels?: number; blur?: number }): void => { if (current.kind !== 'none') choose({ ...current, ...levels }) }
  const same = (b: Backdrop): boolean => current.kind === 'gradient' && b.kind === 'gradient' && current.from === b.from && current.to === b.to && current.angle === b.angle
  const transparent = transparencySupported()
  const hasCard = (current.kind === 'transparent' && transparent) || (current.kind === 'image' && (current.src.startsWith('data:') || BUNDLED_BACKGROUNDS.some(a => a.backdrop.src === current.src))) || BACKDROP_PRESETS.some(p => same(p.backdrop))
  const pickImage = async (file: File | undefined): Promise<void> => { if (file) try { choose(await backdropFromImage(file)) } catch (err) { setError(err instanceof Error ? err.message : String(err)) } }
  return (
    <div className="field backdrop-field">
      <label id="backdrop-label">Background</label>
      <div className="palette-grid backdrop-grid" role="radiogroup" aria-labelledby="backdrop-label" onKeyDown={moveCardRadio}>
        <BackdropCard tabStop={!hasCard} label="None" description="The style's own solid surfaces" paint={undefined} on={current.kind === 'none'} onPick={() => choose({ kind: 'none' })} />
        {transparent && <BackdropCard label="Transparent" description="Your desktop, blurred through the window" paint="transparent" on={current.kind === 'transparent'} onPick={() => choose({ kind: 'transparent' })} />}
        {BUNDLED_BACKGROUNDS.map(art => <BackdropCard key={art.name} label={art.name} description="Artwork" paint={`center / cover no-repeat url("${art.backdrop.src}")`} on={current.kind === 'image' && current.src === art.backdrop.src} onPick={() => choose(art.backdrop)} />)}
        {BACKDROP_PRESETS.map(p => <BackdropCard key={p.name} label={p.name} description="Gradient" paint={p.backdrop.kind === 'gradient' ? `linear-gradient(${p.backdrop.angle}deg, ${p.backdrop.from}, ${p.backdrop.to})` : undefined} on={same(p.backdrop)} onPick={() => choose(p.backdrop)} />)}
        {current.kind === 'image' && current.src.startsWith('data:') && <BackdropCard label="Your image" description="Uploaded picture" paint={`center / cover no-repeat url("${current.src}")`} on onPick={() => undefined} />}
      </div>
      <input ref={fileInput} type="file" accept="image/png,image/jpeg,image/webp" hidden onChange={e => { void pickImage(e.currentTarget.files?.[0]); e.currentTarget.value = '' }} />
      <div className="backdrop-custom">
        <button type="button" className="btn" onClick={() => fileInput.current?.click()}><Icon name="plus" size={13} /> Upload image…</button>
        <span>Custom gradient</span>
        {([['from', 'Start', 'Gradient start'], ['to', 'End', 'Gradient end']] as const).map(([key, caption, aria]) => (
          <label key={key} className="backdrop-custom__swatch"><span>{caption}</span><input type="color" aria-label={aria} value={custom[key]} onChange={e => setCustom(v => ({ ...v, [key]: e.target.value }))} /></label>
        ))}
        <button type="button" className="btn" onClick={() => choose({ kind: 'gradient', from: custom.from, to: custom.to, angle: 150 })}>Apply gradient</button>
      </div>
      {current.kind !== 'none' && <div className="backdrop-levels">
        {([['chat', 'Conversation', DEFAULT_CHAT_OPACITY], ['panels', 'Side panels', DEFAULT_PANEL_OPACITY]] as const).map(([key, label, fallback]) => {
          const val = current[key] ?? fallback
          return <Fragment key={key}><label htmlFor={`backdrop-${key}`}>{label}</label><input id={`backdrop-${key}`} type="range" min={0} max={100} value={val} aria-valuetext={`${val}% solid`} onChange={e => tune({ [key]: Number(e.target.value) })} /><output htmlFor={`backdrop-${key}`}>{val}%</output></Fragment>
        })}
        {current.kind === 'transparent' ? <>
          <label id="backdrop-system-blur">Blur</label>
          <ChipChoice variant="segments" label="Blur" ariaLabelledBy="backdrop-system-blur" value={current.systemBlur === false ? 'clear' : 'system'}
            options={[{ value: 'system', label: 'System blur' }, { value: 'clear', label: 'Clear glass' }]} onChange={v => choose({ ...current, systemBlur: v === 'system' })} /><span />
        </> : <>
          <label htmlFor="backdrop-blur">Blur</label>
          <input id="backdrop-blur" type="range" min={0} max={100} value={current.blur ?? DEFAULT_BLUR} aria-valuetext={`${current.blur ?? DEFAULT_BLUR}% blur`} onChange={e => tune({ blur: Number(e.target.value) })} />
          <output htmlFor="backdrop-blur">{current.blur ?? DEFAULT_BLUR}%</output>
        </>}
      </div>}
      {current.kind !== 'none' && <p className="backdrop-note">{current.kind === 'transparent'
        ? 'How solid each surface is over your desktop. 0% leaves only the system blur. Light or dark follows the Theme setting.'
        : 'How solid each surface is, and how blurred the picture under them is. 0% on all three shows the background as-is. Light or dark and the accent follow the background.'}</p>}
      {error && <p className="backdrop-note backdrop-note--error" role="alert">{error}</p>}
    </div>
  )
}

const THEME_OPTIONS = [{ value: 'system', label: 'System' }, { value: 'dark', label: 'Dark' }, { value: 'light', label: 'Light' }] as const
const FONT_OPTIONS = FONT_SIZES.map(value => ({ value, label: FONT_LABELS[value], hint: value + 'px' }))
const STYLE_NOTES: Record<StyleChoice, string> = { vibes: 'Rounded controls and fine dividers', neo: 'Monospace text and square corners' }
const COLLAPSED_PALETTE_COUNT = 6

function StyleField(): ReactElement {
  const vscode = isVscodeHost()
  const read = (): StyleChoice => typeof document === 'undefined' ? DEFAULT_STYLE : vscode ? (styleFromSaved(document.documentElement.dataset?.styleChoice) ?? DEFAULT_STYLE) : loadAppearance().style
  const [style, setStyle] = useState<StyleChoice>(read)
  useRootObserver(['data-style', 'data-style-choice'], () => setStyle(read()))
  return (
    <ControlRow id="style-label" label="Style" className="settings-row-control style-field" note={vscode
      ? `${STYLE_NOTES[style]}. Saved as Xerxes: Style in VS Code settings; high-contrast themes keep VS Code's colours.`
      : `${STYLE_NOTES[style]}. Colour themes and backgrounds work in both styles (${isMacPlatform() ? '⌘K' : 'Ctrl+K'}).`}>
      <ChipChoice variant="segments" ariaLabelledBy="style-label" label="Style" value={style} onChange={next => { chooseStyle(next); setStyle(next) }}
        options={STYLES.map(value => ({ value, label: STYLE_LABELS[value], hint: STYLE_NOTES[value] }))} />
    </ControlRow>
  )
}

function PalettePreview({ palette, mode }: { palette: Palette | undefined; mode: 'light' | 'dark' }): ReactElement {
  const c = palette ? paletteVariant(palette, mode).colors : undefined
  const style = c ? { '--pv-bg': c.background, '--pv-side': c.sidebarBackground ?? c.card, '--pv-fg': c.foreground, '--pv-muted': c.mutedForeground, '--pv-primary': c.primary, '--pv-border': c.border } as CSSProperties : undefined
  return <span className={`palette-preview${c ? '' : ' palette-preview--builtin'}`} style={style} aria-hidden><span className="palette-preview__side" /><span className="palette-preview__main"><span className="palette-preview__bar" /><span className="palette-preview__bar palette-preview__bar--muted" /><span className="palette-preview__pill" /></span></span>
}

function PaletteField(): ReactElement {
  const vscode = isVscodeHost(), neo = useNeoStyle()
  const readPalette = (): string | undefined => {
    if (typeof document === 'undefined') return undefined
    if (!vscode) return loadPalette()?.name
    const n = normalizeVscodePalette(rootAttr('data-palette-choice', 'paletteChoice') ?? rootAttr('data-palette')) ?? VSCODE_APPEARANCE_DEFAULTS.palette
    return n !== BUILT_IN_PALETTE_NAME ? n : undefined
  }
  const readMode = (): 'light' | 'dark' => rootAttr('data-theme', 'theme') === 'light' ? 'light' : 'dark'
  const [current, setCurrent] = useState<string | undefined>(readPalette), [mode, setMode] = useState<'light' | 'dark'>(readMode), [showAll, setShowAll] = useState(false)
  useRootObserver(['data-theme', 'data-palette', 'data-palette-choice'], () => { setMode(readMode()); if (vscode) setCurrent(readPalette()) })
  const choose = (name: string | undefined): void => {
    if (vscode && typeof document !== 'undefined') {
      const n = normalizeVscodePalette(name ?? BUILT_IN_PALETTE_NAME) ?? DEFAULT_PALETTE_NAME
      const picked = n === BUILT_IN_PALETTE_NAME ? undefined : PALETTES.find(e => e.name === n)
      document.documentElement.setAttribute?.('data-palette-choice', n); applyBackdrop({ kind: 'none' }, document.documentElement, picked)
      void window.xerxes?.setAppearance?.({ palette: n }); setCurrent(picked?.name); return
    }
    withAppearanceTransition(() => { savePalette(name); applyBackdrop(loadBackdrop()); setCurrent(name) })
  }
  const toOpt = (p: Palette) => ({ name: p.name as string | undefined, label: p.label, description: p.description, palette: p as Palette | undefined })
  const options = [
    ...PALETTES.filter(p => p.name === DEFAULT_PALETTE_NAME).map(toOpt),
    { name: undefined, label: 'Obsidian', description: vscode ? "VS Code's own colours" : neo ? "Neo's own colours, or the background's" : "Lapis ink, limestone and gold, or the background's colours", palette: undefined },
    ...PALETTES.filter(p => p.name !== DEFAULT_PALETTE_NAME).map(toOpt),
  ]
  const collapsible = !vscode && options.length > COLLAPSED_PALETTE_COUNT
  const shown = collapsible && !showAll ? options.filter((o, i) => i < COLLAPSED_PALETTE_COUNT || o.name === current) : options
  return (
    <div className="field palette-field">
      <label id="palette-label">Colour theme</label>
      <p className="field__note">{vscode
        ? "Applies to Xerxes surfaces in VS Code; Light / Dark picks the theme's variant. Obsidian follows your VS Code theme (high-contrast themes always keep VS Code's colours)."
        : neo ? "In Neo the theme's colours replace Neo's own (and a background's); Light / Dark picks the theme's variant. Obsidian keeps Neo's own colours."
        : "With a background, the theme tints the glass over it; Light / Dark picks the theme's variant."}</p>
      <div className="palette-grid" role="radiogroup" aria-labelledby="palette-label" onKeyDown={moveCardRadio}>
        {shown.map(opt => (
          <button type="button" key={opt.label} role="radio" aria-checked={current === opt.name} tabIndex={current === opt.name ? 0 : -1}
            className={`palette-card${current === opt.name ? ' is-on' : ''}`} onClick={() => choose(opt.name)}>
            <PalettePreview palette={opt.palette} mode={mode} /><span className="palette-card__label">{opt.label}</span><span className="palette-card__desc">{opt.description}</span>
          </button>
        ))}
      </div>
      {collapsible && <button type="button" className="btn palette-grid__more" aria-expanded={showAll} onClick={() => setShowAll(v => !v)}>{showAll ? 'Show fewer themes' : `Show all ${options.length} themes`}</button>}
    </div>
  )
}

function DisplayFields(): ReactElement {
  const vscode = isVscodeHost()
  const readScale = (): VscodeUiScale => typeof document === 'undefined' ? 100 : normalizeVscodeUiScale(vscode ? rootAttr('data-ui-scale', 'uiScale') : loadUiScale()) ?? 100
  const readDensity = (): SessionDensity => typeof document === 'undefined' ? 'comfortable' : vscode ? (normalizeVscodeSessionDensity(rootAttr('data-session-density', 'sessionDensity')) ?? 'comfortable') : loadSessionDensity()
  const readTerminalFont = (): string => typeof document === 'undefined' ? '' : vscode ? (rootAttr('data-terminal-font-choice', 'terminalFontChoice') ?? '') : (loadTerminalFont() ?? '')
  const [scale, setScale] = useState(readScale), [density, setDensity] = useState<SessionDensity>(readDensity), [font, setFont] = useState(readTerminalFont), [fontError, setFontError] = useState('')
  const { state: inboxState } = useThreadInbox()
  useRootObserver(['data-ui-scale', 'data-session-density', 'data-terminal-font-choice'], () => { setScale(readScale()); setDensity(readDensity()); setFont(readTerminalFont()) }, vscode)
  const syncVscode = (attr: string | null, val: string | null, patch: Parameters<NonNullable<NonNullable<typeof window.xerxes>['setAppearance']>>[0]): void => {
    if (!vscode) return
    if (attr && typeof document !== 'undefined') { if (val !== null) document.documentElement.setAttribute?.(attr, val); else document.documentElement.removeAttribute?.(attr) }
    void window.xerxes?.setAppearance?.(patch)
  }
  const saveFont = (value: string): void => {
    try { const parsed = parseTerminalFont(value); applyTerminalFont(parsed, !vscode); syncVscode('data-terminal-font-choice', parsed ?? null, { terminalFont: parsed ?? '' }); setFontError('') }
    catch (err) { setFontError(err instanceof Error ? err.message : String(err)) }
  }
  const modKey = isMacPlatform() ? '⌘' : 'Ctrl'
  return (
    <>
      {vscode ? <ControlRow id="sidebar-layout" label="Sidebar layout" note="Projects groups tasks by folder. Inbox groups the task switcher into Active and Settled shelves.">
        <ChipChoice variant="segments" ariaLabelledBy="sidebar-layout" label="Sidebar layout" value={inboxState.viewMode} onChange={(m: SidebarViewMode) => { setSidebarViewMode(m); syncVscode('data-sidebar-layout', m, { sidebarLayout: m }) }} options={[{ value: 'folders', label: 'Projects' }, { value: 'inbox', label: 'Inbox' }]} />
      </ControlRow> : <ControlRow id="chat-grouping-setting" label="Group chats by" note="How the list on the left is divided. You can also change it from the filter button above the list.">
        <ChipChoice variant="segments" ariaLabelledBy="chat-grouping-setting" label="Group chats by" value={inboxState.groupBy} onChange={(g: ChatGrouping) => setChatGrouping(g)} options={CHAT_GROUPINGS} />
      </ControlRow>}
      <ControlRow id="ui-scale" label="UI scale" note={vscode ? `Scales the Xerxes panel independently of VS Code's window zoom. Current: ${scale}%.` : `Zoom with ${modKey} and + or −. Reset with ${modKey} and 0.`}>
        <ChipChoice variant="segments" ariaLabelledBy="ui-scale" label="UI scale" value={scale} onChange={(v: VscodeUiScale) => { applyUiScale(v, !vscode); syncVscode('data-ui-scale', String(v), { uiScale: v }); setScale(v) }} options={UI_SCALES.map(value => ({ value, label: value + '%' }))} />
      </ControlRow>
      <ControlRow id="session-density" label="Session list density" note={vscode ? 'How much each task row in the task switcher shows.' : 'How much each chat row in the sidebar shows.'}>
        <ChipChoice variant="segments" ariaLabelledBy="session-density" label="Session list density" value={density} onChange={(v: SessionDensity) => { applySessionDensity(v, !vscode); syncVscode(null, null, { sessionDensity: v }); setDensity(v) }} options={SESSION_DENSITIES.map(value => ({ value, label: value[0]!.toUpperCase() + value.slice(1) }))} />
      </ControlRow>
      <ControlRow htmlFor="terminal-font" label="Terminal font" className="settings-row-stack terminal-font-field" note={vscode
        ? "An installed font for command output and code blocks. Nerd Fonts render Powerlevel10k and shell icons; leave blank to follow VS Code's editor font."
        : 'An installed font for the built-in terminals. Nerd Fonts render Powerlevel10k and shell icons; leave blank for the default.'}>
        <form className="terminal-font-field__row" onSubmit={e => { e.preventDefault(); saveFont(font) }}>
          <input id="terminal-font" value={font} spellCheck={false} aria-invalid={fontError ? true : undefined} aria-describedby={fontError ? 'terminal-font-error' : undefined} onChange={e => setFont(e.target.value)} onBlur={e => saveFont(e.target.value)} />
          <button type="button" className="btn" disabled={!font} onClick={() => { setFont(''); saveFont('') }}>Use default</button>
        </form>
        {fontError ? <p id="terminal-font-error" className="backdrop-note backdrop-note--error" role="alert">{fontError}</p>
          : <p className="terminal-font-field__preview"><span>Glyph preview</span><code style={{ fontFamily: font ? `${font}, var(--mono)` : 'var(--mono)' }}>{font.trim() ? '~/project  main ❯ \ue0b0 \uf113' : '~/project  main ❯ 0O 1lI'}</code></p>}
      </ControlRow>
    </>
  )
}

function AppearanceFields({ vscode, part }: { vscode: boolean; part?: 'main' | 'more' }): ReactElement {
  const [theme, setTheme] = useThemeChoice()
  const readFont = (): string => typeof document === 'undefined' ? (vscode ? VSCODE_APPEARANCE_DEFAULTS.font : DEFAULT_FONT_SIZE)
    : vscode ? (normalizeVscodeFontSize(rootAttr('data-font', 'font')) ?? VSCODE_APPEARANCE_DEFAULTS.font) : (document.documentElement.getAttribute('data-font') ?? DEFAULT_FONT_SIZE)
  const [fontSize, setFontSize] = useState(readFont)
  useRootObserver(['data-font'], () => setFontSize(readFont()), vscode)
  const applyFont = (size: string): void => {
    if (vscode) {
      const font = normalizeVscodeFontSize(size); if (!font) return
      if (typeof document !== 'undefined') document.documentElement.setAttribute?.('data-font', font)
      void window.xerxes?.setAppearance?.({ font }); setFontSize(font); return
    }
    if (typeof document !== 'undefined') document.documentElement.setAttribute('data-font', size)
    const font = FONT_SIZES.find(v => v === size); if (font) saveAppearance({ font })
    setFontSize(size)
  }
  return (
    <>
      <div className="rowlist settings-group">
        {part !== 'main' && <StyleField />}
        {part !== 'more' && <><ControlRow id="theme-label" label="Theme" note={vscode ? "Follow VS Code's theme or lock light or dark mode." : 'Follow the system appearance or lock light or dark mode.'}>
          <ChipChoice variant="segments" ariaLabelledBy="theme-label" label="Theme" value={theme} onChange={setTheme} options={THEME_OPTIONS} />
        </ControlRow>
        <ControlRow id="ui-font-size" label="Interface text size" note="Adjust the size of labels, messages and code.">
          <ChipChoice variant="segments" ariaLabelledBy="ui-font-size" label="Interface text size" value={fontSize} onChange={applyFont} options={FONT_OPTIONS} />
        </ControlRow></>}
        {part !== 'main' && <DisplayFields />}
      </div>
      {vscode && <div className="rowlist settings-group settings-group--padded"><PaletteField /></div>}
    </>
  )
}

function GeneralCard({ snap }: { snap: Snapshot }): ReactElement {
  const [showsFinished, setShowsFinished] = useState(opensFinishedFiles)
  const { notifications, loginItem, notifyOsStatus, notifyTestNote, toggleNotifications, toggleLoginItem, runNotificationTest } = useNativeSwitches()
  const notifyBlocked = notifyOsStatus?.permission === 'disabled' || notifyOsStatus?.permission === 'none_style'
  const wsRows: Array<{ title: string; subtitle: string; btn?: [string, () => void] }> = [
    { title: 'This chat', subtitle: snap.currentId ? `${snap.currentId} · ${snap.model || 'no model yet'}` : 'No chat yet' },
    { title: 'Background service', subtitle: snap.connection === 'online' ? 'Connected · shared by every folder' : 'Offline · Retrying automatically', btn: ['Reconnect', () => store.retryConnection()] },
    { title: 'Creator mode', subtitle: 'Create and manage agent presets for new chats', btn: ['Manage presets', () => store.setSettingsTab('agents')] },
  ]
  return (
    <>
      <h2 className="modal__title">General</h2>
      <SettingsSection id="general-appearance-heading" title="Appearance"><AppearanceFields vscode={false} part="main" /></SettingsSection>
      <SettingsSection id="general-behavior-heading" title="Start and alerts">
        <div className="rowlist settings-group">
          <SettingsRow title="Set up again" subtitle="Choose where Xerxes runs and which model it uses, step by step" control={<button type="button" className="btn" onClick={() => { store.closeSettings(); window.dispatchEvent(new Event('xerxes:setup')) }}>Open setup</button>} />
          <SettingsSwitchRow title="Launch at login" description="Open Xerxes when you sign in" checked={loginItem === true} disabled={loginItem === null} onChange={toggleLoginItem} />
          <SettingsSwitchRow title="Show finished files" description="Open what a reply makes, such as slides or a PDF, beside the chat" checked={showsFinished} onChange={on => { setOpensFinishedFiles(on); setShowsFinished(on) }} />
          <SettingsSwitchRow title="Notifications" checked={notifications} onChange={toggleNotifications}
            description="Tell you when a task finishes or needs your answer"
            status={notifyBlocked ? (notifyOsStatus?.message ?? 'Blocked in macOS System Settings — enable Allow Notifications and Banners for Xerxes Agents.') : notifyTestNote}
            actions={<>
              {notifyBlocked && typeof window !== 'undefined' && typeof window.xerxes?.openNotificationSettings === 'function' && (
                <button type="button" className="btn btn--primary" onClick={() => { void window.xerxes?.openNotificationSettings?.() }}>Open System Settings</button>
              )}
              {typeof window !== 'undefined' && typeof window.xerxes?.testNotification === 'function' && (
                <button type="button" className="btn btn--ghost" disabled={!notifications} onClick={runNotificationTest}>Send test notification</button>
              )}
            </>} />
        </div>
      </SettingsSection>
      <SettingsFold title="More appearance options" note="Style, colours, background, layout and scale">
        <AppearanceFields vscode={false} part="more" />
        <SettingsSection title="Colours & background">
          <div className="rowlist settings-group settings-group--padded"><PaletteField /></div>
          <div className="rowlist settings-group settings-group--padded"><BackdropField /></div>
        </SettingsSection>
      </SettingsFold>
      <SettingsFold title="Chat details and limits" note="Thinking, planning, connection and memory limits">
        <div className="rowlist settings-group">
          <SettingsSwitchRow title="Show thinking" description="Show the model’s reasoning while it works" checked={snap.streamThinking} onChange={next => store.setStreamThinking(next)} />
          <SettingsSwitchRow title="Plan this task" badge={<> <span className="provcard__badge provcard__badge--quiet">This chat</span></>} description={snap.planMode ? 'On · Xerxes proposes a checklist before making changes' : 'Review a plan before making changes'} checked={snap.planMode} onChange={next => store.setPlanMode(next)} />
          {wsRows.map(r => <SettingsRow key={r.title} title={r.title} subtitle={r.subtitle} {...(r.btn ? { control: <button type="button" className="btn" onClick={r.btn[1]}>{r.btn[0]}</button> } : {})} />)}
          <MemoryGuardSetting snap={snap} /><CompactionSetting snap={snap} />
        </div>
      </SettingsFold>
      <SettingsSection id="general-about-heading" title="About"><AboutRows /></SettingsSection>
    </>
  )
}

// ── Agent presets ───────────────────────────────────────────────────────

const PRESET_ID_RE = /^[a-z0-9][a-z0-9-]*$/
const TRUST_GROUPS: ReadonlyArray<readonly ['system' | 'user' | 'project', string]> = [['system', 'Built-in'], ['user', 'Custom'], ['project', 'Project']]

function AgentPresetsCard({ snap }: { snap: Snapshot }): ReactElement {
  const [readError, setReadError] = useState(''), [copyFrom, setCopyFrom] = useState<string | null>(null), [copyId, setCopyId] = useState(''), [copyName, setCopyName] = useState('')
  const [viewing, setViewing] = useState<{ id: string; content: string } | null>(null), [editing, setEditing] = useState<{ id: string; content: string; dirty: boolean } | null>(null)
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null), [busy, setBusy] = useState(false)
  const presets = snap.agentPresets ?? [], unavailable = busy || snap.connection !== 'online'
  const clearError = (): void => { setReadError(''); store.clearAgentPresetError() }
  const runAction = async (action: () => Promise<unknown>): Promise<void> => {
    if (unavailable) return
    clearError(); setBusy(true)
    try { await action() } catch (err) { setReadError(desktopError(err)) } finally { setBusy(false) }
  }
  const detail = useRef<HTMLDivElement>(null), detailOpen = Boolean(copyFrom || viewing || editing)
  useEffect(() => { if (detailOpen) { detail.current?.focus(); detail.current?.scrollIntoView({ block: 'start' }) } }, [detailOpen])
  useEffect(() => { void store.loadAgentPresets() }, [])
  const openSpec = (id: string, mode: 'view' | 'edit'): void => {
    clearError(); setBusy(true)
    void store.readAgentPreset(id).then(content => mode === 'view' ? setViewing({ id, content }) : setEditing({ id, content, dirty: false })).catch(err => setReadError(desktopError(err))).finally(() => setBusy(false))
  }
  const withBusy = async (work: () => Promise<boolean>, onDone: () => void): Promise<void> => { setBusy(true); const ok = await work(); setBusy(false); if (ok) onDone() }
  const canSelect = snap.currentId !== '' && !snap.turnActive && snap.connection === 'online'
  return (
    <>
      <h2 className="modal__title">Agent presets</h2>
      {(readError || snap.agentPresetsError) && <p className="studio-error" role="alert">{readError || snap.agentPresetsError}</p>}
      <p className="modal__sub">A preset sets the tools, system prompt and subagents for a session. Set default affects new sessions. Choose Use here after the current turn to switch this session.</p>
      {!detailOpen && <>
        <SettingsSection title="Create a preset" description="Start with Creator mode or duplicate a preset below.">
        <button type="button" className="pcard pcard--add" disabled={unavailable || !presets.some(r => r.id === 'creator' && !r.broken)} onClick={() => { void store.draftAgentPreset() }}>
          <span className="pcard__main"><span className="pcard__text"><span className="pcard__name"><Icon name="plus" size={12} /> Draft a custom preset with Creator mode</span><span className="pcard__meta">Starts a fresh Creator session that drafts it with you</span></span></span>
        </button>
        </SettingsSection>
        {TRUST_GROUPS.map(([trust, label]) => {
          const rows = presets.filter(r => r.trust === trust)
          return rows.length ? (
            <SettingsSection key={trust} title={label}><div className="pcardlist">
              {rows.map(row => (
                <div key={row.id} className={`pcard${row.isDefault ? ' is-active' : ''}${row.broken ? ' is-broken' : ''}`}>
                  <div className="pcard__main">
                    <span className={`dot ${row.broken ? 'dot--fail' : row.isDefault ? 'dot--live' : 'dot--idle'}`} />
                    <span className="pcard__text">
                      <span className="pcard__name">{row.name}{row.id.toLowerCase() !== row.name.trim().toLowerCase() && <> <code>{row.id}</code></>}{row.isDefault ? <>{' '}<span className="provcard__badge provcard__badge--accent">Default</span></> : null}{snap.currentAgentPreset === row.id ? <>{' '}<span className="provcard__badge provcard__badge--quiet">This session</span></> : null}</span>
                      <span className="pcard__meta">{row.broken || row.description || 'No description.'}</span>
                    </span>
                  </div>
                  <div className="pcard__actions">
                    {!row.broken && !row.isDefault && <button type="button" className="chipbtn" disabled={unavailable} onClick={() => { void runAction(() => store.setDefaultAgentPreset(row.id)) }}>Set default</button>}
                    {!row.broken && !snap.turnActive && row.id !== snap.currentAgentPreset && <button type="button" className="chipbtn" disabled={unavailable || !canSelect} title={canSelect ? `Run the current session with ${row.id}` : 'Start a task first. A preset binds to an existing session.'} onClick={() => { void runAction(() => store.selectAgentPreset(row.id)) }}>Use here</button>}
                    <button type="button" className="chipbtn" disabled={unavailable || Boolean(row.broken)} onClick={() => openSpec(row.id, 'view')}>View</button>
                    {!row.broken && row.manageable && <button type="button" className="chipbtn" disabled={unavailable} onClick={() => openSpec(row.id, 'edit')}>Edit</button>}
                    {!row.broken && <button type="button" className="chipbtn" disabled={unavailable} onClick={() => { clearError(); setCopyFrom(row.id); setCopyId(''); setCopyName('') }}>Duplicate</button>}
                    {row.manageable && <button type="button" className="chipbtn" disabled={unavailable} onClick={() => { void runAction(() => store.openAgentPresetLocation(row.id)) }}>Open folder</button>}
                    {row.manageable && (confirmDelete === row.id ? <>
                      <button type="button" className="chipbtn chipbtn--danger" disabled={unavailable} onClick={() => { setConfirmDelete(null); void runAction(() => store.removeAgentPreset(row.id)) }}>Confirm delete</button>
                      <button type="button" className="chipbtn" disabled={unavailable} onClick={() => setConfirmDelete(null)}>Cancel</button>
                    </> : <button type="button" className="chipbtn chipbtn--danger" disabled={unavailable} onClick={() => setConfirmDelete(row.id)}>Delete</button>)}
                  </div>
                </div>
              ))}
            </div></SettingsSection>
          ) : null
        })}
      </>}
      {copyFrom && (
        <div className="provform" ref={detail} tabIndex={-1} aria-label="Duplicate preset">
          <form onSubmit={e => { e.preventDefault(); if (!unavailable && PRESET_ID_RE.test(copyId)) void withBusy(() => store.copyAgentPreset(copyFrom, copyId.trim(), copyName), () => { setCopyFrom(null); setCopyId(''); setCopyName('') }) }}>
            <div className="row__t">Duplicate {copyFrom}</div>
            <div className="field">
              <label htmlFor="preset-copy-id">Identifier</label>
              <input id="preset-copy-id" disabled={unavailable} value={copyId} spellCheck={false} aria-invalid={copyId.length > 0 && !PRESET_ID_RE.test(copyId) ? true : undefined} aria-describedby="preset-copy-id-hint" onChange={e => setCopyId(e.target.value)} />
              <p id="preset-copy-id-hint" className="row__s">Lowercase letters, numbers, and hyphens. Example: my-agent</p>
            </div>
            <div className="field"><label htmlFor="preset-copy-name">Display name (optional)</label><input id="preset-copy-name" disabled={unavailable} value={copyName} onChange={e => setCopyName(e.target.value)} /></div>
            <div className="preset-actions">
              <button type="button" className="btn btn--ghost" disabled={busy} onClick={() => { clearError(); setCopyFrom(null) }}>Cancel</button>
              <button type="submit" className="btn btn--solid" disabled={unavailable || !PRESET_ID_RE.test(copyId)}>{busy ? 'Creating…' : 'Create preset'}</button>
            </div>
          </form>
        </div>
      )}
      {viewing && (
        <div className="provform" ref={detail} tabIndex={-1} aria-label="Preset composition">
          <button type="button" className="btn btn--ghost" onClick={() => setViewing(null)}>Back to presets</button>
          <div className="row__t">Composition · {viewing.id}</div><pre className="preset-composition">{viewing.content}</pre>
        </div>
      )}
      {editing && (
        <div className="provform" ref={detail} tabIndex={-1} aria-label="Edit preset">
          <form onSubmit={e => { e.preventDefault(); if (!unavailable && editing.dirty) void withBusy(() => store.writeAgentPreset(editing.id, editing.content), () => setEditing(null)) }}>
            <div className="row__t">Edit · {editing.id}</div><p className="row__s">The runtime validates the spec on save.</p>
            <textarea className="preset-editor" aria-label="Preset composition" disabled={unavailable} value={editing.content} rows={18} spellCheck={false} onChange={e => setEditing({ ...editing, content: e.target.value, dirty: true })} />
            <div className="preset-actions">
              <button type="button" className="btn btn--ghost" disabled={busy} onClick={() => { clearError(); setEditing(null) }}>Cancel</button>
              <button type="submit" className="btn btn--solid" disabled={unavailable || !editing.dirty}>{busy ? 'Saving…' : 'Save preset'}</button>
            </div>
          </form>
        </div>
      )}
    </>
  )
}

// ── Models & providers ──────────────────────────────────────────────────

const PROVIDER_GROUP_RANK: Record<UsageGroupKind, number> = { claude: 0, codex: 1, gemini: 2, other: 3 }
const providerGroup = (p: ProviderRow): UsageGroupKind => usageGroupOf(p.provider)

/** The Models page: the short one on this computer, the full profile list in VS Code and for an SSH workspace. */
function ModelsPage({ snap }: { snap: Snapshot }): ReactElement {
  if (isVscodeHost() || snap.storageScope?.startsWith('ssh:')) return <ModelsCard snap={snap} />
  return <ModelsSettings snap={snap} profiles={<ModelsCard snap={snap} embedded />} />
}

export function ModelsCard({ snap, embedded = false }: { snap: Snapshot; /** Under another page's own heading and mode choice. */ embedded?: boolean }): ReactElement {
  const groups = useMemo(() => groupModels(snap.models), [snap.models])
  const [form, setForm] = useState<boolean | string>(false), [confirmDelete, setConfirmDelete] = useState<string | null>(null)
  const editing = typeof form === 'string' ? snap.providers.find(p => p.name === form) ?? null : null
  const isSsh = Boolean(snap.storageScope?.startsWith('ssh:')), useViaLabel = isMacPlatform() ? 'Use via Mac' : 'Use via this computer'
  const sortedProviders = [...snap.providers].sort((a, b) => PROVIDER_GROUP_RANK[providerGroup(a)] - PROVIDER_GROUP_RANK[providerGroup(b)] || Number(b.active) - Number(a.active))
  return (
    <>
      {embedded ? <h3 className="row__t settings-section">Accounts and provider profiles</h3> : <h2 className="modal__title">Models & providers</h2>}
      {embedded ? null : isSsh ? <RemoteProviders key={snap.sessionKey} remote={typeof window === 'undefined' ? undefined : window.xerxes?.remote} accounts={typeof window === 'undefined' ? undefined : window.xerxes?.accounts} relay={snap.providerRelay} changed={() => store.loadModels(true)} /> : <RunModeSection snap={snap} />}
      <p className="modal__sub">Change the session model from the composer. Using a profile makes it the one that does the work. Profiles are stored in <code>~/.xerxes/profiles.json</code> on the workspace host.</p>
      <div className="rowlist settings-group">
        <ControlRow label="Current model" note={snap.turnActive ? 'Locked while a turn runs. The model cannot change mid-turn.' : 'Active model for this session. Also switchable from the composer.'}>
          <button type="button" className="chipbtn settings-model" title="Change model" disabled={snap.turnActive} onClick={() => store.openPicker()}><Icon name="spark" size={12} /> {snap.model || 'Not chosen yet'} <Icon name="caretDown" size={11} /></button>
        </ControlRow>
      </div>
      <ProviderAccountsCenter
        key={`${snap.storageScope || 'local'}:${snap.cwd || ''}:${snap.sessionKey}`}
        accounts={typeof window === 'undefined' ? undefined : window.xerxes?.accounts}
        onAccountLogin={typeof window === 'undefined' ? undefined : window.xerxes?.onAccountLogin}
        sessionKey={snap.sessionKey} turnActive={snap.turnActive} shownProfiles={new Set(snap.providers.map(p => p.name))}
        changed={() => { void store.loadProviders(); if (!snap.acpBinding?.connected || snap.acpBinding.transport === 'native') store.loadModels(true) }}
        rows={slots => <>
          {snap.providerSwitching && <p role="status">Switching to {snap.providerSwitching}…</p>}
          {snap.providerSwitchError && <p role="alert" className="studio-error">{snap.providerSwitchError}</p>}
          {snap.providerError && <div role="alert" className="studio-error studio-error--row"><span>{snap.providerError}</span><button type="button" className="btn" onClick={() => void store.loadProviders()}>Retry loading providers</button></div>}
          <div className="provgrid">
            {snap.providers.length === 0 && !snap.providerError && (
              <DotRow dot={snap.providersLoading ? 'dot--live' : 'dot--idle'} title={snap.providersLoading ? 'Loading provider profiles…' : 'No saved provider profiles'} subtitle={snap.providersLoading ? 'Reading ~/.xerxes/profiles.json on the workspace host.' : 'Add a provider to configure a model.'} />
            )}
            {sortedProviders.map((provider, index) => {
              const row = providerRowState(snap, provider), slot = slots.get(provider.name), kind = providerGroup(provider)
              const name = provider.label || provider.name, removeLabel = slot?.remove ? 'Remove account' : 'Remove profile'
              const tone = row.chip === 'Mac not connected' ? 'needs' : row.chip === 'host default' ? 'quiet' : 'accent'
              return (
                <Fragment key={provider.name}>
                  {(index === 0 || providerGroup(sortedProviders[index - 1]!) !== kind) && <div className="provgroup">{USAGE_GROUP_LABEL[kind]}</div>}
                  <div className={`provcard provider-account${row.inUse ? ' is-current' : ''}`}>
                    <div className="provcard__main">
                      <span className="provcard__text">
                        <span className="provcard__title">
                          <span className="provcard__name">{slot && slot.account.kind !== 'api_key' ? slot.account.label : name}</span>
                          <span className="provcard__badge provcard__badge--quiet">{accountKindLabel(slot ? slot.account.kind : provider.signsIn ? 'sign-in' : 'api_key')}</span>
                          {row.chip ? <span className={`provcard__badge provcard__badge--${tone}`}>{row.chip}</span> : null}
                          {provider.local === true && <span className="provcard__badge provcard__badge--quiet">on this machine</span>}
                          {snap.runMode?.mode === 'hybrid' && snap.runMode.worker?.profile === provider.name && <span className="provcard__badge provcard__badge--quiet">Hybrid lead</span>}
                        </span>
                        <span className="provcard__model">{provider.name} · {provider.model || 'model chosen when used'}</span>
                        <span className="provcard__meta">{provider.provider} · {row.status}</span>
                      </span>
                      <span className="provcard__tools">
                        {confirmDelete === provider.name && canRemoveProviderProfile(provider) && !slot?.remove ? <>
                          <button type="button" className="btn btn--danger" disabled={snap.turnActive} onClick={() => { setConfirmDelete(null); store.deleteProvider(provider.name) }}>Remove profile</button>
                          <button type="button" className="btn" onClick={() => setConfirmDelete(null)}>Keep</button>
                        </> : <>
                          {!row.inUse && <button type="button" className="btn" disabled={snap.turnActive || !!snap.providerSwitching} title={snap.turnActive ? 'Wait for the running turn to finish' : row.viaMac ? `Run this task through ${name} on this computer` : `make ${name} the active profile`} onClick={() => store.selectProvider(provider.name)}>{row.viaMac ? useViaLabel : 'Use'}</button>}
                          {isSsh && provider.signsIn && provider.ready === true && (!row.inUse || row.viaMac) && !snap.turnActive && <button className="btn" disabled={!!snap.providerSwitching} type="button" title={`Run this task on the host's own ${name} sign-in`} onClick={() => store.useHostProvider(provider.name)}>Run on the server</button>}
                          {slot?.sync && <button type="button" className="btn" disabled={snap.turnActive || slot.busy} title={`Sync ${name} to this SSH host`} onClick={slot.sync}>Sync to SSH</button>}
                          {slot?.relogin && <button type="button" className="btn" disabled={slot.busy} title={`Sign in to ${name} again; the open SSH host's copy is refreshed too`} onClick={slot.relogin}>Sign in again</button>}
                          <button type="button" className="btn" disabled={snap.turnActive} title={`Edit ${name}`} onClick={() => setForm(provider.name)}>Edit</button>
                          {!provider.active && (slot?.remove || canRemoveProviderProfile(provider)) && <button type="button" className="btn" disabled={snap.turnActive || slot?.busy === true} title={`${removeLabel}: ${name}`} onClick={() => slot?.remove ? slot.remove() : setConfirmDelete(provider.name)}>{removeLabel}</button>}
                        </>}
                      </span>
                    </div>
                    {slot?.usage}
                  </div>
                </Fragment>
              )
            })}
            {form === false && (
              <button type="button" className="provcard provcard--add" disabled={snap.turnActive} onClick={() => setForm(true)}>
                <span className="provcard__avatar" aria-hidden="true"><Icon name="plus" size={15} /></span>
                <span className="provcard__text"><span className="provcard__name">Add provider profile</span><span className="provcard__meta">Configure an API key or endpoint</span></span>
              </button>
            )}
          </div>
        </>}
      />
      {form !== false && <ProviderForm key={typeof form === 'string' ? form : 'new'} snap={snap} editing={editing} onCancel={() => setForm(false)} />}
      <div className="row__t settings-section">Discovered models{snap.models.length > 0 && <span className="settings-section__count">{snap.models.length}</span>}</div>
      <div className="rowlist">
        {groups.map(g => <DotRow key={g.provider} dot="dot--done" title={<>{g.provider}{' '}<span className="provcard__badge provcard__badge--quiet">{g.choices.length} model{g.choices.length === 1 ? '' : 's'}</span></>} subtitle={`${g.choices.slice(0, 4).map(c => c.id).join(', ')}${g.choices.length > 4 ? ', …' : ''}`} />)}
        {snap.models.length === 0 && <SettingsRow title="No models discovered yet" subtitle="Fetching asks the active provider which models it serves." />}
      </div>
      <div className="settings-actions"><button type="button" className="btn" onClick={() => store.loadModels(true)}><Icon name="retry" size={13} /> Fetch models</button></div>
    </>
  )
}

const DEDICATED_NON_RESPONSES_PROVIDERS = new Set(['anthropic', 'claude-code', 'openai-codex', 'gemini', 'google-vertex', 'mistral', 'ollama', 'azure', 'amazon-bedrock', 'radius', 'cloudflare-workers-ai', 'minimax-cn', 'vercel-ai-gateway'])

export function ProviderForm({ snap, editing, onCancel }: { snap: Snapshot; editing: ProviderRow | null; onCancel: () => void }): ReactElement {
  const fieldId = useId(), formRef = useRef<HTMLFormElement>(null)
  const [name, setName] = useState(editing?.name ?? ''), [provider, setProvider] = useState(editing?.provider ?? ''), [baseUrl, setBaseUrl] = useState(editing?.baseUrl ?? '')
  const [model, setModel] = useState(editing?.model ?? ''), [apiKey, setApiKey] = useState(''), [responsesApi, setResponsesApi] = useState(editing?.responsesApi === true)
  const [modelFilter, setModelFilter] = useState(''), [customOpen, setCustomOpen] = useState(() => Boolean(editing?.baseUrl || editing?.responsesApi === true))
  const [busy, setBusy] = useState(false), [error, setError] = useState('')
  useEffect(() => { formRef.current?.scrollIntoView({ block: 'start' }); formRef.current?.querySelector<HTMLElement>('input:not(:disabled), select:not(:disabled)')?.focus({ preventScroll: true }) }, [])
  useEffect(() => { if (error) formRef.current?.querySelector('[role="alert"]')?.scrollIntoView({ block: 'nearest' }) }, [error])

  const types = snap.providerTypes, known = types.find(t => t.name === provider), baseUrlRequired = !known?.baseUrl
  const profileModels: readonly CachedModel[] = editing ? (snap.providerModels[editing.name] ?? []).map(e => typeof e === 'string' ? { id: e, overridden: false } : e) : []
  const modelIds = useMemo(() => profileModels.map(e => e.id), [profileModels])
  const filteredModels = useMemo(() => { const q = modelFilter.trim().toLowerCase(); return q ? profileModels.filter(e => e.id.toLowerCase().includes(q)) : profileModels }, [profileModels, modelFilter])
  const modelsLoading = editing ? snap.providerModelLoading.includes(editing.name) : false
  const modelWarning = editing ? snap.providerModelWarnings[editing.name] ?? '' : ''
  useEffect(() => { if (editing) store.loadProviderModels(editing.name) }, [editing?.name])
  useEffect(() => { if (baseUrlRequired) setCustomOpen(true) }, [baseUrlRequired])

  const valid = name.trim() !== '' && (baseUrl.trim() !== '' || (known?.baseUrl ?? '') !== '')
  const supportsResponsesApiToggle = !DEDICATED_NON_RESPONSES_PROVIDERS.has(provider.trim().toLowerCase())
  const submit = async (): Promise<void> => {
    if (busy || !valid) return
    setBusy(true); setError('')
    try {
      const includeResponsesApi = supportsResponsesApiToggle && (responsesApi || editing?.responsesApi !== undefined)
      const failure = await store.saveProvider({ name, baseUrl, model, provider, apiKey, ...(includeResponsesApi ? { responsesApi } : {}) })
      if (failure) setError(failure); else onCancel()
    } finally { setBusy(false) }
  }

  return (
    <form className="provform" ref={formRef} onSubmit={e => { e.preventDefault(); void submit() }}>
      <div className="cap provform__cap">{editing ? `Edit ${editing.name}` : 'New provider profile'}</div>
      <div className="field"><label htmlFor={`${fieldId}-name`}>Name</label><input id={`${fieldId}-name`} className="palette__in" value={name} spellCheck={false} placeholder="e.g. openrouter" disabled={editing !== null} onChange={e => setName(e.target.value)} /></div>
      <div className="field">
        <label htmlFor={`${fieldId}-provider`}>Provider</label>
        {types.length > 0 ? (
          <select id={`${fieldId}-provider`} className="palette__in provform__select" value={provider} onChange={e => setProvider(e.target.value)}>
            <option value="">Choose a provider type…</option>
            {provider && !known && <option value={provider}>{provider} (saved type)</option>}
            {types.map(t => <option key={t.name} value={t.name}>{t.name}</option>)}
          </select>
        ) : <input id={`${fieldId}-provider`} className="palette__in" value={provider} spellCheck={false} placeholder="e.g. openai, z-ai, moonshot (optional)" onChange={e => setProvider(e.target.value)} />}
      </div>
      <div className="field">
        <label htmlFor={`${fieldId}-api-key`}>API key</label>
        <input className="palette__in" id={`${fieldId}-api-key`} type="password" value={apiKey} spellCheck={false}
          placeholder={editing ? 'leave blank to keep the stored key' : known?.apiKeyEnv ? `leave blank to use $${known.apiKeyEnv}` : 'Stored in ~/.xerxes/profiles.json (optional)'} onChange={e => setApiKey(e.target.value)} />
      </div>
      <div className="field">
        <label htmlFor={`${fieldId}-model`}>Model <span className="field__optional">optional</span></label>
        <ScrollableCombobox id={`${fieldId}-model`} variant="field" value={model} options={modelIds} onChange={setModel} placeholder="Leave blank to use the first model this key offers" listLabel={editing ? `${editing.name} models` : 'Provider models'} toggleLabel="Show discovered models" spellCheck={false} />
      </div>
      {editing && (
        <div className="field provform__catalog">
          <label>Models · {modelsLoading ? 'fetching…' : modelFilter.trim() ? `${filteredModels.length} of ${profileModels.length} discovered` : `${profileModels.length} discovered`}</label>
          {profileModels.length > 8 && <input className="palette__in" type="search" aria-label={`Filter ${editing.name} models`} placeholder="Filter discovered models…" spellCheck={false} value={modelFilter} onChange={e => setModelFilter(e.target.value)} />}
          {profileModels.length > 0 ? (filteredModels.length > 0 ? (
            <div className="provform__models" role="list" aria-label={`${editing.name} models`}>{filteredModels.map(c => <CachedModelEditor key={c.id} profileName={editing.name} model={c} selected={model === c.id} onSelect={() => setModel(c.id)} />)}</div>
          ) : <div className="row__s">No discovered models match “{modelFilter.trim()}”.</div>)
            : <div className="row__s">{modelsLoading ? 'Fetching model catalog…' : 'No model catalog fetched yet.'}</div>}
          {modelWarning && <div className="row__s provform__warning">{modelWarning}</div>}
          <button type="button" className="chipbtn provform__fetch" disabled={modelsLoading} onClick={() => store.loadProviderModels(editing.name, true)}>{modelsLoading ? 'Fetching…' : <><Icon name="retry" size={13} /> Fetch this provider’s models</>}</button>
        </div>
      )}
      <details className="provform__custom" open={baseUrlRequired || customOpen} onToggle={e => setCustomOpen(e.currentTarget.open)}>
        <summary>Customized settings</summary>
        <div className="field provform__custom-field">
          <label htmlFor={`${fieldId}-base-url`}>Base URL{!baseUrlRequired && <> <span className="field__optional">optional</span></>}</label>
          <input className="palette__in" id={`${fieldId}-base-url`} value={baseUrl} required={baseUrlRequired} spellCheck={false} placeholder={known?.baseUrl ? `Provider default — ${known.baseUrl}` : 'https://api.example.com/v1'} onChange={e => setBaseUrl(e.target.value)} />
          {known?.baseUrl && !baseUrl.trim() ? <div className="row__s provform__hint">Leave blank to use the default for {known.name}.</div> : baseUrlRequired && !baseUrl.trim() ? <div className="row__s provform__hint">Required for custom or OpenAI-compatible endpoints.</div> : null}
        </div>
        {supportsResponsesApiToggle && <SettingsRow className="provform__custom-field" title="Use Responses API" subtitle={<>Send requests to <code>/responses</code> instead of <code>/chat/completions</code></>} control={<Switch checked={responsesApi} label="Use Responses API" onClick={() => setResponsesApi(v => !v)} />} />}
      </details>
      {error && <p role="alert" className="studio-error">{error}</p>}
      <div className="approval__row provform__actions">
        <button type="submit" className="btn btn--solid" disabled={busy || !valid}>{busy ? 'Saving…' : 'Save & activate'}</button>
        <button type="button" className="btn" disabled={busy} onClick={onCancel}>Cancel</button>
      </div>
      <p className="row__s">Saving writes the profile, makes it the active provider, and points this session at its model, matching <code>/provider</code>.</p>
    </form>
  )
}

const overrideStr = (src: string | undefined, value: number | undefined): string => src === 'override' && value !== undefined ? String(value) : ''
const capacityLabel = (value: number | undefined): string => value === undefined ? 'unknown' : Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 }).format(value)
function capacityInput(value: string): number | null | undefined {
  const t = value.trim()
  if (!t) return null
  if (!/^\d+$/.test(t)) return undefined
  const n = Number(t)
  return Number.isSafeInteger(n) && n > 0 ? n : undefined
}

function CachedModelEditor({ profileName, model, selected, onSelect }: { profileName: string; model: CachedModel; selected: boolean; onSelect: () => void }): ReactElement {
  const capId = useId(), [open, setOpen] = useState(false)
  const [context, setContext] = useState(() => overrideStr(model.contextSource, model.contextLimit)), [output, setOutput] = useState(() => overrideStr(model.outputSource, model.maxOutputTokens))
  useEffect(() => { setContext(overrideStr(model.contextSource, model.contextLimit)); setOutput(overrideStr(model.outputSource, model.maxOutputTokens)) }, [model.contextLimit, model.contextSource, model.maxOutputTokens, model.outputSource])
  const parsedContext = capacityInput(context), parsedOutput = capacityInput(output), valid = parsedContext !== undefined && parsedOutput !== undefined
  const fields = [
    { id: `${capId}-ctx`, label: 'Input / context tokens', value: context, parsed: parsedContext, fallback: model.contextLimit, set: setContext },
    { id: `${capId}-out`, label: 'Maximum output tokens', value: output, parsed: parsedOutput, fallback: model.maxOutputTokens, set: setOutput },
  ]
  return (
    <div className="provform__modelwrap" role="listitem">
      <div className="provform__modelrow">
        <button type="button" className={`provform__model${selected ? ' is-on' : ''}`} onClick={onSelect}>
          <span className="provform__modelname">{model.id}</span><span className="provform__caps">in {capacityLabel(model.contextLimit)} · out {capacityLabel(model.maxOutputTokens)}</span>{selected ? <Icon name="check" size={13} /> : null}
        </button>
        <button type="button" className="chipbtn provform__editcap" aria-expanded={open} aria-label={`Edit token capacities for ${model.id}`} onClick={() => setOpen(v => !v)}>Edit</button>
      </div>
      {open ? (
        <div className="provform__capedit">
          {fields.map(f => (
            <label key={f.id} htmlFor={f.id}><span>{f.label}</span><input id={f.id} className="palette__in" inputMode="numeric" value={f.value} aria-invalid={f.parsed === undefined ? true : undefined} aria-describedby={!valid ? `${capId}-err` : undefined} placeholder={f.fallback === undefined ? 'Unknown' : String(f.fallback)} onChange={e => f.set(e.target.value)} /></label>
          ))}
          {!valid ? <div id={`${capId}-err`} className="row__s provform__warning" role="alert">Use positive whole numbers, or leave blank to inherit.</div> : null}
          <div className="approval__row provform__capactions">
            <button className="btn btn--solid" type="button" disabled={!valid} onClick={() => { if (valid) { store.saveModelCapabilities(profileName, model.id, parsedContext, parsedOutput); setOpen(false) } }}>Save limits</button>
            {model.overridden ? <button className="btn" type="button" onClick={() => { store.saveModelCapabilities(profileName, model.id, null, null); setContext(''); setOutput(''); setOpen(false) }}>Use discovered defaults</button> : null}
          </div>
        </div>
      ) : null}
    </div>
  )
}

// ── Permissions ─────────────────────────────────────────────────────────

const PERMISSION_MODES: ReadonlyArray<{ id: PermissionMode; label: string; note: string }> = [
  { id: 'accept-all', label: 'Accept all', note: 'Xerxes works without asking. A few actions still need your OK. Use it only in folders you trust.' },
  { id: 'auto', label: 'Auto', note: 'Reads files freely. Asks before it changes a file or runs a command.' },
  { id: 'manual', label: 'Manual', note: 'Asks before every step.' },
  { id: 'plan', label: 'Plan', note: 'Reads only. Changes nothing.' },
]

function PermissionsCard({ snap }: { snap: Snapshot }): ReactElement {
  const current = snap.permissionMode
  return (
    <>
      <h2 className="modal__title">Permissions</h2>
      <p className="modal__sub">{snap.planMode
        ? <><strong>Effective policy: Plan first</strong>. Accept all does not override Plan first. Read-only tools can run; commands Xerxes cannot verify as read-only may still ask. The plan itself requires approval before implementation.</>
        : 'Choose what Xerxes may do without asking you. Some actions always ask.'}</p>
      <SettingsSection id="perm-mode-label" title={snap.planMode ? 'Saved permission mode' : 'Permission mode'}>
        <p className="row__s" id="perm-mode-scope">Applies to this chat</p>
        <div className="optlist" role="group" aria-labelledby="perm-mode-label" aria-describedby="perm-mode-scope">
          {PERMISSION_MODES.map(mode => (
            <button type="button" key={mode.id} className={`opt${current === mode.id ? ' is-approve' : ''}`} disabled={snap.connection !== 'online' || snap.permissionUpdating} aria-pressed={current === mode.id} onClick={() => store.setPermissionMode(mode.id)}>
              <span className="opt__label">{mode.label}</span><span className="opt__desc">{mode.note}</span>{current === mode.id ? <span className="opt__kbd"><Icon name="check" size={12} /></span> : null}
            </button>
          ))}
        </div>
        {!current && <p className="row__s">The runtime has not reported a mode for this session yet.</p>}
        {snap.permissionUpdating && <p role="status">Updating permission mode…</p>}
        {snap.permissionError && <p role="alert" className="studio-error">{snap.permissionError}</p>}
      </SettingsSection>
      <SettingsSection title="Approval shortcuts" description="Use these keys while a request is showing.">
        <div className="rowlist settings-group"><div className="row"><div className="row__s keyhints"><span><kbd>1</kbd> or <kbd>{isMacPlatform() ? '⌘' : 'Ctrl'}</kbd><kbd>↵</kbd> Allow once</span><span><kbd>2</kbd> Allow for this session</span><span><kbd>3</kbd> Deny</span></div></div></div>
      </SettingsSection>
    </>
  )
}

// ── Anchored picker layer & popovers ────────────────────────────────────

const PickerAnchor = createContext<RefObject<HTMLSpanElement | null> | null>(null)

export function PickerLayer({ children }: { children: ReactNode }): ReactElement {
  const anchor = useRef<HTMLSpanElement>(null)
  return <><span hidden ref={anchor} /><PickerAnchor.Provider value={anchor}>{typeof document === 'undefined' || !document.body ? children : createPortal(<div className="atelier picker-layer">{children}</div>, document.body)}</PickerAnchor.Provider></>
}

function useAnchoredPicker(ref: RefObject<HTMLElement | null>): void {
  const origin = useContext(PickerAnchor)
  useLayoutEffect(() => {
    const popup = ref.current?.closest<HTMLElement>('.modelpop')
    const anchor = origin?.current?.closest<HTMLElement>('.chipanchor') ?? popup?.parentElement?.closest<HTMLElement>('.chipanchor')
    if (!popup || !anchor) return
    const trigger = anchor.querySelector<HTMLElement>('button')
    const place = (): void => {
      const rect = anchor.getBoundingClientRect()
      Object.assign(popup.style, { position: 'fixed', bottom: 'auto', right: 'auto', maxWidth: 'calc(100vw - 24px)', maxHeight: `${Math.max(80, window.innerHeight - 24)}px` })
      const { width, height } = popup.getBoundingClientRect()
      popup.style.left = `${Math.max(12, Math.min(rect.right - width, window.innerWidth - width - 12))}px`
      popup.style.top = `${Math.max(12, Math.min(rect.top - height - 8, window.innerHeight - height - 12))}px`
    }
    place(); const observer = new ResizeObserver(place); observer.observe(popup); observer.observe(anchor); window.addEventListener('resize', place)
    return () => { observer.disconnect(); window.removeEventListener('resize', place); trigger?.focus() }
  }, [ref, origin])
}

function AnchoredPop({ className, label, onClose, onKeyDown, children }: { className: string; label: string; onClose: () => void; onKeyDown: (e: ReactKeyboardEvent) => void; children: ReactNode }): ReactElement {
  const ref = useRef<HTMLDivElement>(null)
  useAnchoredPicker(ref); useEffect(() => { ref.current?.focus() }, [])
  return <><div className="backdrop backdrop--clear" onClick={onClose} /><div ref={ref} className={className} role="dialog" aria-label={label} tabIndex={-1} onKeyDown={onKeyDown}>{children}</div></>
}

export interface ModelGroup { readonly provider: string; readonly choices: readonly ModelChoice[] }
export function modelRowName(choice: ModelChoice): { name: string; hint?: string } { return { name: choice.label ?? choice.id, ...(choice.hint ? { hint: choice.hint } : {}) } }

export function groupModels(models: readonly ModelChoice[], needle = ''): ModelGroup[] {
  const lower = needle.trim().toLowerCase(), map = new Map<string, ModelChoice[]>()
  for (const c of models) {
    if (lower && !c.id.toLowerCase().includes(lower) && !c.provider.toLowerCase().includes(lower) && !modelRowName(c).name.toLowerCase().includes(lower)) continue
    const bucket = map.get(c.provider) ?? []; bucket.push(c); map.set(c.provider, bucket)
  }
  return [...map.entries()].sort((a, b) => (a[0] === 'other' ? 1 : b[0] === 'other' ? -1 : a[0].localeCompare(b[0]))).map(([provider, choices]) => ({ provider, choices }))
}

export function ModelPicker({ snap, onClose }: { snap: Snapshot; onClose: () => void }): ReactElement {
  const [needle, setNeedle] = useState(''), [cursor, setCursor] = useState(0), ref = useRef<HTMLInputElement>(null)
  const groups = useMemo(() => groupModels(snap.models, needle), [snap.models, needle])
  const flat = useMemo(() => groups.flatMap(g => g.choices.map(c => c.id)), [groups])
  useAnchoredPicker(ref)
  useEffect(() => { ref.current?.focus() }, [])
  useEffect(() => { setCursor(0) }, [needle])
  useEffect(() => { ref.current?.closest('.modelpop')?.querySelector('.is-hover')?.scrollIntoView({ block: 'nearest' }) }, [cursor])
  const pick = (id: string): void => { if (!snap.turnActive) { store.pickModel(id); onClose() } }
  return (
    <>
      <div className="backdrop backdrop--clear" onClick={onClose} />
      <div className="modelpop" role="dialog" aria-label="Model picker" onKeyDown={e => handleListKey(e, flat.length, setCursor, () => { const id = flat[cursor]; if (id) pick(id) }, onClose)}>
        <input ref={ref} type="search" className="palette__in" aria-label="Search models" placeholder="Search models…" spellCheck={false} role="combobox" aria-expanded={true} aria-controls="model-picker-options" aria-activedescendant={flat[cursor] ? `model-picker-option-${cursor}` : undefined} aria-autocomplete="list" value={needle} onChange={e => setNeedle(e.target.value)} />
        <div className="palette__list palette__list--models" id="model-picker-options" role="listbox" aria-label="Models">
          {groups.map(group => (
            <div key={group.provider}>
              <div className="mgroup__cap">{group.provider}</div>
              {group.choices.map(choice => {
                const at = flat.indexOf(choice.id), row = modelRowName(choice)
                return (
                  <button type="button" key={choice.id} id={`model-picker-option-${at}`} role="option" aria-selected={at === cursor} className={`mrow${at === cursor ? ' is-hover' : ''}`} disabled={snap.turnActive} title={snap.turnActive ? 'Wait for the running turn to finish' : choice.id} onClick={() => pick(choice.id)} onMouseEnter={() => setCursor(at)}>
                    <ChoiceRowBody name={row.name} {...(row.hint !== undefined ? { desc: row.hint } : {})} current={choice.id === snap.model} />
                  </button>
                )
              })}
            </div>
          ))}
          {groups.length === 0 && <div className="modelpop__status" role="status">{snap.turnActive ? 'Locked while a turn is running' : snap.models.length ? 'No matching model' : snap.modelsLoading ? 'Asking your provider…' : snap.modelsError ? 'Discovery failed' : 'No models discovered yet'}</div>}
          {snap.modelsError && snap.models.length === 0 && <p className="modelpop__error" role="alert">{snap.modelsError}</p>}
          {snap.models.length === 0 && (
            <button type="button" className="mrow" disabled={snap.modelsLoading} onClick={() => store.loadModels(true)}>
              <span className={snap.modelsLoading ? 'dot dot--live' : 'dot dot--idle'} /><span className="mrow__name">{snap.modelsLoading ? 'Fetching…' : snap.modelsError ? 'Try again' : 'Fetch from the runtime'}</span>
            </button>
          )}
        </div>
        <div className="modelpop__foot"><PickerKeyHints /><button type="button" className="lnk" onClick={() => { onClose(); store.openSettings('models') }}>Manage providers…</button></div>
      </div>
    </>
  )
}

export const DELEGATION_CHOICES = [
  { mode: 'off', label: 'Off', detail: 'Works alone. No agents or workflows unless you ask for them.' },
  { mode: 'auto', label: 'Auto', detail: 'Fans out when work splits: reviews, sweeps, migrations, verification. Asks before a run of more than about 10 agents: budget or thorough.' },
  { mode: 'eager', label: 'Eager', detail: 'Delegates whenever work can split, with a verify step. Fastest and most thorough; uses the most tokens and plan quota.' },
] as const

export function DelegationMenu({ snap, onClose }: { snap: Snapshot; onClose: () => void }): ReactElement {
  const [cursor, setCursor] = useState(Math.max(0, DELEGATION_CHOICES.findIndex(c => c.mode === snap.delegationMode)))
  const choose = (at: number): void => { void store.setDelegationMode(DELEGATION_CHOICES[at]!.mode) }
  return (
    <AnchoredPop className="modelpop modelpop--menu delegation-menu" label="Agents" onClose={onClose} onKeyDown={e => handleListKey(e, DELEGATION_CHOICES.length, setCursor, () => choose(cursor), onClose)}>
      <div className="palette__list" role="listbox" aria-label="Agents">
        {DELEGATION_CHOICES.map((c, at) => (
          <button type="button" key={c.mode} role="option" aria-selected={c.mode === snap.delegationMode} className={`mrow delegation-menu__row${at === cursor ? ' is-hover' : ''}`} onClick={() => choose(at)} onMouseEnter={() => setCursor(at)}>
            <span className="delegation-menu__mark" aria-hidden="true">{c.mode === snap.delegationMode ? <Icon name="check" size={13} /> : null}</span>
            <span className="delegation-menu__text"><span className="delegation-menu__label">{c.label}{c.mode === 'auto' && <span className="delegation-menu__default"> · default</span>}</span><span className="delegation-menu__detail">{c.detail}</span></span>
          </button>
        ))}
      </div>
      <div className="delegation-menu__foot">This conversation only · also <code>/delegate off|auto|eager</code></div>
    </AnchoredPop>
  )
}

export function ModelMenu({ snap, onClose }: { snap: Snapshot; onClose: () => void }): ReactElement {
  const rows = [{ key: 'model' as const, label: 'Model', value: snap.model ? bareModelName(snap.model) : '—' }, { key: 'effort' as const, label: 'Effort', value: snap.reasoningEffort ? capitalize(snap.reasoningEffort) : '—' }]
  const [cursor, setCursor] = useState(0)
  const drill = (key: 'model' | 'effort'): void => { onClose(); if (key === 'model') store.openPicker(); else store.openReasoningPicker() }
  return (
    <AnchoredPop className="modelpop modelpop--menu" label="Model and effort" onClose={onClose} onKeyDown={e => handleListKey(e, rows.length, setCursor, () => drill(rows[cursor]!.key), onClose)}>
      <div className="palette__list">
        {rows.map((row, at) => <button type="button" key={row.key} className={`mrow mmenu__row${at === cursor ? ' is-hover' : ''}`} onClick={() => drill(row.key)} onMouseEnter={() => setCursor(at)}><span className="mmenu__label">{row.label}</span><span className="mmenu__value">{row.value}</span><span className="mmenu__chev">›</span></button>)}
      </div>
    </AnchoredPop>
  )
}

const compactTokens = (v: number): string => v >= 1000 ? `${(v / 1000).toFixed(1).replace(/\.0$/, '')}K` : `${Math.round(v)}`

export function ContextMenu({ snap, onClose }: { snap: Snapshot; onClose: () => void }): ReactElement {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => { ref.current?.focus() }, [])
  const b = snap.contextBreakdown, total = b?.totalTokens ?? snap.contextTokens ?? 0, limit = b?.contextLimit ?? snap.contextMax ?? 0
  const percent = limit > 0 ? Math.round((total / limit) * 100) : null
  const rows = b ? [['System prompt', b.systemPromptTokens, 'var(--x-secondary)'], ['Tools', b.toolsTokens, 'var(--x-needs)'], ['Messages', b.messagesTokens, 'var(--x-accent)']] as const : []
  return (
    <>
      <div className="backdrop backdrop--clear" onClick={onClose} />
      <div ref={ref} className="ctxpop" role="dialog" aria-label="Context usage" tabIndex={-1} onKeyDown={e => { if (!e.nativeEvent.isComposing && !e.defaultPrevented && e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); onClose() } }}>
        <div className="ctxpop__head">
          <span className="ctxpop__pct">{snap.contextBreakdownLoading ? 'Estimating…' : percent === null ? 'Context unknown' : `${percent}% of context used`}</span>
          {!snap.contextBreakdownLoading && limit > 0 && <span className="ctxpop__frac">~{compactTokens(total)} / {compactTokens(limit)}</span>}
        </div>
        {limit > 0 && <div className="meter__bar ctxpop__bar"><div className="meter__fill" style={{ width: `${Math.min(100, (total / limit) * 100)}%` }} /></div>}
        {rows.length > 0 && <div className="row__t">Estimated token breakdown</div>}
        {rows.map(([label, tokens, tone]) => <div key={label} className="ctxpop__row"><span className="ctxpop__swatch" style={{ background: tone }} /><span className="ctxpop__name">{label}</span><span className="ctxpop__tokens">{compactTokens(tokens)}</span></div>)}
      </div>
    </>
  )
}

export function bareModelName(model: string): string { const s = model.lastIndexOf('/'); return s >= 0 ? model.slice(s + 1) : model }
const capitalize = (word: string): string => word ? word[0]!.toUpperCase() + word.slice(1) : word

export function ReasoningPicker({ snap, onClose }: { snap: Snapshot; onClose: () => void }): ReactElement {
  const rows = snap.reasoningLevels, [cursor, setCursor] = useState(() => Math.max(0, rows.findIndex(r => r.effort === snap.reasoningEffort)))
  const pick = (effort: string): void => { if (!snap.turnActive) { store.pickReasoning(effort); onClose() } }
  return (
    <AnchoredPop className="modelpop modelpop--effort" label="Reasoning effort" onClose={onClose} onKeyDown={e => handleListKey(e, rows.length, setCursor, () => { const r = rows[cursor]; if (r) pick(r.effort) }, onClose)}>
      <div className="palette__list palette__list--models">
        <div className="mgroup__cap">{snap.reasoningLoading ? 'Asking the runtime…' : `Reasoning effort${snap.reasoningDefault ? ` · default ${snap.reasoningDefault}` : ''}`}</div>
        {rows.map((row, at) => (
          <button type="button" key={row.effort} className={`mrow${at === cursor ? ' is-hover' : ''}`} disabled={snap.turnActive} title={snap.turnActive ? 'Wait for the running turn to finish' : row.description || undefined} onClick={() => pick(row.effort)} onMouseEnter={() => setCursor(at)}>
            <ChoiceRowBody name={row.effort} {...(row.description ? { desc: row.description } : {})} current={row.effort === snap.reasoningEffort} />
          </button>
        ))}
        {rows.length === 0 && !snap.reasoningLoading && <div className="modelpop__status" role="status">{snap.reasoningNote || 'This model has no reasoning control.'}</div>}
      </div>
      <div className="modelpop__foot">{rows.length > 0 && snap.reasoningNote ? <span>{snap.reasoningNote}</span> : <PickerKeyHints />}</div>
    </AnchoredPop>
  )
}

// ── Command palette (⌘K) ────────────────────────────────────────────────

interface PaletteAction { readonly id: string; readonly icon?: IconName; readonly label: string; readonly hint?: string; readonly prefill?: string; readonly run: () => void }
const VSCODE_PANEL_ACTIONS: ReadonlyArray<readonly ['activity' | 'subagents' | 'swarm' | 'extensions' | 'agents' | 'schedules' | 'outputs' | 'snapshots' | 'usage', IconName, string, string]> = [
  ['activity', 'activity', 'Activity', 'Live runs & tools'], ['subagents', 'agents', 'Subagents', 'Running & finished subagents'],
  ['swarm', 'tree', 'Immortals Board', 'Multi-agent swarm'], ['extensions', 'tools', 'Skills & tools', 'Skills, instructions & customize'],
  ['agents', 'agent', 'Agents & specialists', 'Presets & specialists'], ['schedules', 'clock', 'Scheduled jobs', 'Recurring schedules & timers'],
  ['outputs', 'file', 'Outputs', 'Generated files & exports'], ['snapshots', 'archive', 'Snapshots', 'Workspace checkpoints'], ['usage', 'spark', 'Usage', 'Tokens, costs & quotas'],
]

export function CommandPalette({ snap }: { snap: Snapshot }): ReactElement | null { return snap.paletteOpen ? <CommandPaletteOpen snap={snap} /> : null }

function CommandPaletteOpen({ snap }: { snap: Snapshot }): ReactElement {
  const [needle, setNeedle] = useState(''), [cursor, setCursor] = useState(0), ref = useRef<HTMLInputElement>(null), listRef = useRef<HTMLDivElement>(null)
  useEffect(() => { listRef.current?.children[cursor]?.scrollIntoView({ block: 'nearest' }) }, [cursor, needle])
  useDialogFocus(ref)
  const agents = useShowsAgentChoices(), mac = isMacPlatform(), navigate = useDesktopNavigation(), [themeChoice, setThemeChoice] = useThemeChoice()

  const actions: PaletteAction[] = useMemo(() => {
    const currentStyle: StyleChoice = styleFromSaved(rootAttr('data-style')) ?? DEFAULT_STYLE
    const t3 = (detail: string): void => { window.dispatchEvent(new CustomEvent('xerxes:t3-action', { detail })) }
    const list: PaletteAction[] = [
      { id: 'plan', icon: 'pause', label: snap.planMode ? 'Exit plan mode' : 'Switch to plan mode', run: () => store.togglePlanMode() },
      ...(snap.turnActive ? [{ id: 'stop', icon: 'stop' as const, label: 'Stop the running task', hint: 'Esc Esc', run: () => store.cancel() }] : []),
      { id: 'goal', label: '/goal · Set the task objective', run: () => setNeedle('/goal ') },
      { id: 'compact', label: '/compact · Compact this task now', run: () => void store.submit('/compact') },
      ...STYLES.filter(s => s !== currentStyle).map(next => ({ id: `style:${next}`, icon: 'half' as const, label: `Switch to ${STYLE_LABELS[next]} style`, run: () => chooseStyle(next) })),
      ...([['light', 'Use the light theme'], ['dark', 'Use the dark theme'], ['system', 'Follow the system theme']] as const).filter(([c]) => c !== themeChoice).map(([c, label]) => ({ id: `theme:${c}`, icon: 'half' as const, label, run: () => setThemeChoice(c) })),
      { id: 'settings', icon: 'settings', label: 'Settings…', hint: mac ? '⌘,' : 'Ctrl+,', run: () => store.openSettings() },
      { id: 'models-settings', icon: 'spark', label: 'Models & Providers settings…', run: () => store.openSettings('models') },
      { id: 'intelligence-settings', icon: 'spark', label: 'Agent intelligence settings…', run: () => store.openSettings('intelligence') },
      { id: 'permissions', icon: 'shield', label: 'Permissions settings…', run: () => store.openSettings('permissions') },
      { id: 'panel:artifacts', icon: 'stack', label: 'Artifacts', hint: 'Reports, plans & widgets', run: () => navigate('artifacts') },
      ...(isVscodeHost()
        ? VSCODE_PANEL_ACTIONS.map(([panel, icon, label, hint]) => ({ id: `panel:${panel}`, icon, label, hint, run: () => navigate(panel) }))
        : [
            { id: 'personalization-profile', icon: 'settings' as const, label: 'Personalization settings…', hint: 'Personal memory, import & export', run: () => store.openSettings('personalization') },
            { id: 'channels', icon: 'cloud' as const, label: 'Channels settings…', run: () => store.openSettings('channels') },
            { id: 'terminals', icon: 'terminal' as const, label: 'Terminals…', run: () => store.openSettings('terminals') },
            { id: 't3-terminal-drawer', icon: 'terminal' as const, label: 'Toggle bottom terminal drawer', hint: mac ? '⌘J' : 'Ctrl+J', run: () => t3('toggle-terminal-drawer') },
            { id: 't3-thread-details', icon: 'info' as const, label: 'Toggle thread details card', run: () => t3('toggle-thread-details') },
            { id: 't3-right-panel', icon: 'sidebar' as const, label: 'Toggle right panel', hint: mac ? '⌘\\' : 'Ctrl+\\', run: () => t3('toggle-right-panel') },
            { id: 't3-sidebar-mode', icon: 'folder' as const, label: 'Group chats by folder or date', run: () => t3('toggle-sidebar-view') },
          ]),
      { id: 'session-search', icon: 'search', label: 'Search sessions & messages…', hint: mac ? '⇧⌘F' : 'Ctrl+Shift+F', run: () => store.openSessionSearch() },
    ]
    if (!snap.turnActive) {
      if (agents) for (const p of snap.providers) if (!p.active) list.push({ id: `provider:${p.name}`, icon: 'spark', label: `Switch provider: ${p.label || p.name}`, hint: p.model || p.provider, run: () => store.selectProvider(p.name) })
      for (const c of snap.models) list.push({ id: `model:${c.id}`, icon: 'spark', label: `Switch model: ${modelName(c.id, c, snap.featuredModels)}`, hint: c.id === snap.model ? 'current' : c.id, run: () => store.pickModel(c.id) })
      if (snap.connection === 'online') {
        list.push({ id: 'new', icon: 'plus', label: 'New task…', hint: mac ? '⌥⌘N' : 'Ctrl+Alt+N', run: () => store.openTaskModal() })
        const seen = new Set<string>()
        for (const row of [...snap.live, ...snap.sessions]) {
          if (seen.has(row.id)) continue
          seen.add(row.id); list.push({ id: `session:${row.id}`, icon: 'half', label: `Task: ${row.title}`, hint: row.age || row.status, run: () => void store.openSession(row.id) })
        }
      }
    }
    if (snap.connection === 'online') list.push({ id: 'new-blank', icon: 'plus', label: 'New blank task', hint: mac ? '⌘N' : 'Ctrl+N', run: () => store.newChat() })
    for (const cmd of snap.commands) if (cmd.name !== 'goal' && cmd.name !== 'compact' && cmd.name !== 'plan') list.push({ id: `slash:${cmd.name}`, label: `/${cmd.name}`, hint: cmd.description || 'daemon command', prefill: `/${cmd.name} `, run: () => setNeedle(`/${cmd.name} `) })
    return list
  }, [snap.planMode, snap.turnActive, snap.connection, snap.models, snap.model, snap.live, snap.sessions, snap.providers, snap.commands, snap.featuredModels, agents, navigate, themeChoice, mac])

  const lower = needle.trim().toLowerCase()
  const filtered = actions.filter(a => !lower || a.label.toLowerCase().includes(lower) || a.id.toLowerCase().includes(lower) || a.hint?.toLowerCase().includes(lower))
  const run = (action: PaletteAction): void => { if (action.id === 'goal' || action.prefill) { action.run(); setCursor(0); ref.current?.focus(); return }; store.closePalette(); action.run() }
  const onKey = (e: ReactKeyboardEvent): void => handleListKey(e, filtered.length, setCursor, () => { const a = filtered[cursor]; if (a) run(a) }, () => store.closePalette())

  return (
    <>
      <div className="backdrop backdrop--clear" onClick={() => store.closePalette()} />
      <div className="palette command-palette" role="dialog" aria-modal="true" aria-label="Command palette" onKeyDown={e => { if (e.key === 'Escape' && !e.nativeEvent.isComposing) onKey(e) }}>
        <input ref={ref} type="search" className="palette__in" aria-label="Type a command" placeholder="Type a command…" spellCheck={false} role="combobox" aria-expanded={true} aria-controls="palette-options" aria-activedescendant={filtered[cursor] ? `palette-option-${filtered[cursor].id}` : undefined} aria-autocomplete="list" value={needle} onChange={e => { setNeedle(e.target.value); setCursor(0) }}
          onKeyDown={e => { if (e.nativeEvent.isComposing) return; if (e.key === 'Enter' && needle.startsWith('/')) { e.preventDefault(); store.closePalette(); void store.submit(needle) } else onKey(e) }} />
        <div className="palette__list" ref={listRef} id="palette-options" role="listbox" aria-label="Commands">
          {filtered.map((action, index) => (
            <button type="button" key={action.id} id={`palette-option-${action.id}`} tabIndex={-1} onMouseDown={e => e.preventDefault()} role="option" aria-selected={index === cursor} className={`prow${index === cursor ? ' is-sel' : ''}`} onMouseEnter={() => setCursor(index)} onClick={() => run(action)}>
              <span className="prow__ico">{action.icon && <Icon name={action.icon} size={14} />}</span><span className="command-palette__label">{action.label}</span>{action.hint ? <span className="prow__kbd">{action.hint}</span> : null}
            </button>
          ))}
          {filtered.length === 0 && <div className="modelpop__status" role="status">{needle.startsWith('/') ? <>No match. Press ⏎ to send “{needle}” to the runtime.</> : 'No matching command.'}</div>}
        </div>
        <div className="palette__foot">
          <span><kbd>↑↓</kbd> select</span><span><kbd>⏎</kbd> run</span>
          <span className="palette__hint">{needle.startsWith('/') ? 'Enter sends this command' : 'Type / for runtime commands'}</span>
          <button type="button" className="palette__close" aria-label="Close command palette" title="Close (Esc)" onClick={() => store.closePalette()}><kbd>Esc</kbd><T3Icon name="close" size={14} /></button>
        </div>
      </div>
    </>
  )
}
