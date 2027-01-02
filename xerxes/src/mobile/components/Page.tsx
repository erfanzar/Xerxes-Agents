// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useId, type ReactElement, type ReactNode } from 'react'

import { useServices } from '../context.js'
import type { Route } from '../routes.js'
import { AppLink } from './AppLink.js'
import { Glyph, type GlyphName } from './Glyph.js'

export function BackButton({ fallback }: { readonly fallback: Route }): ReactElement {
  const { router } = useServices()
  return <button type="button" className="icon-btn back-btn" aria-label="Back" onClick={() => router.back(fallback)}><Glyph name="back" /></button>
}

/** A screen opened from another one: a bar with Back, a title and at most a few actions. */
export function Page({ title, subtitle, back, actions, children }: {
  readonly title: string; readonly subtitle?: string | undefined; readonly back: Route; readonly actions?: ReactNode; readonly children: ReactNode
}): ReactElement {
  const id = useId()
  return (
    <section className="page page-detail" aria-labelledby={id}>
      <header className="bar">
        <BackButton fallback={back} />
        <div className="bar-text">
          <h1 id={id} className="bar-title">{title}</h1>
          {subtitle === undefined ? null : <p className="bar-sub">{subtitle}</p>}
        </div>
        {actions}
      </header>
      {children}
    </section>
  )
}

export function RefreshButton({ busy = false, disabled, label = 'Refresh', onClick }: { readonly busy?: boolean; readonly disabled: boolean; readonly label?: string; readonly onClick: () => void }): ReactElement {
  return <button type="button" className="icon-btn" aria-label={busy ? 'Refreshing' : label} aria-busy={busy} disabled={disabled || busy} onClick={onClick}><Glyph name="auto" /></button>
}

export function NavRow({ route, glyph, title, note }: { readonly route: Route; readonly glyph: GlyphName; readonly title: string; readonly note?: string | undefined }): ReactElement {
  return (
    <AppLink route={route} className="row">
      <span className="mark mark-dim"><Glyph name={glyph} /></span>
      <span className="row-text"><span className="row-title">{title}</span>{note === undefined ? null : <span className="row-sub">{note}</span>}</span>
      <Glyph name="chev" size={17} />
    </AppLink>
  )
}
