// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Component, Fragment, type ErrorInfo, type ReactNode } from 'react'

interface Props { readonly children: ReactNode; readonly label?: string; readonly onRetry?: () => void }
interface State { readonly error: Error | null; readonly attempt: number }

export class ErrorBoundary extends Component<Props, State> {
  override state: State = { error: null, attempt: 0 }
  static getDerivedStateFromError(error: unknown): Partial<State> {
    return { error: error instanceof Error ? error : new Error(String(error)) }
  }
  override componentDidCatch(error: unknown, info: ErrorInfo): void {
    console.error('[xerxes] render failed', this.props.label ?? 'shell', error, info.componentStack)
  }
  private retry = (): void => {
    this.setState(prev => ({ error: null, attempt: prev.attempt + 1 }))
    this.props.onRetry?.()
  }
  override render(): ReactNode {
    const { error } = this.state
    if (!error) return <Fragment key={this.state.attempt}>{this.props.children}</Fragment>
    const scoped = Boolean(this.props.label)
    return (
      <div className={'render-error' + (scoped ? ' render-error--panel' : '')} role="alert">
        <strong>{scoped ? `${this.props.label} could not be shown` : 'Xerxes hit an unexpected error'}</strong>
        <p>{scoped ? 'This usually means the runtime answered with something this app build does not understand. Everything else keeps working.' : 'Your session and any running task are safe in the runtime — reloading reconnects to them.'}</p>
        <pre>{error.message}</pre>
        <div className="render-error__actions">
          <button className="btn" onClick={this.retry}>Try again</button>
          <button className="btn" onClick={() => window.location.reload()}>Reload window</button>
        </div>
      </div>
    )
  }
}
