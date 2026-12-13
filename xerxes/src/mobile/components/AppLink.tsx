// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { MouseEvent, ReactElement, ReactNode } from 'react'

import { useServices } from '../context.js'
import { routeHref, type Route } from '../routes.js'

export function AppLink({ route, className, current, ariaLabel, children }: { route: Route; className?: string; current?: boolean; ariaLabel?: string; children: ReactNode }): ReactElement {
  const { router } = useServices()
  const onClick = (e: MouseEvent<HTMLAnchorElement>): void => {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
    e.preventDefault()
    router.navigate(route)
  }
  return (
    <a href={routeHref(route)} className={className} onClick={onClick} {...(current === true ? { 'aria-current': 'page' as const } : {})} {...(ariaLabel === undefined ? {} : { 'aria-label': ariaLabel })}>
      {children}
    </a>
  )
}
