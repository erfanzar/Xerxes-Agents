// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement, ReactNode } from 'react'
import { factoryMarkdown } from './factoryView.js'
import { Markdown } from './markdown.js'

/** Requests, briefs and reviews, formatted like a chat answer. */
export function FactoryText({ text }: { text: string }): ReactElement {
  return <Markdown text={factoryMarkdown(text)} className="factory-md" />
}

/** One-line descriptions, also inside buttons and summaries, where only code can be marked up. */
export function factoryInline(text: string): ReactNode {
  return text.includes('`') ? text.split(/`([^`\n]+)`/).map((part, i) => i % 2 ? <code key={i} className="factory-code">{part}</code> : part) : text
}
