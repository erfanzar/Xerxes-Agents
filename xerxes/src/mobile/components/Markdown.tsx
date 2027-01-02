// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Fragment, memo, type ReactElement } from 'react'

import {
  GFM_ALERT_LABELS, isFileHref, parseInlineMarkdown, parseMarkdownBlocks, safeHref,
  type BlockNode, type InlineNode, type ListTreeNode,
} from '../../client/markdownAst.js'

function renderInline(nodes: readonly InlineNode[]): ReactElement[] {
  return nodes.map((node, key) => {
    switch (node.kind) {
      case 'text': return <Fragment key={key}>{node.text}</Fragment>
      case 'code': return <code key={key}>{node.text}</code>
      case 'autolink': return <a key={key} href={node.href} target="_blank" rel="noopener noreferrer">{node.text}</a>
      case 'link': {
        const kids = renderInline(node.label), href = safeHref(node.href)
        if (href !== undefined) return <a key={key} href={href} target="_blank" rel="noopener noreferrer">{kids}</a>
        return isFileHref(node.href) ? <span key={key} className="md-file-ref">{kids}</span> : <Fragment key={key}>{kids}</Fragment>
      }
      case 'del': return <del key={key}>{renderInline(node.children)}</del>
      case 'strong_em': return <strong key={key}><em>{renderInline(node.children)}</em></strong>
      case 'strong': return <strong key={key}>{renderInline(node.children)}</strong>
      case 'em': return <em key={key}>{renderInline(node.children)}</em>
      case 'image': return <Fragment key={key}>{node.alt}</Fragment>
      case 'math': return <code key={key}>{node.tex}</code>
      case 'break': return <br key={key} />
    }
  })
}

export const inlinePieces = (text: string, depth = 0): ReactElement[] => renderInline(parseInlineMarkdown(text, {}, depth))

function ListView({ nodes }: { nodes: readonly ListTreeNode[] }): ReactElement {
  const first = nodes[0]
  const items = nodes.map((node, i) => (
    <li key={i}>
      {node.line.checked !== null && <span className={`md-box${node.line.checked ? ' is-done' : ''}`} aria-label={node.line.checked ? 'done' : 'not done'}>{node.line.checked ? '✓' : ''}</span>}
      {inlinePieces(node.line.text)}
      {node.children.length > 0 ? <ListView nodes={node.children} /> : null}
    </li>
  ))
  return first?.line.ordered === true ? (first.line.start === 1 ? <ol>{items}</ol> : <ol start={first.line.start}>{items}</ol>) : <ul>{items}</ul>
}

function renderBlocks(nodes: readonly BlockNode[], depth: number): ReactElement[] {
  return nodes.map((node, key) => {
    switch (node.kind) {
      case 'carousel':
        return (
          <div key={key} className="md-carousel" role="region" aria-label={`Slides (${node.slides.length})`}>
            {node.slides.map((slide, s) => <div key={s} className="md-carousel-slide"><p className="md-carousel-label">Slide {s + 1} of {node.slides.length}</p>{markdownBlocks(slide, depth + 1)}</div>)}
          </div>
        )
      case 'code': return <pre key={key} className="md-code" data-lang={node.language === '' ? undefined : node.language}><code>{node.code}</code></pre>
      case 'math': return <pre key={key} className="md-code"><code>{node.tex}</code></pre>
      case 'heading': return node.level <= 2 ? <h3 key={key}>{inlinePieces(node.text)}</h3> : <h4 key={key}>{inlinePieces(node.text)}</h4>
      case 'hr': return <hr key={key} />
      case 'table':
        return (
          <div key={key} className="md-table" role="region" aria-label="Table" tabIndex={0}>
            <table>
              <thead><tr>{node.header.map((cell, c) => <th key={c} style={node.alignments[c] ? { textAlign: node.alignments[c] } : undefined}>{inlinePieces(cell)}</th>)}</tr></thead>
              <tbody>{node.rows.map((row, r) => <tr key={r}>{row.map((cell, c) => <td key={c} style={node.alignments[c] ? { textAlign: node.alignments[c] } : undefined}>{inlinePieces(cell)}</td>)}</tr>)}</tbody>
            </table>
          </div>
        )
      case 'alert': {
        const body = node.children.length > 0 ? renderBlocks(node.children, depth + 1) : (node.body ? [<p key={0}>{inlinePieces(node.body)}</p>] : null)
        return <aside key={key} className={`md-alert md-alert--${node.alertKind}`} role="note" data-alert={node.alertKind}><p className="md-alert-title">{GFM_ALERT_LABELS[node.alertKind]}</p>{body ? <div className="md-alert-body">{body}</div> : null}</aside>
      }
      case 'blockquote': return <blockquote key={key}>{node.children.length > 0 ? renderBlocks(node.children, depth + 1) : [<p key={0}>{inlinePieces(node.body)}</p>]}</blockquote>
      case 'list': return <Fragment key={key}>{node.groups.map((g, i) => <ListView key={i} nodes={g} />)}</Fragment>
      case 'paragraph': return <p key={key}>{node.lines.map((entry, i) => <Fragment key={i}>{i > 0 ? <br /> : null}{inlinePieces(entry.text)}</Fragment>)}</p>
    }
  })
}

export const markdownBlocks = (markdown: string, depth = 0): ReactElement[] => renderBlocks(parseMarkdownBlocks(markdown, {}, depth), depth)

export const Markdown = memo(function Markdown({ text, className }: { text: string; className?: string }): ReactElement {
  return <div className={className ? `md ${className}` : 'md'}>{markdownBlocks(text)}</div>
})
