// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
// Prop-translation layer for controller-adjacent OpenTUI presentation code.
import { createTextAttributes, RGBA } from '@opentui/core'
import type { ReactNode } from 'react'

const RGB_RE = /^rgb\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\)$/i
const ANSI_RE = /^ansi256\((\d+)\)$/i

/** Coerce `rgb(...)` and `ansi256(n)` to RGBA so OpenTUI does not fall back to `#ff00ff`. */
export function toRenderableColor(color: string): RGBA | string
export function toRenderableColor(color: string | undefined): RGBA | string | undefined
export function toRenderableColor(color: string | undefined): RGBA | string | undefined {
  if (!color) return color
  const trimmed = color.trim()
  const rgb = RGB_RE.exec(trimmed)
  if (rgb) return RGBA.fromInts(Number(rgb[1]), Number(rgb[2]), Number(rgb[3]))
  const indexed = ANSI_RE.exec(trimmed)
  return indexed ? RGBA.fromIndex(Number(indexed[1])) : color
}

type TextWrap = 'truncate-end' | 'wrap' | 'wrap-trim'
type BorderStyle = 'double' | 'round' | 'single'
type BorderSide = 'bottom' | 'left' | 'right' | 'top'
const BORDER_STYLE_MAP: Record<BorderStyle, 'double' | 'heavy' | 'rounded' | 'single'> = { double: 'double', round: 'rounded', single: 'single' }

export interface BoxProps {
  children?: ReactNode; id?: string
  flexDirection?: 'column' | 'row'; flexGrow?: number; flexShrink?: number; flexWrap?: 'nowrap' | 'wrap'
  alignItems?: 'center' | 'flex-end' | 'flex-start' | 'stretch'; alignSelf?: 'center' | 'flex-end' | 'flex-start' | 'stretch'
  justifyContent?: 'center' | 'flex-end' | 'flex-start' | 'space-between' | 'space-around'
  position?: 'absolute' | 'relative'; overflow?: 'hidden' | 'visible'
  top?: number | string; left?: number | string; right?: number | string; bottom?: number | string
  width?: number | string; height?: number | string
  minWidth?: number | string; minHeight?: number | string; maxWidth?: number | string; maxHeight?: number | string
  padding?: number; paddingX?: number; paddingY?: number
  paddingTop?: number; paddingBottom?: number; paddingLeft?: number; paddingRight?: number
  margin?: number; marginX?: number; marginY?: number
  marginTop?: number; marginBottom?: number; marginLeft?: number; marginRight?: number
  gap?: number; borderStyle?: BorderStyle; borderColor?: string; borderSides?: readonly BorderSide[]
  backgroundColor?: string; opaque?: boolean
  onClick?: (event: unknown) => void; onMouseDown?: (event: unknown) => void; onMouseUp?: (event: unknown) => void
  onMouseEnter?: (event: unknown) => void; onMouseLeave?: (event: unknown) => void; onMouseDrag?: (event: unknown) => void
}

export function Box({
  backgroundColor, borderColor, borderSides, borderStyle, flexDirection, flexGrow, flexShrink,
  onClick, onMouseEnter, onMouseLeave, ...rest
}: BoxProps) {
  const border = borderStyle ? BORDER_STYLE_MAP[borderStyle] : undefined
  return (
    <box
      {...(rest as Record<string, unknown>)}
      backgroundColor={toRenderableColor(backgroundColor)}
      border={borderSides ? ([...borderSides] as never) : Boolean(border)}
      borderColor={borderSides || border ? toRenderableColor(borderColor) : undefined}
      borderStyle={border}
      flexDirection={flexDirection ?? 'row'}
      flexGrow={flexGrow}
      flexShrink={flexShrink ?? (flexGrow ? undefined : 0)}
      onMouseDown={(onClick ?? rest.onMouseDown) as never}
      onMouseOut={onMouseLeave as never}
      onMouseOver={onMouseEnter as never}
    />
  )
}

export interface TextProps {
  children?: ReactNode; color?: string; dimColor?: boolean
  bold?: boolean; italic?: boolean; underline?: boolean; strikethrough?: boolean; inverse?: boolean; wrap?: TextWrap
}

export function Text({ children, color, dimColor, bold, italic, underline, strikethrough, inverse, wrap }: TextProps) {
  const attributes = bold || italic || underline || strikethrough || inverse || dimColor
    ? createTextAttributes({ bold, dim: dimColor, inverse, italic, strikethrough, underline })
    : undefined
  return (
    <text
      attributes={attributes}
      fg={toRenderableColor(color)}
      flexShrink={0}
      truncate={wrap === 'truncate-end' ? true : undefined}
      wrapMode={wrap === 'truncate-end' ? 'none' : wrap === 'wrap' || wrap === 'wrap-trim' ? 'word' : undefined}
    >
      {children}
    </text>
  )
}

export function Span({ children, color, dimColor, bold }: { children?: ReactNode; color?: string; dimColor?: boolean; bold?: boolean }) {
  const attributes = bold || dimColor ? createTextAttributes({ bold, dim: dimColor }) : undefined
  return <span attributes={attributes} fg={toRenderableColor(color)}>{children}</span>
}

export function NoSelect({ children, ...rest }: BoxProps) { return <Box {...rest}>{children}</Box> }
