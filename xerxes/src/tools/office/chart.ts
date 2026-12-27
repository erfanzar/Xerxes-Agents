// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { DRAWING_NS, REL_NS, xmlText } from './package.js'

export const CHART_KINDS = ['column', 'stacked_column', 'bar', 'stacked_bar', 'line', 'area', 'pie', 'doughnut'] as const
export type ChartKind = (typeof CHART_KINDS)[number]
export interface ChartSeries { readonly name: string; readonly values: readonly (number | null)[] }
export interface ChartSpec {
  readonly kind: ChartKind; readonly categories: readonly string[]; readonly series: readonly ChartSeries[]
  readonly title?: string; readonly format?: string
}
/** Where the numbers live, as spreadsheet references such as Data!$B$2:$B$5. */
export interface ChartRefs { readonly categories: string; readonly name: (series: number) => string; readonly values: (series: number) => string }
export interface ChartLook {
  /** Fill for the series or slice at an index, as DrawingML such as <a:schemeClr val="accent1"/>. */
  readonly fill: (index: number) => string; readonly ink: string; readonly line: string
  /** Text size in hundredths of a point. */
  readonly size: number
  /** Relation id of the embedded workbook, when there is one. */
  readonly workbook?: string
}

export const CHART_TYPE = 'application/vnd.openxmlformats-officedocument.drawingml.chart+xml'
const CHART_NS = 'http://schemas.openxmlformats.org/drawingml/2006/chart'
const MAX_LABELLED = 12

/** A chart that Excel, PowerPoint, Keynote and Numbers draw themselves, so its numbers stay editable. */
export function chartXml(spec: ChartSpec, refs: ChartRefs, look: ChartLook): string {
  const { kind, categories, series } = spec, round = kind === 'pie' || kind === 'doughnut', format = xmlText(spec.format ?? 'General')
  const horizontal = kind === 'bar' || kind === 'stacked_bar', stacked = kind.startsWith('stacked'), lines = kind === 'line' || kind === 'area'
  const solid = (fill: string): string => `<a:solidFill>${fill}</a:solidFill>`
  const text = (size: number, bold = false, ink = look.ink): string => `<c:txPr><a:bodyPr/><a:lstStyle/><a:p><a:pPr><a:defRPr sz="${size}" b="${bold ? 1 : 0}">${solid(ink)}</a:defRPr></a:pPr><a:endParaRPr lang="en-US"/></a:p></c:txPr>`
  // Numbers sit on the marks when there are few enough to read; otherwise the axis carries them.
  const labelled = round || (!lines && !stacked && series.length * categories.length <= MAX_LABELLED) || (kind === 'line' && series.length === 1 && categories.length <= 8)
  const labels = (): string => {
    if (!labelled) return ''
    const place = round ? (kind === 'pie' ? '<c:dLblPos val="outEnd"/>' : '') : kind === 'line' ? '<c:dLblPos val="t"/>' : '<c:dLblPos val="outEnd"/>'
    return `<c:dLbls><c:numFmt formatCode="${round ? '0%' : format}" sourceLinked="0"/><c:spPr><a:noFill/><a:ln><a:noFill/></a:ln></c:spPr>${text(look.size, round, kind === 'doughnut' ? '<a:srgbClr val="FFFFFF"/>' : look.ink)}${place}<c:showLegendKey val="0"/><c:showVal val="${round ? 0 : 1}"/><c:showCatName val="0"/><c:showSerName val="0"/><c:showPercent val="${round ? 1 : 0}"/><c:showBubbleSize val="0"/></c:dLbls>`
  }
  const categoryXml = `<c:cat><c:strRef><c:f>${xmlText(refs.categories)}</c:f><c:strCache><c:ptCount val="${categories.length}"/>${categories.map((c, i) => `<c:pt idx="${i}"><c:v>${xmlText(c)}</c:v></c:pt>`).join('')}</c:strCache></c:strRef></c:cat>`
  const seriesXml = (s: ChartSeries, i: number): string => {
    const head = `<c:idx val="${i}"/><c:order val="${i}"/><c:tx><c:strRef><c:f>${xmlText(refs.name(i))}</c:f><c:strCache><c:ptCount val="1"/><c:pt idx="0"><c:v>${xmlText(s.name)}</c:v></c:pt></c:strCache></c:strRef></c:tx>`
    const values = `${categoryXml}<c:val><c:numRef><c:f>${xmlText(refs.values(i))}</c:f><c:numCache><c:formatCode>${format}</c:formatCode><c:ptCount val="${categories.length}"/>${categories.map((_, at) => { const v = s.values[at]; return v === null || v === undefined ? '' : `<c:pt idx="${at}"><c:v>${v}</c:v></c:pt>` }).join('')}</c:numCache></c:numRef></c:val>`
    if (round) {
      const slices = categories.map((_, at) => `<c:dPt><c:idx val="${at}"/><c:bubble3D val="0"/><c:spPr>${solid(look.fill(at))}<a:ln w="19050">${solid('<a:srgbClr val="FFFFFF"/>')}</a:ln></c:spPr></c:dPt>`).join('')
      return `<c:ser>${head}${slices}${labels()}${values}</c:ser>`
    }
    if (kind === 'line') return `<c:ser>${head}<c:spPr><a:ln w="28575" cap="rnd">${solid(look.fill(i))}<a:round/></a:ln></c:spPr><c:marker><c:symbol val="${categories.length <= MAX_LABELLED ? 'circle' : 'none'}"/>${categories.length <= MAX_LABELLED ? `<c:size val="6"/><c:spPr>${solid(look.fill(i))}<a:ln w="9525">${solid('<a:srgbClr val="FFFFFF"/>')}</a:ln></c:spPr>` : ''}</c:marker>${labels()}${values}<c:smooth val="0"/></c:ser>`
    return `<c:ser>${head}<c:spPr>${solid(look.fill(i))}${stacked || kind === 'area' ? `<a:ln w="9525">${solid('<a:srgbClr val="FFFFFF"/>')}</a:ln>` : ''}</c:spPr>${kind === 'area' ? '' : '<c:invertIfNegative val="0"/>'}${labels()}${values}</c:ser>`
  }
  const all = series.map(seriesXml).join(''), axes = '<c:axId val="111111111"/><c:axId val="222222222"/>'
  const plot = kind === 'pie' ? `<c:pieChart><c:varyColors val="1"/>${all}<c:firstSliceAng val="0"/></c:pieChart>`
    : kind === 'doughnut' ? `<c:doughnutChart><c:varyColors val="1"/>${all}<c:firstSliceAng val="0"/><c:holeSize val="58"/></c:doughnutChart>`
    : kind === 'line' ? `<c:lineChart><c:grouping val="standard"/><c:varyColors val="0"/>${all}<c:marker val="1"/>${axes}</c:lineChart>`
    : kind === 'area' ? `<c:areaChart><c:grouping val="${series.length > 1 ? 'stacked' : 'standard'}"/><c:varyColors val="0"/>${all}${axes}</c:areaChart>`
    : `<c:barChart><c:barDir val="${horizontal ? 'bar' : 'col'}"/><c:grouping val="${stacked ? 'stacked' : 'clustered'}"/><c:varyColors val="0"/>${all}<c:gapWidth val="${series.length > 1 && !stacked ? 60 : 45}"/>${stacked ? '<c:overlap val="100"/>' : ''}${axes}</c:barChart>`
  const quiet = `<c:spPr><a:ln w="9525">${solid(look.line)}</a:ln></c:spPr>`
  // Labels on every mark make the value axis and its lines repeat the same numbers.
  const bare = labelled && !lines
  const axisXml = round ? '' : `<c:catAx><c:axId val="111111111"/><c:scaling><c:orientation val="${horizontal ? 'maxMin' : 'minMax'}"/></c:scaling><c:delete val="0"/><c:axPos val="${horizontal ? 'l' : 'b'}"/><c:numFmt formatCode="General" sourceLinked="0"/><c:majorTickMark val="none"/><c:minorTickMark val="none"/><c:tickLblPos val="low"/>${quiet}${text(look.size)}<c:crossAx val="222222222"/><c:crosses val="autoZero"/><c:auto val="0"/><c:lblAlgn val="ctr"/><c:lblOffset val="100"/><c:noMultiLvlLbl val="0"/></c:catAx><c:valAx><c:axId val="222222222"/><c:scaling><c:orientation val="minMax"/></c:scaling><c:delete val="${bare ? 1 : 0}"/><c:axPos val="${horizontal ? 'b' : 'l'}"/>${bare ? '' : `<c:majorGridlines>${quiet}</c:majorGridlines>`}<c:numFmt formatCode="${format}" sourceLinked="0"/><c:majorTickMark val="none"/><c:minorTickMark val="none"/><c:tickLblPos val="nextTo"/><c:spPr><a:ln><a:noFill/></a:ln></c:spPr>${text(look.size)}<c:crossAx val="111111111"/><c:crosses val="${horizontal ? 'max' : 'autoZero'}"/><c:crossBetween val="${kind === 'area' ? 'midCat' : 'between'}"/></c:valAx>`
  const title = spec.title ? `<c:title><c:tx><c:rich><a:bodyPr/><a:lstStyle/><a:p><a:pPr><a:defRPr sz="${look.size + 200}" b="1">${solid(look.ink)}</a:defRPr></a:pPr><a:r><a:rPr lang="en-US" sz="${look.size + 200}" b="1">${solid(look.ink)}</a:rPr><a:t>${xmlText(spec.title)}</a:t></a:r></a:p></c:rich></c:tx><c:overlay val="0"/></c:title>` : ''
  const legend = round || series.length > 1 ? `<c:legend><c:legendPos val="${round ? 'r' : 't'}"/><c:overlay val="0"/>${text(look.size)}</c:legend>` : ''
  return `<c:chartSpace xmlns:c="${CHART_NS}" xmlns:a="${DRAWING_NS}" xmlns:r="${REL_NS}"><c:roundedCorners val="0"/><c:chart>${title}<c:autoTitleDeleted val="${spec.title ? 0 : 1}"/><c:plotArea><c:layout/>${plot}${axisXml}</c:plotArea>${legend}<c:plotVisOnly val="1"/><c:dispBlanksAs val="gap"/></c:chart><c:spPr><a:noFill/><a:ln><a:noFill/></a:ln></c:spPr>${look.workbook ? `<c:externalData r:id="${look.workbook}"><c:autoUpdate val="0"/></c:externalData>` : ''}</c:chartSpace>`
}

export const chartFrame = (relation: string): string =>
  `<a:graphic><a:graphicData uri="${CHART_NS}"><c:chart xmlns:c="${CHART_NS}" xmlns:r="${REL_NS}" r:id="${relation}"/></a:graphicData></a:graphic>`
