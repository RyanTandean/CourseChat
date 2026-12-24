import type { MarkKind, Word } from './api'

export const KINDS: Record<MarkKind, string> = {
  important: 'Important', confusing: 'Confusing', excluded: 'Not on the exam',
}
export type Span = [first: number, last: number]
export interface Box { left: number; top: number; width: number; height: number }

const same = (a: string, b: string) => a.normalize('NFKC') === b.normalize('NFKC')

/** Find a mark's words again, nearest to where they were. Null if the page's text has changed. */
export function locate(words: Word[], quote: string, position: number): Span | null {
  const wanted = quote.split(/\s+/).filter(Boolean)
  if (!wanted.length) return null
  let best: Span | null = null
  for (let i = 0; i + wanted.length <= words.length; i++) {
    if (wanted.every((w, k) => same(words[i + k]![0], w)) && (!best || Math.abs(i - position) < Math.abs(best[0] - position))) {
      best = [i, i + wanted.length - 1]
    }
  }
  return best
}

export const quoteOf = (words: Word[], [first, last]: Span) => words.slice(first, last + 1).map((w) => w[0]).join(' ')

/** One box for each run of words on a line, as fractions of the page. */
export function boxes(words: Word[], [first, last]: Span): Box[] {
  const lines: [number, number, number, number][] = []
  for (const [, x0, y0, x1, y1] of words.slice(first, last + 1)) {
    const line = lines.at(-1)
    const overlap = line ? Math.min(line[3], y1) - Math.max(line[1], y0) : 0
    if (line && overlap > (y1 - y0) / 2 && x0 >= line[0]) {
      line[1] = Math.min(line[1], y0)
      line[2] = Math.max(line[2], x1)
      line[3] = Math.max(line[3], y1)
    } else {
      lines.push([x0, y0, x1, y1])
    }
  }
  return lines.map(([x0, y0, x1, y1]) => ({ left: x0, top: y0, width: x1 - x0, height: y1 - y0 }))
}

/** The words selected with the mouse, a finger or the keyboard, if any. */
export function selectedWords(layer: HTMLElement): Span | null {
  const selection = window.getSelection()
  if (!selection?.rangeCount || selection.isCollapsed) return null
  const range = selection.getRangeAt(0)
  if (!range.intersectsNode(layer)) return null
  let first = -1
  let last = -1
  layer.querySelectorAll<HTMLElement>('[data-word]').forEach((span) => {
    const text = span.firstChild
    if (!text || !range.intersectsNode(text)) return
    // touching only the edge of a word does not select it
    if (range.startContainer === text && range.startOffset >= text.textContent!.trimEnd().length) return
    if (range.endContainer === text && range.endOffset === 0) return
    const i = Number(span.dataset.word)
    if (first < 0) first = i
    last = i
  })
  return first < 0 ? null : [first, last]
}
