import Markdown from 'react-markdown'
import rehypeKatex from 'rehype-katex'
import remarkMath from 'remark-math'

/** The model writes \( \) and \[ \]. remark-math reads $$, and single $ stays a dollar sign. */
export function toMath(text: string): string {
  return text
    .replace(/<br\s*\/?>/g, '\n')
    .replace(/\\\[([\s\S]+?)\\\]/g, (_, maths: string) => ['', '$$', maths.trim(), '$$', ''].join('\n'))
    .replace(/\\\(([\s\S]+?)\\\)/g, (_, maths: string) => `$$${maths.trim()}$$`)
}

/** Markdown with maths. Pictures are not loaded, because their address could leak data. */
export function Text({ children, inline = false }: { children: string; inline?: boolean }) {
  const content = (
    <Markdown
      remarkPlugins={[[remarkMath, { singleDollarTextMath: false }]]}
      rehypePlugins={[[rehypeKatex, { throwOnError: false, errorColor: 'currentColor' }]]}
      disallowedElements={['img']}
      components={{
        a: ({ children: label, href }) => <a href={href} target="_blank" rel="noreferrer noopener">{label}</a>,
        ...(inline ? { p: ({ children: words }) => <>{words}</> } : {}),
      }}
    >
      {toMath(children)}
    </Markdown>
  )
  return inline ? <span className="text">{content}</span> : <div className="text">{content}</div>
}
