// Small shared building blocks.

export function Card({ title, right, children, className = '' }) {
  return (
    <section
      className={`rounded-xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900 ${className}`}
    >
      {(title || right) && (
        <div className="mb-3 flex items-center justify-between gap-2">
          {title && <h2 className="text-sm font-semibold text-slate-700 dark:text-slate-200">{title}</h2>}
          {right}
        </div>
      )}
      {children}
    </section>
  )
}

export function Stat({ label, value, sub, tone = 'default' }) {
  const tones = {
    default: 'text-slate-900 dark:text-slate-100',
    good: 'text-emerald-600 dark:text-emerald-400',
    bad: 'text-red-600 dark:text-red-400',
  }
  return (
    <div>
      <div className="text-xs font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">{label}</div>
      <div className={`mt-1 text-2xl font-bold tabular-nums ${tones[tone]}`}>{value}</div>
      {sub && <div className="text-xs text-slate-500 dark:text-slate-400">{sub}</div>}
    </div>
  )
}

// Horizontal bar with a label and a percentage.
export function Bar({ label, value, highlight = false, color = 'bg-sky-500', note }) {
  return (
    <div className="flex items-center gap-2 text-xs">
      <div className={`w-28 shrink-0 truncate ${highlight ? 'font-semibold' : 'text-slate-600 dark:text-slate-400'}`}>
        {label}
      </div>
      <div className="h-3 flex-1 overflow-hidden rounded bg-slate-100 dark:bg-slate-800">
        <div className={`h-full rounded ${color} transition-all duration-500`} style={{ width: `${100 * value}%` }} />
      </div>
      <div className="w-12 shrink-0 text-right tabular-nums">{(100 * value).toFixed(1)}%</div>
      {note !== undefined && <div className="w-14 shrink-0 text-[10px] text-slate-500">{note}</div>}
    </div>
  )
}

export function Select({ label, value, onChange, options }) {
  return (
    <label className="flex flex-col gap-1 text-xs font-medium text-slate-600 dark:text-slate-400">
      {label}
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="rounded-md border border-slate-300 bg-white px-2 py-1.5 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
      >
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  )
}
