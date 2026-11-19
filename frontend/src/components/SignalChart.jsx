// The 3 s accelerometer window: x, y, z and the magnitude, as SVG lines.
// With `animate`, the lines are drawn from left to right (like a live recording).

const W = 640
const H = 230
const PAD = { left: 40, right: 12, top: 22, bottom: 28 }
const SERIES = [
  { key: 'x', label: 'x', className: 'stroke-sky-500' },
  { key: 'y', label: 'y', className: 'stroke-amber-500' },
  { key: 'z', label: 'z', className: 'stroke-emerald-500' },
  { key: 'mag', label: '|a|', className: 'stroke-slate-400 dark:stroke-slate-500', dashed: true },
]

export default function SignalChart({ window: w, showMagnitude, animate, drawKey }) {
  const mag = w.x.map((_, i) => Math.hypot(w.x[i], w.y[i], w.z[i]))
  const data = { x: w.x, y: w.y, z: w.z, mag }
  const shown = SERIES.filter((s) => s.key !== 'mag' || showMagnitude)
  const all = shown.flatMap((s) => data[s.key])
  const lo = Math.floor(Math.min(...all) / 5) * 5
  const hi = Math.ceil(Math.max(...all) / 5) * 5
  const n = w.x.length
  const px = (i) => PAD.left + (i / (n - 1)) * (W - PAD.left - PAD.right)
  const py = (v) => PAD.top + ((hi - v) / (hi - lo || 1)) * (H - PAD.top - PAD.bottom)
  const yTicks = []
  const step = hi - lo > 40 ? 10 : 5
  for (let v = lo; v <= hi; v += step) yTicks.push(v)

  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="accelerometer signal">
        {yTicks.map((v) => (
          <g key={v}>
            <line x1={PAD.left} x2={W - PAD.right} y1={py(v)} y2={py(v)} className="stroke-slate-200 dark:stroke-slate-800" />
            <text x={PAD.left - 6} y={py(v) + 4} textAnchor="end" className="fill-slate-500 text-[10px]">
              {v}
            </text>
          </g>
        ))}
        {[0, 1, 2, 3].map((s) => (
          <text key={s} x={px((s * 50 * (n - 1)) / 150)} y={H - 8} textAnchor="middle" className="fill-slate-500 text-[10px]">
            {s} s
          </text>
        ))}
        <text x={PAD.left - 6} y={10} textAnchor="end" className="fill-slate-500 text-[10px]">m/s²</text>
        <g key={`${w.row}-${drawKey}`}>
          {shown.map((s) => (
            <path
              key={s.key}
              d={data[s.key].map((v, i) => `${i ? 'L' : 'M'}${px(i).toFixed(1)},${py(v).toFixed(1)}`).join('')}
              pathLength="1"
              fill="none"
              strokeWidth={s.dashed ? 1.5 : 1.8}
              strokeDasharray={s.dashed ? undefined : 1}
              className={`${s.className} ${animate && !s.dashed ? 'animate-draw' : ''}`}
              style={s.dashed ? { strokeDasharray: '4 3' } : undefined}
            />
          ))}
        </g>
      </svg>
      <div className="mt-1 flex flex-wrap gap-4 text-xs text-slate-600 dark:text-slate-400">
        {shown.map((s) => (
          <span key={s.key} className="flex items-center gap-1.5">
            <svg width="18" height="6">
              <line x1="0" x2="18" y1="3" y2="3" strokeWidth="2" className={s.className} strokeDasharray={s.dashed ? '4 3' : undefined} />
            </svg>
            {s.label}
          </span>
        ))}
      </div>
    </div>
  )
}
