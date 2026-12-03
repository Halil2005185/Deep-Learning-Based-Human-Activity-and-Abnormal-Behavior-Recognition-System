import { useEffect, useMemo, useRef, useState } from 'react'
import { stats } from '../data.js'
import SignalChart from './SignalChart.jsx'
import { Bar, Card, Select, Stat } from './ui.jsx'

// The steps the demo goes through for every window (the same order as demo.exe).
const STEPS = [
  { id: 'signal', title: 'Signal', text: '3 s window, 151 samples × x, y, z' },
  { id: 'features', title: 'Features', text: '28 numbers: 7 per x, y, z, |a|' },
  { id: 'fall', title: 'Fall detector', text: 'Random Forest, task B' },
  { id: 'activity', title: 'Activity model', text: 'Random Forest, task A' },
]
const ORDER = { signal: 0, features: 1, fall: 2, activity: 3, done: 4 }
const DURATION = { signal: 1000, features: 700, fall: 700, activity: 700 } // ms at speed 1
const FALL_CLASSES = ['FallingForw', 'FallingRight', 'FallingBack', 'HittingObstacle',
  'FallingWithPS', 'FallingBackSC', 'Syncope', 'FallingLeft']

export default function LiveDemo({ data }) {
  const [subject, setSubject] = useState('all')
  const [cls, setCls] = useState('all')
  const [onlyErrors, setOnlyErrors] = useState(false)
  const [index, setIndex] = useState(0)
  const [phase, setPhase] = useState('signal')
  const [run, setRun] = useState(0) // increases on every (re)start of the pipeline animation
  const [animate, setAnimate] = useState(true)
  const [streaming, setStreaming] = useState(false)
  const [speed, setSpeed] = useState('1')
  const [showMagnitude, setShowMagnitude] = useState(true)
  const listRef = useRef(null)

  const filtered = useMemo(
    () =>
      data.windows.filter(
        (w) =>
          (subject === 'all' || w.subject === Number(subject)) &&
          (cls === 'all' || (cls === 'falls' ? w.isFall : cls === 'adl' ? !w.isFall : w.cls === cls)) &&
          (!onlyErrors || !w.ok),
      ),
    [data, subject, cls, onlyErrors],
  )
  const s = useMemo(() => stats(filtered), [filtered])
  const w = filtered[Math.min(index, filtered.length - 1)]

  // New filter -> back to the first window.
  useEffect(() => setIndex(0), [subject, cls, onlyErrors])

  // New window -> start the pipeline again.
  useEffect(() => {
    setPhase(animate ? 'signal' : 'done')
    setRun((r) => r + 1)
  }, [w, animate])

  // Advance through the steps; when streaming, go to the next window at the end.
  useEffect(() => {
    if (!w) return
    const k = Number(speed)
    if (phase === 'done') {
      if (!streaming) return
      const t = setTimeout(() => setIndex((i) => (i + 1) % filtered.length), 1600 / k)
      return () => clearTimeout(t)
    }
    const next = { signal: 'features', features: 'fall', fall: w.fall ? 'done' : 'activity', activity: 'done' }[phase]
    const t = setTimeout(() => setPhase(next), DURATION[phase] / k)
    return () => clearTimeout(t)
  }, [phase, run, streaming, speed, w, filtered.length])

  // Keep the selected row visible in the list.
  useEffect(() => {
    listRef.current?.querySelector('[data-selected="true"]')?.scrollIntoView({ block: 'nearest' })
  }, [index, filtered])

  // Arrow keys: previous / next window.
  useEffect(() => {
    const onKey = (e) => {
      if (e.target.tagName === 'SELECT') return
      if (e.key === 'ArrowRight') setIndex((i) => Math.min(i + 1, filtered.length - 1))
      if (e.key === 'ArrowLeft') setIndex((i) => Math.max(i - 1, 0))
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [filtered.length])

  const reached = (p) => ORDER[phase] >= ORDER[p]
  const classOptions = [
    { value: 'all', label: 'All windows' },
    { value: 'falls', label: 'All falls' },
    { value: 'adl', label: 'All daily activities' },
    ...data.activities.map((a) => ({ value: a, label: a })),
    ...FALL_CLASSES.map((a) => ({ value: a, label: `${a} (fall)` })),
  ]

  return (
    <div className="grid gap-4 lg:grid-cols-[320px_1fr]">
      {/* Left: filters, summary and the list of windows */}
      <div className="flex flex-col gap-4">
        <Card title="Choose windows">
          <div className="grid grid-cols-2 gap-3">
            <Select
              label="Subject"
              value={subject}
              onChange={setSubject}
              options={[{ value: 'all', label: '25-30' }, ...[25, 26, 27, 28, 29, 30].map((n) => ({ value: String(n), label: String(n) }))]}
            />
            <Select label="True class" value={cls} onChange={setCls} options={classOptions} />
          </div>
          <label className="mt-3 flex items-center gap-2 text-sm">
            <input type="checkbox" checked={onlyErrors} onChange={(e) => setOnlyErrors(e.target.checked)} />
            Only mistakes
          </label>
          <div className="mt-4 grid grid-cols-2 gap-3 border-t border-slate-200 pt-3 dark:border-slate-800">
            <Stat label="Correct" value={s.n ? `${((100 * s.correct) / s.n).toFixed(1)}%` : '–'} sub={`${s.correct} of ${s.n} windows`} />
            <Stat
              label="Falls detected"
              value={s.falls ? `${s.detected}/${s.falls}` : '–'}
              sub={`${s.falseAlarms} false alarm${s.falseAlarms === 1 ? '' : 's'}`}
              tone={s.detected === s.falls ? 'good' : 'default'}
            />
          </div>
        </Card>

        <Card title={`Windows (${filtered.length})`} className="flex min-h-0 flex-col">
          <div ref={listRef} className="max-h-[420px] overflow-y-auto pr-1">
            {filtered.map((x, i) => (
              <button
                key={x.row}
                data-selected={x === w}
                onClick={() => setIndex(i)}
                className={`flex w-full items-center gap-2 rounded px-2 py-1 text-left text-xs ${
                  x === w ? 'bg-sky-100 dark:bg-sky-900/50' : 'hover:bg-slate-100 dark:hover:bg-slate-800'
                }`}
              >
                <span className={x.ok ? 'text-emerald-600' : 'text-red-600'}>{x.ok ? '✓' : '✗'}</span>
                <span className="w-12 tabular-nums text-slate-500">#{x.row}</span>
                <span className="w-6 tabular-nums text-slate-500">s{x.subject}</span>
                <span className="flex-1 truncate">{x.cls}</span>
                <span className={`truncate ${x.fall ? 'font-semibold text-red-600' : 'text-slate-500'}`}>
                  {x.predLabel}
                </span>
              </button>
            ))}
            {!filtered.length && <p className="p-2 text-sm text-slate-500">No windows match.</p>}
          </div>
        </Card>
      </div>

      {/* Right: what happens with the selected window */}
      {w ? (
        <div className="flex flex-col gap-4">
          <Card>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="text-xs text-slate-500">
                  Row {w.row} · subject {w.subject} · trial {w.trial} · window {Math.min(index, filtered.length - 1) + 1} of {filtered.length}
                </div>
                <div className="mt-1 text-lg font-semibold">
                  True activity: {w.cls}{' '}
                  <span className={`ml-1 rounded px-1.5 py-0.5 text-xs font-medium ${w.isFall ? 'bg-red-100 text-red-700 dark:bg-red-950 dark:text-red-300' : 'bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300'}`}>
                    {w.isFall ? 'fall' : 'daily activity'}
                  </span>
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <Button onClick={() => setIndex((i) => Math.max(i - 1, 0))}>◀ Prev</Button>
                <Button onClick={() => setIndex((i) => Math.min(i + 1, filtered.length - 1))}>Next ▶</Button>
                <Button onClick={() => { setPhase(animate ? 'signal' : 'done'); setRun((r) => r + 1) }}>↻ Replay</Button>
                <Button primary onClick={() => setStreaming((v) => !v)}>{streaming ? '■ Stop stream' : '▶ Stream'}</Button>
                <select value={speed} onChange={(e) => setSpeed(e.target.value)} className="rounded-md border border-slate-300 bg-white px-1.5 py-1.5 text-sm dark:border-slate-700 dark:bg-slate-950" aria-label="speed">
                  {['0.5', '1', '2', '4'].map((v) => <option key={v} value={v}>{v}×</option>)}
                </select>
              </div>
            </div>
            <div className="mt-2 flex gap-4 text-xs text-slate-600 dark:text-slate-400">
              <label className="flex items-center gap-1.5"><input type="checkbox" checked={animate} onChange={(e) => setAnimate(e.target.checked)} />Animate steps</label>
              <label className="flex items-center gap-1.5"><input type="checkbox" checked={showMagnitude} onChange={(e) => setShowMagnitude(e.target.checked)} />Show magnitude |a|</label>
              <span className="hidden sm:inline">← → keys: previous / next</span>
            </div>
          </Card>

          <Pipeline phase={phase} fall={w.fall} />

          <Verdict w={w} done={phase === 'done'} />

          <Card title="1 · Accelerometer signal">
            <SignalChart window={w} showMagnitude={showMagnitude} animate={animate} drawKey={run} />
          </Card>

          <div className="grid gap-4 xl:grid-cols-2">
            <Card title="2 · The 28 features the forests see">
              {reached('features') ? <FeatureTable data={data} w={w} /> : <Waiting />}
            </Card>
            <div className="flex flex-col gap-4">
              <Card title={`3 · Fall detector (${data.trees.B} trees)`}>
                {reached('fall') ? (
                  <div className="space-y-2">
                    <Bar label="Fall" value={w.pFall} highlight={w.fall} color="bg-red-500" />
                    <Bar label="No fall" value={1 - w.pFall} highlight={!w.fall} color="bg-emerald-500" />
                    <p className="text-xs text-slate-500">
                      Probability of each answer, averaged over all trees. The answer with the higher probability wins.
                    </p>
                  </div>
                ) : <Waiting />}
              </Card>
              <Card title={`4 · Activity model (${data.trees.A} trees)`}>
                {w.fall && reached('done') ? (
                  <p className="text-sm text-slate-500">Skipped: the fall detector already raised an alarm.</p>
                ) : reached('activity') ? (
                  <div className="space-y-1.5">
                    {data.activities.map((a, i) => (
                      <Bar key={a} label={a} value={w.probs[i]} highlight={i === w.act} color={i === w.act ? 'bg-sky-500' : 'bg-slate-400 dark:bg-slate-600'} note={a === w.cls ? '← true' : ''} />
                    ))}
                  </div>
                ) : <Waiting />}
              </Card>
            </div>
          </div>
        </div>
      ) : (
        <Card><p className="text-sm text-slate-500">Choose other filters to see a window.</p></Card>
      )}
    </div>
  )
}

function Button({ children, onClick, primary = false }) {
  return (
    <button
      onClick={onClick}
      className={`rounded-md px-3 py-1.5 text-sm font-medium transition ${
        primary
          ? 'bg-sky-600 text-white hover:bg-sky-700'
          : 'border border-slate-300 bg-white hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:hover:bg-slate-800'
      }`}
    >
      {children}
    </button>
  )
}

function Waiting() {
  return <p className="text-sm text-slate-400">waiting for the previous step…</p>
}

// The four steps; the current one is highlighted, finished ones get a check mark.
function Pipeline({ phase, fall }) {
  return (
    <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
      {STEPS.map((step, i) => {
        const skipped = step.id === 'activity' && fall && phase === 'done'
        const active = phase === step.id
        const done = !skipped && ORDER[phase] > ORDER[step.id]
        return (
          <div
            key={step.id}
            className={`rounded-lg border p-3 text-xs transition ${
              active
                ? 'border-sky-500 bg-sky-50 ring-2 ring-sky-500/30 dark:bg-sky-950/50'
                : done
                  ? 'border-emerald-300 bg-emerald-50 dark:border-emerald-800 dark:bg-emerald-950/30'
                  : 'border-slate-200 bg-white opacity-60 dark:border-slate-800 dark:bg-slate-900'
            }`}
          >
            <div className="font-semibold">
              {done ? '✓' : active ? '●' : skipped ? '–' : i + 1} {step.title}
            </div>
            <div className="mt-0.5 text-slate-500">{skipped ? 'skipped (fall detected)' : step.text}</div>
          </div>
        )
      })}
    </div>
  )
}

// Final answer: FALL ALERT or the activity, and whether it matches the truth.
function Verdict({ w, done }) {
  if (!done)
    return (
      <div className="rounded-xl border border-dashed border-slate-300 p-5 text-center text-sm text-slate-500 dark:border-slate-700">
        Analysing the window…
      </div>
    )
  return (
    <div
      className={`flex flex-wrap items-center justify-between gap-3 rounded-xl p-5 ${
        w.fall ? 'animate-pulse bg-red-600 text-white' : 'border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900'
      }`}
    >
      <div>
        <div className={`text-xs font-medium uppercase tracking-wide ${w.fall ? 'text-red-100' : 'text-slate-500'}`}>Prediction</div>
        <div className="text-2xl font-bold">{w.fall ? '⚠ FALL ALERT' : w.predLabel}</div>
        <div className={`text-sm ${w.fall ? 'text-red-100' : 'text-slate-500'}`}>confidence {(100 * w.conf).toFixed(1)}% (average over the trees)</div>
      </div>
      <div
        className={`rounded-lg px-3 py-2 text-sm font-semibold ${
          w.ok
            ? w.fall ? 'bg-white/20' : 'bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300'
            : w.fall ? 'bg-white/20' : 'bg-red-100 text-red-800 dark:bg-red-950 dark:text-red-300'
        }`}
      >
        {w.ok ? '✓ correct' : `✗ wrong: the true class is ${w.cls}`}
      </div>
    </div>
  )
}

function FeatureTable({ data, w }) {
  const signals = ['x', 'y', 'z', 'mag']
  const kinds = ['mean', 'std', 'min', 'max', 'energy', 'domfreq', 'spec_entropy']
  const labels = { mean: 'mean', std: 'std', min: 'min', max: 'max', energy: 'energy', domfreq: 'dominant freq (Hz)', spec_entropy: 'spectral entropy' }
  return (
    <table className="w-full text-xs tabular-nums">
      <thead>
        <tr className="text-slate-500">
          <th className="py-1 text-left font-medium"></th>
          {signals.map((s) => <th key={s} className="py-1 text-right font-medium">{s === 'mag' ? '|a|' : s}</th>)}
        </tr>
      </thead>
      <tbody>
        {kinds.map((k, f) => (
          <tr key={k} className="border-t border-slate-100 dark:border-slate-800">
            <td className="py-1 text-slate-600 dark:text-slate-400">{labels[k]}</td>
            {signals.map((s, a) => (
              <td key={s} className="py-1 text-right">{w.feat[7 * a + f].toFixed(2)}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  )
}
