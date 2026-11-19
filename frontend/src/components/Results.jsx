import { useState } from 'react'
import { csvRows, parseCsv, pct } from '../data.js'
import { Card, Select, Stat } from './ui.jsx'

const VARIANTS = ['raw', 'features']
const TASKS = { A: '9 daily activities', B: 'fall vs. no fall' }

export default function Results({ data }) {
  // summary row: model,task,folds,acc_m,acc_s,f1_m,f1_s,fall_m,fall_s,train,pred
  const summary = (v, t) => csvRows(data, `${v}_task${t}_summary.csv`)[0]
  const timing = (v, t) => csvRows(data, `${v}_task${t}_timing.csv`)[0] // repeats,train_med,pred_med,...
  const fe = (t) => csvRows(data, `feature_extraction_task${t}_timing.csv`)[0]
  const fA = summary('features', 'A')
  const fB = summary('features', 'B')

  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <Card><Stat label="Falls detected" value={`${pct(fB[7])}%`} sub="fall recall, RF (features), 5-fold CV" tone="good" /></Card>
        <Card><Stat label="Fall vs. no fall" value={`${pct(fB[5])}%`} sub="macro F1, RF (features)" /></Card>
        <Card><Stat label="9 activities" value={`${pct(fA[5])}%`} sub="macro F1, RF (features)" /></Card>
        <Card><Stat label="9 activities" value={`${pct(fA[3])}%`} sub="accuracy, RF (features)" /></Card>
      </div>

      <Card title="Raw readings vs. features (subject-wise 5-fold cross-validation)">
        <div className="overflow-x-auto">
          <table className="w-full text-sm tabular-nums">
            <thead>
              <tr className="border-b border-slate-200 text-left text-xs text-slate-500 dark:border-slate-800">
                <th className="py-2 pr-4 font-medium">Task</th>
                <th className="py-2 pr-4 font-medium">Input</th>
                <th className="py-2 pr-4 text-right font-medium">Accuracy</th>
                <th className="py-2 pr-4 text-right font-medium">Macro F1</th>
                <th className="py-2 pr-4 text-right font-medium">Fall recall</th>
                <th className="py-2 pr-4 text-right font-medium">Train (s)</th>
                <th className="py-2 text-right font-medium">Predict (µs/window)</th>
              </tr>
            </thead>
            <tbody>
              {['A', 'B'].map((t) =>
                VARIANTS.map((v) => {
                  const s = summary(v, t)
                  const tm = timing(v, t)
                  const best = Number(s[5]) >= Number(summary(v === 'raw' ? 'features' : 'raw', t)[5])
                  return (
                    <tr key={t + v} className="border-b border-slate-100 dark:border-slate-800">
                      <td className="py-2 pr-4">{t}: {TASKS[t]}</td>
                      <td className="py-2 pr-4">{v === 'raw' ? '453 raw readings' : '28 features'}</td>
                      <td className="py-2 pr-4 text-right">{pct(s[3])} ± {pct(s[4])}</td>
                      <td className={`py-2 pr-4 text-right ${best ? 'font-bold' : ''}`}>{pct(s[5])} ± {pct(s[6])}</td>
                      <td className="py-2 pr-4 text-right">{t === 'B' ? `${pct(s[7])} ± ${pct(s[8])}` : '–'}</td>
                      <td className="py-2 pr-4 text-right">{tm ? Number(tm[1]).toFixed(1) : '–'}</td>
                      <td className="py-2 text-right">
                        {tm ? Number(tm[2]).toFixed(1) : '–'}
                        {v === 'features' && fe(t) && <span className="text-slate-500"> + {Number(fe(t)[2]).toFixed(0)}</span>}
                      </td>
                    </tr>
                  )
                }),
              )}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-slate-500">
          Mean ± std over 5 folds; each fold tests 6 subjects the model never saw. Times: median of 5 runs on
          fold 25-30, pinned to the CPU&apos;s performance cores. "+ n" = time to compute the 28 features.
        </p>
      </Card>

      <div className="grid gap-4 xl:grid-cols-2">
        <ConfusionMatrix data={data} />
        <PerClass data={data} />
      </div>
      <PerFold data={data} />
    </div>
  )
}

function ConfusionMatrix({ data }) {
  const [task, setTask] = useState('A')
  const [variant, setVariant] = useState('features')
  const rows = parseCsv(data.files[`${variant}_task${task}_confusion.csv`])
  const names = rows[0].slice(1)
  const m = rows.slice(1).map((r) => r.slice(1).map(Number))
  const short = (n) => (n.length > 9 ? n.replace('StandingUp', 'StUp').replace('LyingDown', 'LyDn').replace('SittingDown', 'SitDn').replace('Going', '') : n)

  return (
    <Card
      title="Confusion matrix (all 5 folds)"
      right={
        <div className="flex gap-2">
          <Select label="" value={task} onChange={setTask} options={[{ value: 'A', label: 'Task A' }, { value: 'B', label: 'Task B' }]} />
          <Select label="" value={variant} onChange={setVariant} options={VARIANTS.map((v) => ({ value: v, label: v }))} />
        </div>
      }
    >
      <div className="overflow-x-auto">
        <table className="text-xs tabular-nums">
          <thead>
            <tr>
              <th className="p-1 text-left font-normal text-slate-500">true ↓ / predicted →</th>
              {names.map((n) => <th key={n} className="p-1 font-medium text-slate-600 dark:text-slate-400">{short(n)}</th>)}
            </tr>
          </thead>
          <tbody>
            {m.map((r, i) => {
              const total = r.reduce((a, b) => a + b, 0)
              return (
                <tr key={names[i]}>
                  <th className="p-1 text-left font-medium text-slate-600 dark:text-slate-400">{names[i]}</th>
                  {r.map((v, j) => {
                    const share = total ? v / total : 0
                    const color = i === j ? '16,185,129' : '239,68,68'
                    return (
                      <td
                        key={j}
                        title={`${names[i]} → ${names[j]}: ${v} (${(100 * share).toFixed(1)}% of ${names[i]})`}
                        className="min-w-10 p-1 text-center"
                        style={{ background: `rgba(${color},${Math.min(0.85, share * 1.2)})`, color: share > 0.45 ? 'white' : undefined }}
                      >
                        {v}
                      </td>
                    )
                  })}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-xs text-slate-500">Green = correct, red = mistakes; colour strength = share of the true class.</p>
    </Card>
  )
}

function PerClass({ data }) {
  const [task, setTask] = useState('A')
  const raw = csvRows(data, `raw_task${task}_perclass.csv`) // class,precision,recall,f1,support
  const feat = csvRows(data, `features_task${task}_perclass.csv`)
  return (
    <Card
      title="F1 per class (all 5 folds)"
      right={<Select label="" value={task} onChange={setTask} options={[{ value: 'A', label: 'Task A' }, { value: 'B', label: 'Task B' }]} />}
    >
      <div className="space-y-2">
        {raw.map((r, i) => (
          <div key={r[0]} className="text-xs">
            <div className="mb-0.5 flex justify-between">
              <span className="font-medium">{r[0]}</span>
              <span className="text-slate-500">{r[4]} windows</span>
            </div>
            {[['raw', r, 'bg-slate-400 dark:bg-slate-500'], ['features', feat[i], 'bg-sky-500']].map(([label, row, color]) => (
              <div key={label} className="flex items-center gap-2">
                <span className="w-14 text-slate-500">{label}</span>
                <div className="h-2.5 flex-1 rounded bg-slate-100 dark:bg-slate-800">
                  <div className={`h-full rounded ${color}`} style={{ width: `${pct(row[3])}%` }} />
                </div>
                <span className="w-10 text-right tabular-nums">{pct(row[3])}</span>
              </div>
            ))}
          </div>
        ))}
      </div>
    </Card>
  )
}

function PerFold({ data }) {
  const get = (v, t) => csvRows(data, `${v}_task${t}_folds.csv`) // test_subjects,acc,f1,fall_recall,...,params
  const trees = (row) => row[6].split(' ')[0].replace('trees=', '')
  const folds = get('raw', 'A').map((r) => r[0])
  return (
    <Card title="Macro F1 per test fold (which 6 people are tested matters a lot)">
      <div className="overflow-x-auto">
        <table className="w-full text-sm tabular-nums">
          <thead>
            <tr className="border-b border-slate-200 text-left text-xs text-slate-500 dark:border-slate-800">
              <th className="py-2 pr-4 font-medium">Test subjects</th>
              {['A', 'B'].flatMap((t) => VARIANTS.map((v) => (
                <th key={t + v} className="py-2 pr-4 text-right font-medium">Task {t} {v} <span className="font-normal">(trees)</span></th>
              )))}
            </tr>
          </thead>
          <tbody>
            {folds.map((f, i) => (
              <tr key={f} className="border-b border-slate-100 dark:border-slate-800">
                <td className="py-2 pr-4">{f}</td>
                {['A', 'B'].flatMap((t) => VARIANTS.map((v) => {
                  const row = get(v, t)[i]
                  return (
                    <td key={t + v} className="py-2 pr-4 text-right">
                      {pct(row[2])} <span className="text-xs text-slate-500">({trees(row)})</span>
                    </td>
                  )
                }))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}
