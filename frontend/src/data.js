// Helpers for public/data.json, which is written by bin\demo.exe export.

export function parseCsv(text = '') {
  return text.trim().split('\n').map((line) => line.split(','))
}

// Rows of one results/rf CSV file (without the header row).
export function csvRows(data, file) {
  return parseCsv(data.files[file]).slice(1)
}

export const pct = (v, digits = 1) => (100 * Number(v)).toFixed(digits)

// Adds the final labels of the cascade to every window:
// fall detector first; the activity model is only asked when no fall is detected.
export function prepare(data) {
  for (const w of data.windows) {
    w.trueLabel = w.isFall ? 'Fall' : w.cls
    w.predLabel = w.fall ? 'Fall' : data.activities[w.act]
    w.ok = w.trueLabel === w.predLabel
    w.conf = w.fall ? w.pFall : w.probs[w.act]
  }
  return data
}

// Summary numbers of a set of windows.
export function stats(windows) {
  const falls = windows.filter((w) => w.isFall)
  const adl = windows.filter((w) => !w.isFall)
  return {
    n: windows.length,
    correct: windows.filter((w) => w.ok).length,
    falls: falls.length,
    detected: falls.filter((w) => w.fall).length,
    adl: adl.length,
    falseAlarms: adl.filter((w) => w.fall).length,
    adlCorrect: adl.filter((w) => w.ok).length,
  }
}
