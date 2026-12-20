// Sex labels in TCGA-KIRC: label errors or Y-chromosome loss?
// Real data (not simulated): TCGA-KIRC expression and clinical data from the UCSC Xena TCGA hub,
// cut down by data-prep/prepare_kirc.py.
import {useEffect, useMemo, useRef, useState} from 'react';
import type {MouseEvent as ReactMouseEvent} from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  useXAxisInverseScale,
  useYAxisInverseScale,
} from 'recharts';
import rawRows from './kirc_sex.json';
import {Background, Cite, References} from './Background';

type Row = {
  sample: string;
  patient: string;
  tissue: 'normal' | 'tumour';
  recordedSex: 'male' | 'female';
  xist: number;
  yScore: number;
  // Tumours only (null when missing), for the exploratory DNA checks:
  cnY?: number | null; // copy number of chrY, mean log2 ratio (SNP6 segments)
  cnXist?: number | null; // GISTIC2 copy number at the XIST gene: -2 deep loss … 0 normal … 2 high gain
  kdm5c?: number | null; // 1 = KDM5C mutated, 0 = not mutated (MC3 calls)
  methXist?: number | null; // DNA methylation at the start of XIST, 0..1 (mean of 5 probes); also some normals
};
const rows = rawRows as Row[];

const PENALTY = 1; // main result: strength of the pull of w1 and w2 toward zero (the student chose 1)
const OTHER_PENALTIES = [0.1, 10]; // shown as a 'what if' comparison
const CONFIDENT = 0.95; // "confident" = more than 95% sure of the other sex
const COLORS = {male: '#1d4ed8', female: '#c2410c', flag: '#111827', selected: '#7c3aed'};

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));
const features = (r: Row) => [1, r.xist, r.yScore];
const pMale = (w: number[], r: Row) => sigmoid(features(r).reduce((s, x, i) => s + x * w[i], 0));
/** Chance the model gives to the sex that is recorded. */
const pRecorded = (w: number[], r: Row) => (r.recordedSex === 'male' ? pMale(w, r) : 1 - pMale(w, r));

/** Solve a 3x3 linear system by Gaussian elimination. */
function solve(a: number[][], b: number[]): number[] {
  const m = a.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < 3; c++) {
    let piv = c;
    for (let r = c + 1; r < 3; r++) if (Math.abs(m[r][c]) > Math.abs(m[piv][c])) piv = r;
    [m[c], m[piv]] = [m[piv], m[c]];
    for (let r = 0; r < 3; r++) {
      if (r === c) continue;
      const f = m[r][c] / m[c][c];
      for (let k = c; k < 4; k++) m[r][k] -= f * m[c][k];
    }
  }
  return m.map((row, i) => row[3] / row[i]);
}

/**
 * Find the parameters w0, w1, w2 with the highest score on the training rows,
 * minus a small penalty penalty * (w1² + w2²) / 2 that keeps the weights from growing forever.
 * Uses Newton's method (repeated steps toward the top of the score hill).
 */
function fit(train: Row[], penalty: number): number[] {
  let w = [0, 0, 0];
  for (let it = 0; it < 100; it++) {
    const grad = [0, -penalty * w[1], -penalty * w[2]];
    const hess = [
      [1e-6, 0, 0],
      [0, penalty, 0],
      [0, 0, penalty],
    ];
    for (const r of train) {
      const x = features(r);
      const p = pMale(w, r);
      const t = r.recordedSex === 'male' ? 1 : 0;
      for (let i = 0; i < 3; i++) {
        grad[i] += (t - p) * x[i];
        for (let j = 0; j < 3; j++) hess[i][j] += p * (1 - p) * x[i] * x[j];
      }
    }
    const step = solve(hess, grad);
    w = w.map((wi, i) => wi + step[i]);
    if (Math.max(...step.map(Math.abs)) < 1e-9) break;
  }
  return w;
}

/** Score = log10 likelihood of the recorded sexes. Higher is better. */
const score = (w: number[], set: Row[]) => set.reduce((s, r) => s + Math.log10(Math.max(pRecorded(w, r), 1e-300)), 0);

function logChoose(n: number, k: number): number {
  let s = 0;
  for (let i = 1; i <= k; i++) s += Math.log(n - k + i) - Math.log(i);
  return s;
}
/** Binomial chance of k or fewer successes out of n. */
function binomCdf(k: number, n: number, p: number): number {
  if (p <= 0) return 1;
  if (p >= 1) return k >= n ? 1 : 0;
  let s = 0;
  for (let i = 0; i <= k; i++) s += Math.exp(logChoose(n, i) + i * Math.log(p) + (n - i) * Math.log(1 - p));
  return s;
}
/** Rates for which seeing k out of n is not surprising (the exact 95% range). */
function binomRange(k: number, n: number): [number, number] {
  const bisect = (f: (p: number) => boolean) => {
    let lo = 0;
    let hi = 1;
    for (let i = 0; i < 60; i++) {
      const mid = (lo + hi) / 2;
      if (f(mid)) lo = mid;
      else hi = mid;
    }
    return lo;
  };
  const upper = k >= n ? 1 : bisect(p => binomCdf(k, n, p) > 0.025);
  const lower = k === 0 ? 0 : bisect(p => 1 - binomCdf(k - 1, n, p) < 0.025);
  return [lower, upper];
}

const avg = (a: number[]) => a.reduce((s, x) => s + x, 0) / a.length;
const median = (a: number[]) => {
  const v = [...a].sort((x, y) => x - y);
  const m = Math.floor(v.length / 2);
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
};
const fmt = (x: number | null | undefined, d = 2) => (x === null || x === undefined ? '–' : x.toFixed(d));
const isFlag = (w: number[], r: Row) => pRecorded(w, r) < 1 - CONFIDENT;

/** Group rows by the model's chance of male and compare with the fraction recorded male. */
function calibrate(w: number[], set: Row[]) {
  const bins = [0, 0.1, 0.3, 0.7, 0.9, 1.0001];
  const groups = bins.slice(0, -1).map((b, i) => {
    const inBin = set.filter(r => {
      const p = pMale(w, r);
      return p >= b && p < bins[i + 1];
    });
    const predicted = inBin.length ? avg(inBin.map(r => pMale(w, r))) : NaN;
    const observed = inBin.length ? inBin.filter(r => r.recordedSex === 'male').length / inBin.length : NaN;
    return {range: `${b.toFixed(1)}–${Math.min(bins[i + 1], 1).toFixed(1)}`, n: inBin.length, predicted, observed};
  });
  const used = groups.filter(c => c.n > 0);
  // Average gap: |predicted − observed| in each group, averaged over all rows.
  const averageGap = used.reduce((s, c) => s + c.n * Math.abs(c.predicted - c.observed), 0) / set.length;
  // Positive when predictions are further from 50% than what was observed.
  const extremeness = used.reduce((s, c) => s + c.n * (Math.abs(c.predicted - 0.5) - Math.abs(c.observed - 0.5)), 0) / set.length;
  const word = averageGap < 0.02 ? 'calibrated' : extremeness > 0 ? 'overconfident' : 'underconfident';
  return {groups, averageGap, word};
}

const pct = (x: number, d = 1) => `${(100 * x).toFixed(d)}%`;

// xist, y: halfway points between male and female normals. yLowMale: the lowest Y-score of any normal male.
type Cuts = {xist: number; y: number; yLowMale: number};

/** Exploratory rule (chosen after opening the test set): a male tumour whose Y-score is below every normal male, with XIST off. */
const isYLowered = (r: Row, cuts: Cuts) =>
  r.tissue === 'tumour' && r.recordedSex === 'male' && r.yScore < cuts.yLowMale && r.xist < cuts.xist;
type Pattern = 'typical male' | 'typical female' | 'both on' | 'neither on';

/** Expression pattern from both genes. "High" means above the halfway point between male and female normals. */
function patternOf(r: Row, cuts: Cuts): Pattern {
  const xHigh = r.xist > cuts.xist;
  const yHigh = r.yScore > cuts.y;
  if (yHigh && !xHigh) return 'typical male';
  if (xHigh && !yHigh) return 'typical female';
  return xHigh ? 'both on' : 'neither on';
}

/** What a confident disagreement looks like, using both genes and the recorded sex. */
function explainPattern(r: Row, cuts: Cuts): string {
  const p = patternOf(r, cuts);
  if (r.recordedSex === 'male') {
    if (p === 'typical female') return 'female profile (XIST on, no Y): looks like a label error';
    if (p === 'both on') return 'Y still on, XIST switched on: change in the tumour';
    if (p === 'neither on') return 'no Y, no XIST: looks like Y loss';
    return 'male profile: unclear';
  }
  if (p === 'typical male') return 'male profile (Y on, no XIST): looks like a label error';
  if (p === 'both on') return 'XIST on and Y on: possible mix of samples';
  if (p === 'neither on') return 'no XIST, no Y: XIST switched off in the tumour';
  return 'female profile: unclear';
}

type Point = Row & {x: number; y: number; chance: number};
const MAX_SELECTED = 5;

function Tip({active, payload}: {active?: boolean; payload?: {payload: Point}[]}) {
  if (!active || !payload || !payload.length) return null;
  const d = payload[0].payload;
  return (
    <div style={{background: 'white', border: '1px solid #374151', padding: '8px 12px', fontSize: 16, lineHeight: 1.4}}>
      <div>
        <strong>{d.sample}</strong>
      </div>
      <div>Patient: {d.patient}</div>
      <div>
        {d.tissue}, recorded {d.recordedSex}
      </div>
      <div>XIST: {d.xist.toFixed(2)}</div>
      <div>Y-score: {d.yScore.toFixed(2)}</div>
      <div>Chance of recorded sex: {pct(d.chance, 2)}</div>
      <div style={{color: '#4b5563'}}>Click to select or unselect</div>
    </div>
  );
}

/** The selected samples, numbered like their rings in the plots, each with a button to remove it. */
function SelectionBar({selected, onToggle, onClear}: {selected: string[]; onToggle: (s: string) => void; onClear: () => void}) {
  if (!selected.length) return null;
  return (
    <div style={{display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center', fontSize: 16, margin: '6px 0'}}>
      <span>
        Selected ({selected.length} of {MAX_SELECTED}):
      </span>
      {selected.map((s, i) => (
        <button
          key={s}
          type="button"
          onClick={() => onToggle(s)}
          aria-label={`Unselect sample ${i + 1}, ${s}`}
          style={{fontSize: 16, padding: '2px 8px', border: `2px solid ${COLORS.selected}`, borderRadius: 12, background: '#f5f3ff', cursor: 'pointer'}}
        >
          {i + 1}. {s} ✕
        </button>
      ))}
      <button type="button" onClick={onClear} style={{fontSize: 16, padding: '2px 8px', cursor: 'pointer'}}>
        Clear all
      </button>
    </div>
  );
}

type Range = [number, number];
type View = {x: Range; y: Range};
type Inverse = {x?: (px: number) => unknown; y?: (px: number) => unknown};

/** Renders nothing; it only hands the chart's pixel-to-value functions to the zoom code. */
function ScaleGrabber({target}: {target: {current: Inverse}}) {
  target.current.x = useXAxisInverseScale();
  target.current.y = useYAxisInverseScale();
  return null;
}

function ExprScatter({
  label,
  data,
  w,
  flagged,
  selected,
  onToggle,
  onClear,
}: {
  label: string;
  data: Row[];
  w: number[];
  flagged: Set<string>;
  selected: string[];
  onToggle: (sample: string) => void;
  onClear: () => void;
}) {
  const full: View = {
    // A margin of 0.5 so points on the edge are not cut in half.
    x: [Math.floor(Math.min(...data.map(r => r.xist)) - 0.5), Math.ceil(Math.max(...data.map(r => r.xist)) + 0.5)],
    y: [Math.floor(Math.min(...data.map(r => r.yScore)) - 0.5), Math.ceil(Math.max(...data.map(r => r.yScore)) + 0.5)],
  };
  const [zoom, setZoom] = useState<View | null>(null);
  const view = zoom ?? full;
  const boxRef = useRef<HTMLDivElement>(null);
  const inverse = useRef<Inverse>({});
  const [drag, setDrag] = useState<{px: number; py: number; x0: number; y0: number; x1: number; y1: number} | null>(null);
  const justDragged = useRef(false);
  const dragStart = useRef<{px: number; py: number; x: number; y: number} | null>(null);

  const inView = (r: Row) => r.xist >= view.x[0] && r.xist <= view.x[1] && r.yScore >= view.y[0] && r.yScore <= view.y[1];
  // Decision line: w0 + w1*x + w2*y = 0, where the model gives 50% male.
  const lineY = (x: number) => -(w[0] + w[1] * x) / w[2];
  const point = (r: Row): Point => ({...r, x: r.xist, y: r.yScore, chance: pRecorded(w, r)});
  const visible = data.filter(inView);
  const series = (sex: 'male' | 'female') => visible.filter(r => r.recordedSex === sex && !flagged.has(r.sample)).map(point);
  const flags = visible.filter(r => flagged.has(r.sample)).map(point);
  const sel = visible.filter(r => selected.includes(r.sample)).map(point);
  const click = (d: {payload?: Point}) => {
    if (justDragged.current) return;
    if (d && d.payload) onToggle(d.payload.sample);
  };
  const ring = (props: {cx?: number; cy?: number; payload?: Point}) => {
    const n = props.payload ? selected.indexOf(props.payload.sample) + 1 : 0;
    return (
      <g>
        <circle cx={props.cx} cy={props.cy} r={10} fill="none" stroke={COLORS.selected} strokeWidth={3} />
        <text x={(props.cx ?? 0) + 12} y={(props.cy ?? 0) - 10} fontSize={16} fontWeight={700} fill={COLORS.selected}>
          {n}
        </text>
      </g>
    );
  };

  // ----- Zoom
  const clampRange = (r: Range, lim: Range): Range => {
    const width = Math.min(r[1] - r[0], lim[1] - lim[0]);
    const lo = Math.max(lim[0], Math.min(r[0], lim[1] - width));
    return [lo, lo + width];
  };
  const scaleView = (f: number) => {
    const c = (r: Range): Range => {
      const mid = (r[0] + r[1]) / 2;
      const half = ((r[1] - r[0]) * f) / 2;
      return [mid - half, mid + half];
    };
    const next = {x: clampRange(c(view.x), full.x), y: clampRange(c(view.y), full.y)};
    const isFull = next.x[0] <= full.x[0] && next.x[1] >= full.x[1] && next.y[0] <= full.y[0] && next.y[1] >= full.y[1];
    setZoom(isFull ? null : next);
  };
  const selectedHere = data.filter(r => selected.includes(r.sample));
  const zoomToSelected = () => {
    if (!selectedHere.length) return;
    const pad = (lo: number, hi: number): Range => {
      const m = Math.max(1, (hi - lo) * 0.25);
      return [lo - m, hi + m];
    };
    const inside = (r: Range, lim: Range): Range => [Math.max(r[0], lim[0]), Math.min(r[1], lim[1])];
    setZoom({
      x: inside(pad(Math.min(...selectedHere.map(r => r.xist)), Math.max(...selectedHere.map(r => r.xist))), full.x),
      y: inside(pad(Math.min(...selectedHere.map(r => r.yScore)), Math.max(...selectedHere.map(r => r.yScore))), full.y),
    });
  };
  const toValue = (e: ReactMouseEvent) => {
    const box = boxRef.current;
    const {x, y} = inverse.current;
    if (!box || !x || !y) return null;
    const rect = box.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    return {px, py, x: Number(x(px)), y: Number(y(py))};
  };
  // A drag only starts after the mouse moves a few pixels, so a plain click still selects a point.
  const onDown = (e: ReactMouseEvent) => {
    dragStart.current = toValue(e);
  };
  const onMove = (e: ReactMouseEvent) => {
    const start = dragStart.current;
    if (!start) return;
    const v = toValue(e);
    if (!v) return;
    if (drag) setDrag({...drag, x1: v.x, y1: v.y});
    else if (Math.abs(v.px - start.px) > 4 || Math.abs(v.py - start.py) > 4)
      setDrag({px: start.px, py: start.py, x0: start.x, y0: start.y, x1: v.x, y1: v.y});
  };
  const onUp = (e: ReactMouseEvent) => {
    dragStart.current = null;
    if (!drag) return;
    const v = toValue(e);
    const moved = v && Math.abs(v.px - drag.px) > 8 && Math.abs(v.py - drag.py) > 8;
    if (moved) {
      setZoom({
        x: [Math.min(drag.x0, drag.x1), Math.max(drag.x0, drag.x1)],
        y: [Math.min(drag.y0, drag.y1), Math.max(drag.y0, drag.y1)],
      });
      justDragged.current = true;
      setTimeout(() => (justDragged.current = false), 0);
    }
    setDrag(null);
  };
  const tick = (v: number) => String(Math.round(v * 10) / 10);
  // Round tick marks: whole numbers with a step of 1, 2 or 5, at most about 8 of them.
  const ticks = (r: Range) => {
    const width = r[1] - r[0];
    const step = width <= 3 ? 0.5 : width <= 8 ? 1 : width <= 16 ? 2 : 5;
    const out: number[] = [];
    for (let t = Math.ceil(r[0] / step) * step; t <= r[1] + 1e-9; t += step) out.push(Math.round(t * 10) / 10);
    return out;
  };
  const btn = {fontSize: 16, padding: '4px 10px', cursor: 'pointer'};

  return (
    <>
      <div
        role="img"
        aria-label={label}
        ref={boxRef}
        onMouseDown={onDown}
        onMouseMove={onMove}
        onMouseUp={onUp}
        onMouseLeave={() => {
          dragStart.current = null;
          setDrag(null);
        }}
        style={{width: '100%', height: 420, marginTop: 16, userSelect: 'none'}}
      >
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{top: 8, right: 24, bottom: 40, left: 24}}>
            <ScaleGrabber target={inverse} />
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis
              type="number"
              dataKey="x"
              name="XIST"
              domain={view.x}
              ticks={ticks(view.x)}
              allowDataOverflow
              tickFormatter={tick}
              tick={{fontSize: 16}}
              label={{value: 'XIST (log2 expression)', position: 'insideBottom', offset: -28, fontSize: 16}}
            />
            <YAxis
              type="number"
              dataKey="y"
              name="Y-score"
              domain={view.y}
              ticks={ticks(view.y)}
              allowDataOverflow
              tickFormatter={tick}
              tick={{fontSize: 16}}
              label={{value: 'Y-score (log2)', angle: -90, position: 'insideLeft', fontSize: 16, dy: 50}}
            />
            {!drag && <Tooltip content={<Tip />} />}
            <Legend verticalAlign="top" wrapperStyle={{fontSize: 16}} />
            <ReferenceLine
              segment={[
                {x: view.x[0], y: lineY(view.x[0])},
                {x: view.x[1], y: lineY(view.x[1])},
              ]}
              stroke="#374151"
              strokeDasharray="6 4"
              ifOverflow="hidden"
            />
            <Scatter name="recorded male" data={series('male')} fill={COLORS.male} onClick={click} cursor="pointer" />
            <Scatter
              name="recorded female"
              data={series('female')}
              fill={COLORS.female}
              shape="triangle"
              onClick={click}
              cursor="pointer"
            />
            <Scatter name="confident disagreement" data={flags} fill={COLORS.flag} shape="cross" onClick={click} cursor="pointer" />
            {sel.length > 0 && <Scatter name="selected" data={sel} fill={COLORS.selected} shape={ring} legendType="circle" onClick={click} />}
            {drag && (
              <ReferenceArea x1={drag.x0} x2={drag.x1} y1={drag.y0} y2={drag.y1} fill={COLORS.selected} fillOpacity={0.15} stroke={COLORS.selected} />
            )}
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <div style={{display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center', fontSize: 16, marginTop: 4}}>
        <span>Zoom:</span>
        <button type="button" style={btn} onClick={() => scaleView(0.5)}>
          Zoom in
        </button>
        <button type="button" style={btn} onClick={() => scaleView(2)} disabled={!zoom}>
          Zoom out
        </button>
        <button type="button" style={btn} onClick={zoomToSelected} disabled={!selectedHere.length}>
          Zoom to selected
        </button>
        <button type="button" style={btn} onClick={() => setZoom(null)} disabled={!zoom}>
          Show all
        </button>
        <span style={{color: '#4b5563'}}>
          {zoom
            ? `Showing XIST ${tick(view.x[0])} to ${tick(view.x[1])}, Y-score ${tick(view.y[0])} to ${tick(view.y[1])} (${visible.length} of ${data.length} samples).`
            : 'Or drag a rectangle on the plot.'}
        </span>
      </div>
      <p style={{fontSize: 16, margin: '6px 0'}}>
        Hover over a point to see its values; click it to select it (up to {MAX_SELECTED}). Selected samples get a numbered ring
        here and are highlighted in the table “Explore every sample” below.
      </p>
      <SelectionBar selected={selected} onToggle={onToggle} onClear={onClear} />
    </>
  );
}

/** Filterable table of every sample. Tumours appear only after the locked test set is opened. */
function SampleExplorer({
  data,
  w,
  cuts,
  selected,
  onToggle,
  onClear,
  open,
}: {
  data: Row[];
  w: number[];
  cuts: Cuts;
  selected: string[];
  onToggle: (sample: string) => void;
  onClear: () => void;
  open: boolean;
}) {
  const [text, setText] = useState('');
  const [tissue, setTissue] = useState('all');
  const [sex, setSex] = useState('all');
  const [pattern, setPattern] = useState('all');
  const [onlyFlags, setOnlyFlags] = useState(false);
  const [onlySelected, setOnlySelected] = useState(false);
  const [onlyYLow, setOnlyYLow] = useState(false);
  const boxRef = useRef<HTMLDivElement>(null);
  const rowRefs = useRef(new Map<string, HTMLTableRowElement>());

  const shown = data
    .filter(r => (text ? (r.sample + ' ' + r.patient).toLowerCase().includes(text.trim().toLowerCase()) : true))
    .filter(r => tissue === 'all' || r.tissue === tissue)
    .filter(r => sex === 'all' || r.recordedSex === sex)
    .filter(r => pattern === 'all' || patternOf(r, cuts) === pattern)
    .filter(r => !onlyFlags || isFlag(w, r))
    .filter(r => !onlySelected || selected.includes(r.sample))
    .filter(r => !onlyYLow || isYLowered(r, cuts))
    .sort((a, b) => pRecorded(w, a) - pRecorded(w, b));
  const hidden = selected.filter(s => data.some(r => r.sample === s) && !shown.some(r => r.sample === s)).length;

  // When a sample is added to the selection, scroll the table (only the table, not the page) to its row.
  const last = selected[selected.length - 1];
  useEffect(() => {
    const row = last ? rowRefs.current.get(last) : undefined;
    const box = boxRef.current;
    if (row && box) box.scrollTop = row.offsetTop - box.clientHeight / 2;
  }, [last]);

  const field = {fontSize: 16, padding: '6px 8px', marginLeft: 6};
  const check = {width: 18, height: 18};
  return (
    <>
      <div style={{display: 'flex', flexWrap: 'wrap', gap: '10px 20px', alignItems: 'center', marginBottom: 10}}>
        <label>
          Search
          <input type="text" value={text} onChange={e => setText(e.target.value)} placeholder="e.g. TCGA-CJ-5681" style={field} />
        </label>
        <label>
          Tissue
          <select value={tissue} onChange={e => setTissue(e.target.value)} style={field}>
            <option value="all">all</option>
            <option value="normal">normal</option>
            {open && <option value="tumour">tumour</option>}
          </select>
        </label>
        <label>
          Recorded sex
          <select value={sex} onChange={e => setSex(e.target.value)} style={field}>
            <option value="all">all</option>
            <option value="male">male</option>
            <option value="female">female</option>
          </select>
        </label>
        <label>
          Pattern
          <select value={pattern} onChange={e => setPattern(e.target.value)} style={field}>
            <option value="all">all</option>
            <option value="typical male">typical male</option>
            <option value="typical female">typical female</option>
            <option value="both on">both on</option>
            <option value="neither on">neither on</option>
          </select>
        </label>
        <label>
          <input type="checkbox" checked={onlyFlags} onChange={e => setOnlyFlags(e.target.checked)} style={check} /> Only confident
          disagreements
        </label>
        <label>
          <input type="checkbox" checked={onlySelected} onChange={e => setOnlySelected(e.target.checked)} style={check} /> Only selected
        </label>
        {open && (
          <label>
            <input type="checkbox" checked={onlyYLow} onChange={e => setOnlyYLow(e.target.checked)} style={check} /> Only “Y
            lowered” (male tumours, exploratory)
          </label>
        )}
      </div>
      <SelectionBar selected={selected} onToggle={onToggle} onClear={onClear} />
      <p style={{fontSize: 16, margin: '4px 0'}}>
        Showing {shown.length} of {data.length} samples, least sure first.
        {hidden > 0 && ` ${hidden} selected sample${hidden > 1 ? 's are' : ' is'} hidden by the filters.`}
      </p>
      <div
        ref={boxRef}
        tabIndex={0}
        role="region"
        aria-label="Table of samples, scrollable"
        style={{maxHeight: 420, overflowY: 'auto', border: '1px solid #9ca3af', position: 'relative'}}
      >
        <table style={{borderCollapse: 'collapse', width: '100%', fontSize: 16}}>
          <thead style={{position: 'sticky', top: 0, background: '#f3f4f6'}}>
            <tr>
              <th style={cell}>Sample</th>
              <th style={cell}>Patient</th>
              <th style={cell}>Tissue</th>
              <th style={cell}>Recorded</th>
              <th style={cell}>XIST</th>
              <th style={cell}>Y-score</th>
              <th style={cell}>Pattern</th>
              <th style={cell}>Chance of recorded sex</th>
              {open && (
                <>
                  <th style={cell}>chrY copy number</th>
                  <th style={cell}>XIST copy number</th>
                  <th style={cell}>KDM5C mutated</th>
                </>
              )}
            </tr>
          </thead>
          <tbody>
            {shown.map(r => {
              const n = selected.indexOf(r.sample) + 1;
              return (
                <tr
                  key={r.sample}
                  ref={el => {
                    if (el) rowRefs.current.set(r.sample, el);
                    else rowRefs.current.delete(r.sample);
                  }}
                  style={n ? {background: '#ede9fe', outline: `3px solid ${COLORS.selected}`} : undefined}
                >
                  <td style={cell}>
                    <button
                      type="button"
                      onClick={() => onToggle(r.sample)}
                      aria-pressed={n > 0}
                      title="Select or unselect this sample"
                      style={{fontSize: 16, background: 'none', border: 'none', padding: 0, color: '#1d4ed8', textDecoration: 'underline', cursor: 'pointer'}}
                    >
                      {n ? `${n}. ` : ''}
                      {r.sample}
                    </button>
                  </td>
                  <td style={cell}>{r.patient}</td>
                  <td style={cell}>{r.tissue}</td>
                  <td style={cell}>{r.recordedSex}</td>
                  <td style={cell}>{r.xist.toFixed(2)}</td>
                  <td style={cell}>{r.yScore.toFixed(2)}</td>
                  <td style={cell}>{patternOf(r, cuts)}</td>
                  <td style={cell}>{pct(pRecorded(w, r), 2)}</td>
                  {open && (
                    <>
                      <td style={cell}>{fmt(r.cnY)}</td>
                      <td style={cell}>{fmt(r.cnXist, 0)}</td>
                      <td style={cell}>{r.kdm5c === null || r.kdm5c === undefined ? '–' : r.kdm5c ? 'yes' : 'no'}</td>
                    </>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </>
  );
}

/** Exploratory section: looked at after the locked test set was opened, so it tests no guess made beforehand. */
function Exploratory({normals, tumours, w, cuts}: {normals: Row[]; tumours: Row[]; w: number[]; cuts: Cuts}) {
  const maleNormals = normals.filter(r => r.recordedSex === 'male');
  const maleTumours = tumours.filter(r => r.recordedSex === 'male');
  const lowered = maleTumours.filter(r => isYLowered(r, cuts));
  const [lo, hi] = binomRange(lowered.length, maleTumours.length);
  const normalByPatient = new Map(normals.map(r => [r.patient, r]));
  const pairs = lowered.filter(r => normalByPatient.has(r.patient));
  const pairsNormalOk = pairs.filter(r => normalByPatient.get(r.patient)!.yScore >= cuts.yLowMale);

  // Histogram of Y-score for male normals and male tumours, as the fraction of each group, in bins of 0.5.
  const binOf = (y: number) => Math.floor(y * 2) / 2;
  const allBins = [...maleNormals, ...maleTumours].map(r => binOf(r.yScore));
  const bins: number[] = [];
  for (let b = Math.min(...allBins); b <= Math.max(...allBins) + 1e-9; b += 0.5) bins.push(Math.round(b * 2) / 2);
  const hist = bins.map(b => ({
    bin: b.toFixed(1),
    normal: maleNormals.filter(r => binOf(r.yScore) === b).length / maleNormals.length,
    tumour: maleTumours.filter(r => binOf(r.yScore) === b).length / maleTumours.length,
  }));

  // Recorded males just past the 50% line, but not confident disagreements.
  const pastLine = maleTumours
    .filter(r => pRecorded(w, r) >= 1 - CONFIDENT && pRecorded(w, r) < 0.5)
    .sort((a, b) => pRecorded(w, a) - pRecorded(w, b));
  const femaleBoth = tumours.filter(r => r.recordedSex === 'female' && patternOf(r, cuts) === 'both on');

  return (
    <>
      <h2>Exploratory: signs of Y loss</h2>
      <p style={{background: '#fef3c7', border: '1px solid #92400e', padding: '8px 12px', borderRadius: 6}}>
        <strong>Note:</strong> everything in this section was looked for <em>after</em> opening the locked test set. It
        doesn’t test a guess made beforehand, so read it as ideas for further work, not as a result.
      </p>
      <p>
        The model can’t flag Y loss (see the limit above), so we look at the Y-score directly. Call a male tumour{' '}
        <strong>“Y lowered”</strong> if its Y-score is below every normal male (below {cuts.yLowMale.toFixed(2)}) while XIST
        stays off (below {cuts.xist.toFixed(1)}). <strong>{lowered.length}</strong> of {maleTumours.length} male tumours are
        “Y lowered” ({pct(lowered.length / maleTumours.length)}). A binomial model says this fits a true rate anywhere from{' '}
        {pct(lo)} to {pct(hi)}.
      </p>
      <p>
        Studies of clear cell kidney tumours report Y loss in about 40% of men
        <Cite ids={[4, 5]} />. Our number may be lower for two reasons. A tumour sample also contains normal cells, which
        keep their Y
        <Cite ids={[8]} />, so the Y-score drops less than the cancer cells do. And our rule is strict: a tumour must fall
        below the lowest of {maleNormals.length} normal males to count.
      </p>
      <div role="img" aria-label="Bar chart of the Y-score of male normal samples and male tumours, as a fraction of each group. Tumours have a longer tail toward low Y-scores." style={{width: '100%', height: 340, marginTop: 8}}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={hist} margin={{top: 8, right: 24, bottom: 40, left: 24}}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="bin" tick={{fontSize: 16}} label={{value: 'Y-score (log2), bins of 0.5', position: 'insideBottom', offset: -28, fontSize: 16}} />
            <YAxis tick={{fontSize: 16}} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} label={{value: 'share of group', angle: -90, position: 'insideLeft', fontSize: 16, dy: 50}} />
            <Tooltip formatter={(v: unknown) => pct(Number(v))} />
            <Legend verticalAlign="top" wrapperStyle={{fontSize: 16}} />
            <ReferenceLine x={binOf(cuts.yLowMale).toFixed(1)} stroke="#374151" strokeDasharray="6 4" label={{value: 'lowest normal male', position: 'insideTopLeft', fontSize: 16}} />
            <Bar dataKey="normal" name="male normals" fill={COLORS.male} />
            <Bar dataKey="tumour" name="male tumours" fill="#0f766e" />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <p>
        {pairs.length} of the “Y lowered” tumours have a normal sample from the same patient, and in{' '}
        {pairsNormalOk.length} of them the normal sample has a Y-score in the normal male range. For those patients, the Y
        signal dropped in the tumour itself, not in the whole person. You can list all “Y lowered” tumours with the filter in
        the table “Explore every sample”.
      </p>

      <h3>The {pastLine.length} males just past the line</h3>
      <p>
        These recorded males are on the “female” side of the dashed line, but the model is less than {pct(CONFIDENT, 0)}{' '}
        sure, so they’re not confident disagreements.
      </p>
      <table style={{borderCollapse: 'collapse', width: '100%', fontSize: 16}}>
        <caption style={{textAlign: 'left', marginBottom: 6}}>Recorded male tumours with a 5% to 50% chance of being male.</caption>
        <thead>
          <tr>
            <th style={cell}>Sample</th>
            <th style={cell}>XIST</th>
            <th style={cell}>Y-score</th>
            <th style={cell}>Chance of male</th>
            <th style={cell}>Pattern</th>
            <th style={cell}>Matched normal</th>
          </tr>
        </thead>
        <tbody>
          {pastLine.map(r => {
            const n = normalByPatient.get(r.patient);
            return (
              <tr key={r.sample}>
                <td style={cell}>{r.sample}</td>
                <td style={cell}>{r.xist.toFixed(1)}</td>
                <td style={cell}>{r.yScore.toFixed(1)}</td>
                <td style={cell}>{pct(pRecorded(w, r))}</td>
                <td style={cell}>{explainPattern(r, cuts)}</td>
                <td style={cell}>{n ? `XIST ${n.xist.toFixed(1)}, Y-score ${n.yScore.toFixed(1)} (${pct(pRecorded(w, n))} male)` : 'none'}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p>
        All of them have XIST at almost female level (a typical female normal is about 12) <em>and</em> Y genes still present,
        so they don’t look like label errors: a real female has no Y. The best guess is that the tumour <strong>switched XIST
        on</strong>, which some male cancers do, sometimes with an extra copy of the X chromosome
        <Cite ids={[7]} />. Their Y-scores are also below a typical normal male (about {avg(normals.filter(r => r.recordedSex === 'male').map(r => r.yScore)).toFixed(1)}), so some Y loss may be happening too. Copy-number data from TCGA could test both
        ideas, because it measures how many copies of X and Y the tumour DNA has.
      </p>

      <DnaChecks tumours={tumours} w={w} cuts={cuts} />

      <h3>Open questions</h3>
      <ul>
        <li>
          {femaleBoth.length} recorded female tumours have both signals on (XIST and some Y). Contamination with another
          sample, or something else? Their chrY copy number is in the sample table.
        </li>
        <li>
          The males with XIST switched on show no extra X copy and keep most of their methylation. Is XIST on in only some of
          the cells? Data that measure single cells could answer this.
        </li>
        <li>Is Y loss linked to the tumour’s stage or grade, or to survival? (TCGA has these clinical data.)</li>
      </ul>
    </>
  );
}

/** Exploratory DNA checks: chrY copy number (Y loss), XIST copy number (extra X), and KDM5C mutations. */
function DnaChecks({tumours, w, cuts}: {tumours: Row[]; w: number[]; cuts: Cuts}) {
  const withCn = tumours.filter(r => r.cnY !== null && r.cnY !== undefined);
  const maleCn = withCn.filter(r => r.recordedSex === 'male');
  const femaleCn = withCn.filter(r => r.recordedSex === 'female');
  const medMale = median(maleCn.map(r => r.cnY!));
  const medFemale = median(femaleCn.map(r => r.cnY!));
  // The student's choice: halfway between the male median and the "no Y" level (the female median).
  const cut = (medMale + medFemale) / 2;
  const isLost = (r: Row) => r.cnY !== null && r.cnY !== undefined && r.cnY < cut;
  const lost = maleCn.filter(isLost);
  const [lo, hi] = binomRange(lost.length, maleCn.length);

  // Histogram of chrY copy number, bins of 0.25, as the share of each group.
  const binOf = (v: number) => Math.floor(v * 4) / 4;
  const all = withCn.map(r => binOf(r.cnY!));
  const bins: number[] = [];
  for (let b = Math.min(...all); b <= Math.max(...all) + 1e-9; b += 0.25) bins.push(Math.round(b * 4) / 4);
  const hist = bins.map(b => ({
    bin: b.toFixed(2),
    male: maleCn.filter(r => binOf(r.cnY!) === b).length / maleCn.length,
    female: femaleCn.filter(r => binOf(r.cnY!) === b).length / femaleCn.length,
  }));

  // Expression vs DNA, in male tumours that have both.
  const lowered = (r: Row) => r.yScore < cuts.yLowMale && r.xist < cuts.xist;
  const cross = [
    {label: '“Y lowered” (expression)', a: maleCn.filter(r => lowered(r) && isLost(r)).length, b: maleCn.filter(r => lowered(r) && !isLost(r)).length},
    {label: 'not “Y lowered”', a: maleCn.filter(r => !lowered(r) && isLost(r)).length, b: maleCn.filter(r => !lowered(r) && !isLost(r)).length},
  ];
  const xs = maleCn.map(r => r.yScore);
  const ys = maleCn.map(r => r.cnY!);
  const mx = avg(xs);
  const my = avg(ys);
  const corr =
    xs.reduce((s, x, i) => s + (x - mx) * (ys[i] - my), 0) /
    Math.sqrt(xs.reduce((s, x) => s + (x - mx) ** 2, 0) * ys.reduce((s, y) => s + (y - my) ** 2, 0));

  // The 4 clear disagreements and the males just past the line.
  const special = tumours
    .filter(r => pRecorded(w, r) < 0.5)
    .sort((a, b) => pRecorded(w, a) - pRecorded(w, b));

  // Extra X? GISTIC2 at XIST: 1 or 2 means a gain.
  const maleX = tumours.filter(r => r.recordedSex === 'male' && r.cnXist !== null && r.cnXist !== undefined);
  const bothOn = maleX.filter(r => patternOf(r, cuts) === 'both on');
  const typical = maleX.filter(r => patternOf(r, cuts) === 'typical male');
  const gain = (g: Row[]) => g.filter(r => r.cnXist! >= 1).length;

  // KDM5C and Y loss, in male tumours with both mutation calls and copy number.
  const maleBoth = maleCn.filter(r => r.kdm5c !== null && r.kdm5c !== undefined);
  const mut = maleBoth.filter(r => r.kdm5c === 1);
  const wt = maleBoth.filter(r => r.kdm5c === 0);
  const kMut = mut.filter(isLost).length;
  const kWt = wt.filter(isLost).length;
  const pWt = kWt / wt.length;
  const [mLo, mHi] = binomRange(kMut, mut.length);
  const [wLo, wHi] = binomRange(kWt, wt.length);
  // Fisher's exact test (one-sided), chosen by the student: if mutation and Y loss were unrelated, pick
  // mut.length of all maleBoth tumours at random as "mutants"; the chance that kMut or more of them are Y-lost.
  // Each count i has chance C(K, i)·C(N−K, n−i) / C(N, n) (the hypergeometric distribution).
  const N = maleBoth.length;
  const K = kMut + kWt;
  const n = mut.length;
  const hyper = (i: number) => Math.exp(logChoose(K, i) + logChoose(N - K, n - i) - logChoose(N, n));
  let tail = 0;
  for (let i = kMut; i <= Math.min(K, n); i++) if (n - i <= N - K) tail += hyper(i);
  const guessRight = mut.length > 0 && kMut / mut.length < 0.4;

  return (
    <>
      <h3>Checking the DNA</h3>
      <p>
        Expression tells us whether the Y genes are <em>used</em>; the DNA tells us whether the Y chromosome is{' '}
        <em>there</em>. TCGA measured the copy number of each chromosome region in {withCn.length} of the tumours (a log2
        ratio: lower means fewer copies), found the mutations in {tumours.filter(r => r.kdm5c !== null && r.kdm5c !== undefined).length},
        and summarised the copy number per gene with a method called GISTIC2
        <Cite ids={[12]} />. Mutations come from the MC3 project
        <Cite ids={[11]} />.
      </p>

      <h4>Y loss in the DNA</h4>
      <p>
        On this scale, a male tumour that keeps its Y reads about {medMale.toFixed(2)} (the median of male tumours), not 0, and
        a sample with no Y at all reads about {medFemale.toFixed(2)} (the median of female tumours: the measurement always
        picks up some background). We call a male tumour <strong>“Y lost”</strong> if its chrY value is below the halfway
        point, <strong>{cut.toFixed(2)}</strong>. Female tumours are used only to find where “no Y” reads on this scale, not
        to judge anyone’s sex. A few mislabelled females could shift that level a little, but with {femaleCn.length} of
        them, two or three odd ones barely move the median. The cut is strict: a tumour with many normal cells, which keep
        their Y
        <Cite ids={[8]} />, can lose Y in its cancer cells and still read above the cut.
      </p>
      <div role="img" aria-label="Bar chart of chrY copy number in male and female tumours. Female tumours cluster at the lowest values; male tumours form a high group (Y kept) and a lower group (Y lost)." style={{width: '100%', height: 340}}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={hist} margin={{top: 8, right: 24, bottom: 40, left: 24}}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="bin" tick={{fontSize: 16}} label={{value: 'chrY copy number (log2 ratio), bins of 0.25', position: 'insideBottom', offset: -28, fontSize: 16}} />
            <YAxis tick={{fontSize: 16}} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} label={{value: 'share of group', angle: -90, position: 'insideLeft', fontSize: 16, dy: 50}} />
            <Tooltip formatter={(v: unknown) => pct(Number(v))} />
            <Legend verticalAlign="top" wrapperStyle={{fontSize: 16}} />
            <ReferenceLine x={binOf(cut).toFixed(2)} stroke="#374151" strokeDasharray="6 4" label={{value: 'cut', position: 'insideTopRight', fontSize: 16}} />
            <Bar dataKey="male" name="male tumours" fill={COLORS.male} />
            <Bar dataKey="female" name="female tumours" fill={COLORS.female} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <p>
        <strong>{lost.length}</strong> of {maleCn.length} male tumours are “Y lost” ({pct(lost.length / maleCn.length)}; a
        binomial model fits a true rate from {pct(lo)} to {pct(hi)}). Published studies report about 40% in clear cell
        kidney tumours
        <Cite ids={[4, 5]} />.
      </p>

      <h4>Do expression and DNA agree?</h4>
      <p>
        In male tumours, the expression Y-score and the chrY copy number move together (correlation {corr.toFixed(2)}, where 1
        would be perfect agreement).
      </p>
      <table style={{borderCollapse: 'collapse', width: '100%', fontSize: 16}}>
        <caption style={{textAlign: 'left', marginBottom: 6}}>Male tumours with both measurements, counted by the two rules.</caption>
        <thead>
          <tr>
            <th style={cell}>Expression rule</th>
            <th style={cell}>“Y lost” in the DNA</th>
            <th style={cell}>Y kept in the DNA</th>
          </tr>
        </thead>
        <tbody>
          {cross.map(c => (
            <tr key={c.label}>
              <td style={cell}>{c.label}</td>
              <td style={cell}>{c.a}</td>
              <td style={cell}>{c.b}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <h4>The tumours on the other side of the line</h4>
      <table style={{borderCollapse: 'collapse', width: '100%', fontSize: 16}}>
        <caption style={{textAlign: 'left', marginBottom: 6}}>
          Every tumour with less than 50% chance of its recorded sex, with its DNA. XIST copy number: 0 normal, 1 or 2 gain, −1
          or −2 loss.
        </caption>
        <thead>
          <tr>
            <th style={cell}>Sample</th>
            <th style={cell}>Recorded</th>
            <th style={cell}>XIST / Y-score (expression)</th>
            <th style={cell}>chrY copy number</th>
            <th style={cell}>Y in the DNA</th>
            <th style={cell}>XIST copy number</th>
            <th style={cell}>XIST methylation</th>
          </tr>
        </thead>
        <tbody>
          {special.map(r => (
            <tr key={r.sample}>
              <td style={cell}>{r.sample}</td>
              <td style={cell}>{r.recordedSex}</td>
              <td style={cell}>
                {r.xist.toFixed(1)} / {r.yScore.toFixed(1)}
              </td>
              <td style={cell}>{fmt(r.cnY)}</td>
              <td style={cell}>{r.cnY === null || r.cnY === undefined ? '–' : r.cnY < cut ? 'low or absent' : 'present'}</td>
              <td style={cell}>{fmt(r.cnXist, 0)}</td>
              <td style={cell}>{fmt(r.methXist)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>
        A recorded female whose Y is <em>present</em> in the DNA most likely is not female: a label error or a sample swap.
        For a recorded male with <em>no</em> Y in the DNA, the DNA can’t tell a label error from a complete Y loss; the
        expression (XIST on) suggests the first.
      </p>

      <h4>An extra X in the males with XIST on?</h4>
      <p>
        If XIST was switched on because the tumour gained an extra X
        <Cite ids={[7]} />, the XIST region should show a gain. It doesn’t: {gain(bothOn)} of {bothOn.length} “both on” males{' '}
        {gain(bothOn) === 1 ? 'has' : 'have'} a gain at XIST ({bothOn.length ? pct(gain(bothOn) / bothOn.length) : '–'}), against {gain(typical)} of{' '}
        {typical.length} typical males ({pct(gain(typical) / typical.length)}). So this data doesn’t support the extra-X idea.
        A caveat: GISTIC2 compares each sample with a reference, and how it treats the single X of men can hide some gains.
      </p>

      <MethylationCheck tumours={tumours} cuts={cuts} />

      <h4>KDM5C mutations and Y loss</h4>
      <p>
        <em>KDM5C</em> is a gene on the X chromosome; its partner <em>KDM5D</em> is on the Y. A 2025 study reported that
        most male clear cell kidney tumours with a <em>KDM5C</em> mutation also lose the Y
        <Cite ids={[10]} />. That study used the same TCGA-KIRC tumours, but judged Y loss from expression; here we check it in
        the DNA, so this is not an independent test.
      </p>
      <p>
        <strong>My guess before looking:</strong> fewer than 40% of male tumours with a <em>KDM5C</em> mutation have lost
        the Y.
      </p>
      <table style={{borderCollapse: 'collapse', width: '100%', fontSize: 16}}>
        <caption style={{textAlign: 'left', marginBottom: 6}}>
          Male tumours with both mutation calls and copy number ({maleBoth.length}).
        </caption>
        <thead>
          <tr>
            <th style={cell}>Group</th>
            <th style={cell}>Tumours</th>
            <th style={cell}>“Y lost”</th>
            <th style={cell}>Rate</th>
            <th style={cell}>Binomial range</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td style={cell}>KDM5C mutated</td>
            <td style={cell}>{mut.length}</td>
            <td style={cell}>{kMut}</td>
            <td style={cell}>{mut.length ? pct(kMut / mut.length) : '–'}</td>
            <td style={cell}>
              {pct(mLo)} to {pct(mHi)}
            </td>
          </tr>
          <tr>
            <td style={cell}>KDM5C not mutated</td>
            <td style={cell}>{wt.length}</td>
            <td style={cell}>{kWt}</td>
            <td style={cell}>{pct(pWt)}</td>
            <td style={cell}>
              {pct(wLo)} to {pct(wHi)}
            </td>
          </tr>
        </tbody>
      </table>
      <p>
        My guess was <strong>{guessRight ? 'right' : 'wrong'}</strong>: {kMut} of {mut.length} is{' '}
        {mut.length ? pct(kMut / mut.length, 0) : '–'}.
      </p>
      <p>
        <strong>How surprising is it?</strong> We use <strong>Fisher’s exact test</strong>, the usual test for a table like
        this one. In plain words: of these {N} male tumours, {K} are “Y lost”. Suppose the mutation had nothing to do with Y
        loss, so the {n} mutant tumours were just {n} tumours picked at random from the {N}. How often would {kMut} or more of
        them be “Y lost”? The answer is <strong>{tail < 0.001 ? tail.toExponential(1) : tail.toFixed(3)}</strong> (about 1 in{' '}
        {Math.round(1 / tail)}).
        {tail < 0.01
          ? ' That would be rare, so the data suggest a link between KDM5C mutations and Y loss.'
          : ' That is not very rare: at most a weak hint of a link, not evidence. A cut-off like 0.05 is a convention, not a law, and this result sits right around it.'}{' '}
        Unlike a simple binomial check, this test doesn’t pretend that the Y-loss rate of the other tumours ({pct(pWt)}) is
        known exactly. With only {n} mutant tumours, a different cut would easily change the counts. The 2025 study found low Y expression in 71–94% of its <em>KDM5C</em>-mutant
        tumours
        <Cite ids={[10]} />, far more than our {mut.length ? pct(kMut / mut.length, 0) : '–'}. Part of the gap is likely our
        strict cut, which counts only tumours with a strong drop in Y DNA.
      </p>
    </>
  );
}

/** Exploratory: DNA methylation at the start of XIST in the males that switched XIST on. */
function MethylationCheck({tumours, cuts}: {tumours: Row[]; cuts: Cuts}) {
  const has = tumours.filter(r => r.methXist !== null && r.methXist !== undefined);
  const typMale = has.filter(r => r.recordedSex === 'male' && patternOf(r, cuts) === 'typical male');
  const typFemale = has.filter(r => r.recordedSex === 'female' && patternOf(r, cuts) === 'typical female');
  const bothOn = has.filter(r => r.recordedSex === 'male' && patternOf(r, cuts) === 'both on');
  const medM = median(typMale.map(r => r.methXist!));
  const medF = median(typFemale.map(r => r.methXist!));
  const medB = median(bothOn.map(r => r.methXist!));
  // Same rule the student chose for chrY: halfway between the two typical groups.
  const cut = (medM + medF) / 2;
  const low = bothOn.filter(r => r.methXist! < cut);
  const males = has.filter(r => r.recordedSex === 'male');
  const xs = males.map(r => r.xist);
  const ys = males.map(r => r.methXist!);
  const mx = avg(xs);
  const my = avg(ys);
  const corr =
    xs.reduce((s, x, i) => s + (x - mx) * (ys[i] - my), 0) /
    Math.sqrt(xs.reduce((s, x) => s + (x - mx) ** 2, 0) * ys.reduce((s, y) => s + (y - my) ** 2, 0));
  const guessRight = bothOn.length > 0 && low.length > bothOn.length / 2;
  const pts = (g: Row[]) => g.map(r => ({x: r.xist, y: r.methXist!, sample: r.sample}));
  const others = has.filter(r => !typMale.includes(r) && !typFemale.includes(r) && !bothOn.includes(r));

  return (
    <>
      <h4>What switched XIST on? DNA methylation</h4>
      <p>
        Cells can switch a gene off by putting small chemical marks (<strong>methylation</strong>) on the DNA at the start of
        the gene. In men, the start of XIST is mostly methylated, which keeps it off; in women it is about half methylated,
        because the copy on the inactive X is unmarked and makes XIST
        <Cite ids={[13]} />. Unmarked XIST DNA is even used as a sign of testicular cancer in men
        <Cite ids={[14]} />. TCGA measured methylation (from 0, no marks, to 1, fully marked) in {has.length} of the tumours.
        We average the 5 probes at the start of XIST that differ between normal male and female kidney.
      </p>
      <p>
        <strong>My guess before looking:</strong> in the males with XIST switched on, the methylation will be mostly lower,
        like in women.
      </p>
      <div role="img" aria-label="Scatter plot of tumours: XIST expression on the horizontal axis, XIST methylation on the vertical axis. Typical males are high on methylation and low on XIST; typical females are lower on methylation and high on XIST; the males with XIST on sit mostly at male-like methylation." style={{width: '100%', height: 380}}>
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{top: 8, right: 24, bottom: 40, left: 24}}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis type="number" dataKey="x" name="XIST expression" tick={{fontSize: 16}} label={{value: 'XIST expression (log2)', position: 'insideBottom', offset: -28, fontSize: 16}} />
            <YAxis type="number" dataKey="y" name="methylation" domain={[0.4, 1]} tick={{fontSize: 16}} label={{value: 'XIST methylation', angle: -90, position: 'insideLeft', fontSize: 16, dy: 60}} />
            <Tooltip formatter={(v: unknown) => Number(v).toFixed(2)} />
            <Legend verticalAlign="top" wrapperStyle={{fontSize: 16}} />
            <ReferenceLine y={cut} stroke="#374151" strokeDasharray="6 4" label={{value: 'cut', position: 'insideTopLeft', fontSize: 16}} />
            <Scatter name="typical male" data={pts(typMale)} fill={COLORS.male} />
            <Scatter name="typical female" data={pts(typFemale)} fill={COLORS.female} shape="triangle" />
            <Scatter name="male, XIST on (both on)" data={pts(bothOn)} fill="#0f766e" shape="diamond" />
            <Scatter name="other" data={pts(others)} fill={COLORS.flag} shape="cross" />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <p>
        Typical male tumours have a median methylation of {medM.toFixed(2)}, typical female tumours {medF.toFixed(2)}; we call
        a value <strong>female-like</strong> below the halfway point, {cut.toFixed(2)} (the same rule as for the Y copy
        number). Only <strong>{low.length}</strong> of {bothOn.length} males with XIST on {low.length === 1 ? 'is' : 'are'} female-like. As a group they sit
        just a little lower than typical males (median {medB.toFixed(2)} against {medM.toFixed(2)}), and in male tumours more
        XIST goes with a little less methylation (correlation {corr.toFixed(2)}). My guess was{' '}
        <strong>{guessRight ? 'right' : 'wrong'}</strong>.
      </p>
      <p>
        So in most of these tumours, the start of XIST keeps most of its “off” marks. One explanation that fits: only some of
        the tumour’s cells switched XIST on (and lost the marks), so the average over the whole sample drops only a little.
        Methylation also gives a third check on the clear disagreements: see the last column of the table above.
      </p>
    </>
  );
}

const cell = {border: '1px solid #9ca3af', padding: '6px 10px', textAlign: 'left' as const};

export default function App() {
  const normals = useMemo(() => rows.filter(r => r.tissue === 'normal'), []);
  const tumours = useMemo(() => rows.filter(r => r.tissue === 'tumour'), []);
  const w = useMemo(() => fit(normals, PENALTY), [normals]);
  const fits = useMemo(
    () => [...OTHER_PENALTIES.slice(0, 1), PENALTY, ...OTHER_PENALTIES.slice(1)].map(pen => ({pen, w: fit(normals, pen)})),
    [normals],
  );
  const [open, setOpen] = useState(false);
  const [selected, setSelected] = useState<string[]>([]);
  const [selectNote, setSelectNote] = useState('');
  const toggle = (sample: string) => {
    setSelected(prev => {
      if (prev.includes(sample)) return prev.filter(s => s !== sample);
      return prev.length >= MAX_SELECTED ? prev : [...prev, sample];
    });
    const full = selected.length >= MAX_SELECTED && !selected.includes(sample);
    setSelectNote(full ? `You can select up to ${MAX_SELECTED} samples. Unselect one first.` : '');
  };
  const clearSelection = () => {
    setSelected([]);
    setSelectNote('');
  };

  // XIST cut-off: halfway between the average XIST of recorded males and females in normal tissue.
  const xistCut =
    (avg(normals.filter(r => r.recordedSex === 'male').map(r => r.xist)) +
      avg(normals.filter(r => r.recordedSex === 'female').map(r => r.xist))) /
    2;

  // Y-score cut-off, made the same way.
  const yCut =
    (avg(normals.filter(r => r.recordedSex === 'male').map(r => r.yScore)) +
      avg(normals.filter(r => r.recordedSex === 'female').map(r => r.yScore))) /
    2;
  const cuts: Cuts = {
    xist: xistCut,
    y: yCut,
    yLowMale: Math.min(...normals.filter(r => r.recordedSex === 'male').map(r => r.yScore)),
  };

  const normalFlags = normals.filter(r => isFlag(w, r));
  const [lo, hi] = binomRange(normalFlags.length, normals.length);
  const normalFlagSet = new Set(normalFlags.map(r => r.sample));
  const normalByPatient = new Map(normals.map(r => [r.patient, r]));

  // Unusual normals: far outside their group's usual range on the "other sex" gene (spotted by the student in the plot).
  const unusual = normals.filter(r => (r.recordedSex === 'male' ? r.xist > 3 : r.yScore > 3));
  const tumourByPatient = new Map(tumours.map(r => [r.patient, r]));

  // ----- Locked test set: everything below uses tumours, and is shown only after the button is pressed.
  const tumourFlags = open ? tumours.filter(r => isFlag(w, r)) : [];
  const explain = (r: Row) => {
    const pattern = explainPattern(r, cuts);
    const n = normalByPatient.get(r.patient);
    const pair = !n
      ? 'no normal sample'
      : isFlag(w, n)
        ? 'normal disagrees too: label error or swap'
        : 'normal agrees with label: change in the tumour';
    return {pattern, pair};
  };

  const cal = open ? calibrate(w, tumours) : null;
  const calib = cal ? cal.groups : [];
  const averageGap = cal ? cal.averageGap : NaN;
  const calibWord = cal ? cal.word : '';
  const guessHit = tumourFlags.length >= 3 && tumourFlags.length <= 10;

  return (
    <main
      style={{fontFamily: 'system-ui, sans-serif', fontSize: 18, lineHeight: 1.5, maxWidth: 860, margin: '24px auto', padding: 16, color: '#111827'}}
    >
      <div
        role="status"
        aria-live="polite"
        style={selectNote ? {position: 'fixed', bottom: 16, left: 16, right: 16, maxWidth: 520, margin: '0 auto', background: '#111827', color: 'white', padding: '10px 14px', borderRadius: 8, zIndex: 10} : {position: 'absolute', left: -9999}}
      >
        {selectNote}
      </div>
      <h1 style={{fontSize: 30}}>Is the recorded sex wrong, or did the tumour lose its Y chromosome?</h1>
      <p>
        Hospitals record each patient’s sex, and the cells record it too, in their genes. When the two disagree, either the
        record is wrong, or the cancer cells changed. This page asks which one it is, for kidney tumours.
      </p>
      <Background />

      <h2>The question</h2>
      <p>
        If a model learns recorded sex from <strong>normal kidney tissue</strong>, which kidney tumours (TCGA-KIRC) does it
        confidently disagree with (more than {pct(CONFIDENT, 0)} sure of the other sex)? Do those cases look like label
        errors, or like Y-chromosome loss?
      </p>

      <h2>My guess before looking</h2>
      <p>Out of about 500 tumours, the model will confidently disagree with <strong>3 to 10</strong>.</p>

      <h2>The model</h2>
      <p>
        <strong>Story:</strong> for each sample, compute <em>x₁</em> = XIST expression and <em>x₂</em> = the Y-score, the
        average expression of five Y genes (<em>RPS4Y1, DDX3Y, KDM5D, UTY, EIF1AY</em>), all on a log2 scale. The sample
        is recorded male with chance σ(w₀ + w₁·x₁ + w₂·x₂), independently of the other samples. This is logistic
        regression with three <strong>parameters</strong>: w₀, w₁ and w₂.
      </p>
      <p>
        <strong>Training data:</strong> only the {normals.length} normal kidney samples ({normals.filter(r => r.recordedSex === 'male').length}{' '}
        recorded male, {normals.filter(r => r.recordedSex === 'female').length} recorded female). All {tumours.length} tumours
        are the <strong>locked test set</strong>.
      </p>
      <p>
        <strong>One extra rule:</strong> in normal tissue the two sexes separate almost perfectly. Then the best score
        keeps rising as the weights grow, and the model becomes more and more sure of itself. To stop this, we subtract a
        small penalty, {PENALTY} × (w₁² + w₂²) / 2, from the score while fitting. It gently pulls the weights toward zero.
      </p>

      <h2>Fit on normal tissue</h2>
      <p>
        Best parameters: w₀ = {w[0].toFixed(2)}, w₁ = {w[1].toFixed(2)}, w₂ = {w[2].toFixed(2)}. Training score:{' '}
        {score(w, normals).toFixed(2)} (log₁₀ likelihood; higher is better), or {(score(w, normals) / normals.length).toFixed(3)}{' '}
        per sample.
      </p>
      <ExprScatter
        label="Scatter plot of normal kidney samples: XIST on the horizontal axis, Y-score on the vertical axis, coloured by recorded sex. The dashed line is where the model gives a 50% chance of male."
        data={normals}
        w={w}
        flagged={normalFlagSet}
        selected={selected}
        onToggle={toggle}
        onClear={clearSelection}
      />
      <p>
        In normal tissue, the model confidently disagrees with <strong>{normalFlags.length}</strong> of {normals.length}{' '}
        samples. Normal tissue rarely loses the Y chromosome, so these disagreements are mostly label errors or sample
        swaps. With so few samples, the true rate is uncertain: a binomial model says that seeing {normalFlags.length} of{' '}
        {normals.length} is not surprising for any rate from {pct(lo)} to {pct(hi)}.
      </p>

      <h2>Three unusual normal samples</h2>
      <p>
        Three normal samples sit far from their group in the plot. Two recorded males have fully male Y genes, but XIST
        around 4 to 6 (typical male: below 1; typical female: about 12). One recorded female has normal female XIST, but
        all five Y genes switched on at a medium level, about 10 to 15 times lower than in a male. Their labels fit the main
        signal, so they don't look like label errors. They look more like <strong>mixed samples</strong>, for example a little
        material from another person's sample. We kept them in the training data, because removing samples that look odd
        would be choosing data to fit the story.
      </p>
      <table style={{borderCollapse: 'collapse', width: '100%', fontSize: 16}}>
        <caption style={{textAlign: 'left', marginBottom: 6}}>
          The unusual normal samples (log2 expression).
          {open ? ' The last columns show the same patient’s tumour, from the locked test set.' : ''}
        </caption>
        <thead>
          <tr>
            <th style={cell}>Sample</th>
            <th style={cell}>Recorded</th>
            <th style={cell}>XIST</th>
            <th style={cell}>Y-score</th>
            <th style={cell}>Chance of recorded sex</th>
            {open && (
              <>
                <th style={cell}>Tumour XIST</th>
                <th style={cell}>Tumour Y-score</th>
                <th style={cell}>Tumour chance of recorded sex</th>
              </>
            )}
          </tr>
        </thead>
        <tbody>
          {unusual.map(r => {
            const t = tumourByPatient.get(r.patient);
            return (
              <tr key={r.sample}>
                <td style={cell}>{r.sample}</td>
                <td style={cell}>{r.recordedSex}</td>
                <td style={cell}>{r.xist.toFixed(1)}</td>
                <td style={cell}>{r.yScore.toFixed(1)}</td>
                <td style={cell}>{pct(pRecorded(w, r), 2)}</td>
                {open && (
                  <>
                    <td style={cell}>{t ? t.xist.toFixed(1) : '–'}</td>
                    <td style={cell}>{t ? t.yScore.toFixed(1) : '–'}</td>
                    <td style={cell}>{t ? pct(pRecorded(w, t), 2) : 'no tumour'}</td>
                  </>
                )}
              </tr>
            );
          })}
        </tbody>
      </table>

      <h2>The locked test set: {tumours.length} tumours</h2>
      {!open ? (
        <>
          <p>Open this once, at the end, after the model and the guess are fixed.</p>
          <button
            type="button"
            onClick={() => setOpen(true)}
            style={{fontSize: 18, padding: '10px 18px', background: '#1d4ed8', color: 'white', border: 'none', borderRadius: 6, cursor: 'pointer'}}
          >
            Open the locked test set
          </button>
        </>
      ) : (
        <>
          <p>
            Test score: {score(w, tumours).toFixed(2)}, or {(score(w, tumours) / tumours.length).toFixed(3)} per sample (compare
            with {(score(w, normals) / normals.length).toFixed(3)} per sample in training).
          </p>
          <ExprScatter
            label="Scatter plot of kidney tumours: XIST on the horizontal axis, Y-score on the vertical axis, coloured by recorded sex. Black crosses are confident disagreements. The dashed line is where the model gives a 50% chance of male."
            data={tumours}
            w={w}
            flagged={new Set(tumourFlags.map(r => r.sample))}
            selected={selected}
            onToggle={toggle}
            onClear={clearSelection}
          />
          <p>
            The model confidently disagrees with <strong>{tumourFlags.length}</strong> of {tumours.length} tumours (
            {pct(tumourFlags.length / tumours.length)}, against {pct(normalFlags.length / normals.length)} in normal tissue). My
            guess was 3 to 10, so the guess was <strong>{guessHit ? 'right' : 'wrong'}</strong>.
          </p>
          <p>
            <strong>A limit of this model:</strong> it can't flag Y loss when XIST is also off. A sample with no XIST and no Y
            gets σ(w₀) = {pct(sigmoid(w[0]), 0)} chance of male, because in normal tissue “female” always meant “XIST on”. So a
            male tumour that lost its Y still looks male to the model. This matters, because Y loss is reported in about 40%
            of male clear cell kidney tumours
            <Cite ids={[4, 5]} />. Here, {tumours.filter(r => r.recordedSex === 'male' && patternOf(r, cuts) === 'neither on').length}{' '}
            recorded male tumours have neither gene on; you can find them with the Pattern filter in the table below.
          </p>

          {tumourFlags.length > 0 && (
            <table style={{borderCollapse: 'collapse', width: '100%', fontSize: 16}}>
              <caption style={{textAlign: 'left', marginBottom: 6}}>
                Each confident disagreement. A gene counts as “on” above the halfway point between the male and female
                averages in normal tissue: XIST above {xistCut.toFixed(1)}, Y-score above {yCut.toFixed(1)}.
              </caption>
              <thead>
                <tr>
                  <th style={cell}>Sample</th>
                  <th style={cell}>Recorded</th>
                  <th style={cell}>Chance of recorded sex</th>
                  <th style={cell}>XIST pattern</th>
                  <th style={cell}>Matched normal</th>
                </tr>
              </thead>
              <tbody>
                {tumourFlags.map(r => {
                  const e = explain(r);
                  return (
                    <tr key={r.sample}>
                      <td style={cell}>{r.sample}</td>
                      <td style={cell}>{r.recordedSex}</td>
                      <td style={cell}>{pct(pRecorded(w, r), 2)}</td>
                      <td style={cell}>{e.pattern}</td>
                      <td style={cell}>{e.pair}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}

          <h3>Calibration on the test set</h3>
          <table style={{borderCollapse: 'collapse', width: '100%', fontSize: 16}}>
            <caption style={{textAlign: 'left', marginBottom: 6}}>
              Tumours grouped by the model's chance of male, compared with the fraction recorded male.
            </caption>
            <thead>
              <tr>
                <th style={cell}>Chance of male</th>
                <th style={cell}>Tumours</th>
                <th style={cell}>Average predicted</th>
                <th style={cell}>Fraction recorded male</th>
              </tr>
            </thead>
            <tbody>
              {calib.map(c => (
                <tr key={c.range}>
                  <td style={cell}>{c.range}</td>
                  <td style={cell}>{c.n}</td>
                  <td style={cell}>{c.n ? pct(c.predicted) : '–'}</td>
                  <td style={cell}>{c.n ? pct(c.observed) : '–'}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p>
            Average gap: <strong>{pct(averageGap, 2)}</strong> (the gap between predicted and observed in each group,
            averaged over all tumours). The model is <strong>{calibWord}</strong> on tumours
            {calibWord === 'calibrated' ? ' (average gap below 2%).' : '.'}
          </p>
        </>
      )}

      <h2>Explore every sample</h2>
      <p>
        Filter the samples, or click a sample name to select it and highlight it in the plots (up to 5; clicking a point in a plot selects it here too).
        The pattern uses both genes: “on” means above the halfway point between male and female normals (XIST{' '}
        {xistCut.toFixed(1)}, Y-score {yCut.toFixed(1)}).{open ? '' : ' Tumours appear here after the locked test set is opened.'}
      </p>
      <SampleExplorer
        data={open ? rows : normals}
        w={w}
        cuts={cuts}
        selected={selected}
        onToggle={toggle}
        onClear={clearSelection}
        open={open}
      />

      <h2>How much does the penalty matter?</h2>
      <p>
        The penalty decides how sure the model gets, and so how many tumours cross the {pct(CONFIDENT, 0)} line. Penalty{' '}
        {PENALTY} is the main result, chosen before opening the test set. The others show what would change with a weaker
        or a stronger pull. The normal samples can't settle this: they separate perfectly, so they always favour the
        weakest penalty, while the tumours are different tissue.
      </p>
      <table style={{borderCollapse: 'collapse', width: '100%', fontSize: 16}}>
        <caption style={{textAlign: 'left', marginBottom: 6}}>
          The same model fitted with three penalties.{open ? '' : ' Tumour columns appear after the locked test set is opened.'}
        </caption>
        <thead>
          <tr>
            <th style={cell}>Penalty</th>
            <th style={cell}>w₁ (XIST)</th>
            <th style={cell}>w₂ (Y)</th>
            <th style={cell}>Least sure normal</th>
            <th style={cell}>Normals flagged</th>
            {open && (
              <>
                <th style={cell}>Tumours flagged</th>
                <th style={cell}>Test score</th>
                <th style={cell}>Average gap</th>
              </>
            )}
          </tr>
        </thead>
        <tbody>
          {fits.map(f => {
            const c = open ? calibrate(f.w, tumours) : null;
            return (
              <tr key={f.pen} style={f.pen === PENALTY ? {fontWeight: 700} : undefined}>
                <td style={cell}>
                  {f.pen}
                  {f.pen === PENALTY ? ' (main)' : ''}
                </td>
                <td style={cell}>{f.w[1].toFixed(2)}</td>
                <td style={cell}>{f.w[2].toFixed(2)}</td>
                <td style={cell}>{pct(Math.min(...normals.map(r => pRecorded(f.w, r))), 2)}</td>
                <td style={cell}>{normals.filter(r => isFlag(f.w, r)).length}</td>
                {open && c && (
                  <>
                    <td style={cell}>{tumours.filter(r => isFlag(f.w, r)).length}</td>
                    <td style={cell}>{score(f.w, tumours).toFixed(2)}</td>
                    <td style={cell}>
                      {pct(c.averageGap, 2)} ({c.word})
                    </td>
                  </>
                )}
              </tr>
            );
          })}
        </tbody>
      </table>

      {open && (
        <>
          <Exploratory normals={normals} tumours={tumours} w={w} cuts={cuts} />

          <h2>What it means</h2>
          <p>
            On the training set there was no disagreemnt in the data , no erros in labelling, at also no Y losses (that is expected because we are working with normal samples). So we get a model that is highly calibrated. Once we open the test, the four tumours that the model confidently disagrees with (0.8%) look like label errors or sample swaps rather than Y-chromosome loss: both “females” carry Y DNA and show a full male profile, while both “males” lack Y DNA and express XIST at female levels. Also, we should consider a limitation: a model can show that a label
            and the genes disagree, but it can't prove which one is wrong. That means, in cases where Y chromosome is lost (15% of male tomours in DNA , or 17% in RNA expression, correlated with KDM5C mutation), but if XIST is still of, the model will still flag it as "male". That means we can detect sample swaps but not Y loss. It is interesting to note as well that when we see that RNA expression disagrees clearly with the clinical sex, the most probably error is a metadata one (sample swap or bad gender introduced), however when the signal is not so clear, that means the biology of the tumour might be showing up.
            The model can prove that a label and a cell disagree, however, it still needs the clinical info to contrast it
          </p>
        </>
      )}

      <References />

      <p style={{fontSize: 16, marginTop: 32}}>
        Data: TCGA-KIRC (The Cancer Genome Atlas, kidney renal clear cell carcinoma) gene expression (IlluminaHiSeq,
        log2(RSEM+1)) and clinical table, from the UCSC Xena TCGA hub,{' '}
        <a href="https://xenabrowser.net/datapages/?cohort=TCGA%20Kidney%20Clear%20Cell%20Carcinoma%20(KIRC)">
          xenabrowser.net
        </a>
        . Copy number (SNP6 segments and GISTIC2 by gene) and DNA methylation (Illumina 450k) from the same hub; mutations
        from the MC3 project (gene level), also via UCSC Xena. TCGA open-access data. Real data, not simulated. The cell diagram was drawn for this page.
      </p>
    </main>
  );
}
