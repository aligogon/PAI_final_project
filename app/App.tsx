// Sex labels in TCGA-KIRC: label errors or Y-chromosome loss?
// Real data (not simulated): TCGA-KIRC expression and clinical data from the UCSC Xena TCGA hub,
// cut down by data-prep/prepare_kirc.py.
import {useEffect, useMemo, useRef, useState} from 'react';
import {
  CartesianGrid,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import rawRows from './kirc_sex.json';

type Row = {
  sample: string;
  patient: string;
  tissue: 'normal' | 'tumour';
  recordedSex: 'male' | 'female';
  xist: number;
  yScore: number;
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

type Cuts = {xist: number; y: number};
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
      <div style={{color: '#4b5563'}}>Click to select it in the table</div>
    </div>
  );
}

function ExprScatter({
  label,
  data,
  w,
  flagged,
  selected,
  onSelect,
}: {
  label: string;
  data: Row[];
  w: number[];
  flagged: Set<string>;
  selected: string | null;
  onSelect: (sample: string) => void;
}) {
  const xs = data.map(r => r.xist);
  const xMin = Math.floor(Math.min(...xs));
  const xMax = Math.ceil(Math.max(...xs));
  // Decision line: w0 + w1*x + w2*y = 0, where the model gives 50% male.
  const lineY = (x: number) => -(w[0] + w[1] * x) / w[2];
  const point = (r: Row): Point => ({...r, x: r.xist, y: r.yScore, chance: pRecorded(w, r)});
  const series = (sex: 'male' | 'female') => data.filter(r => r.recordedSex === sex && !flagged.has(r.sample)).map(point);
  const flags = data.filter(r => flagged.has(r.sample)).map(point);
  const sel = data.filter(r => r.sample === selected).map(point);
  const click = (d: {payload?: Point}) => d && d.payload && onSelect(d.payload.sample);
  const ring = (props: {cx?: number; cy?: number}) => (
    <circle cx={props.cx} cy={props.cy} r={10} fill="none" stroke={COLORS.selected} strokeWidth={3} />
  );
  return (
    <>
      <div role="img" aria-label={label} style={{width: '100%', height: 420, marginTop: 16}}>
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{top: 8, right: 24, bottom: 40, left: 24}}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis
              type="number"
              dataKey="x"
              name="XIST"
              domain={[xMin, xMax]}
              tick={{fontSize: 16}}
              label={{value: 'XIST, log2 (horizontal)', position: 'insideBottom', offset: -28, fontSize: 16}}
            />
            <YAxis
              type="number"
              dataKey="y"
              name="Y-score"
              tick={{fontSize: 16}}
              label={{value: 'Y-score, log2 (vertical)', angle: -90, position: 'insideLeft', fontSize: 16, dy: 90}}
            />
            <Tooltip content={<Tip />} />
            <Legend verticalAlign="top" wrapperStyle={{fontSize: 16}} />
            <ReferenceLine
              segment={[
                {x: xMin, y: lineY(xMin)},
                {x: xMax, y: lineY(xMax)},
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
            {sel.length > 0 && <Scatter name="selected sample" data={sel} fill={COLORS.selected} shape={ring} legendType="circle" />}
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <p style={{fontSize: 16}}>
        Hover over a point to see its values; click it to select it in the table “Explore every sample” below.
        {sel.length > 0 && (
          <>
            {' '}
            Selected: <strong>{sel[0].sample}</strong> (purple ring).
          </>
        )}
      </p>
    </>
  );
}

/** Filterable table of every sample. Tumours appear only after the locked test set is opened. */
function SampleExplorer({
  data,
  w,
  cuts,
  selected,
  onSelect,
  open,
}: {
  data: Row[];
  w: number[];
  cuts: Cuts;
  selected: string | null;
  onSelect: (sample: string | null) => void;
  open: boolean;
}) {
  const [text, setText] = useState('');
  const [tissue, setTissue] = useState('all');
  const [sex, setSex] = useState('all');
  const [pattern, setPattern] = useState('all');
  const [onlyFlags, setOnlyFlags] = useState(false);
  const boxRef = useRef<HTMLDivElement>(null);
  const rowRefs = useRef(new Map<string, HTMLTableRowElement>());

  const shown = data
    .filter(r => (text ? (r.sample + ' ' + r.patient).toLowerCase().includes(text.trim().toLowerCase()) : true))
    .filter(r => tissue === 'all' || r.tissue === tissue)
    .filter(r => sex === 'all' || r.recordedSex === sex)
    .filter(r => pattern === 'all' || patternOf(r, cuts) === pattern)
    .filter(r => !onlyFlags || isFlag(w, r))
    .sort((a, b) => pRecorded(w, a) - pRecorded(w, b));
  const selectedHidden = selected !== null && data.some(r => r.sample === selected) && !shown.some(r => r.sample === selected);

  // When a point is clicked in a plot, scroll the table (only the table, not the page) to its row.
  useEffect(() => {
    const row = selected ? rowRefs.current.get(selected) : undefined;
    const box = boxRef.current;
    if (row && box) box.scrollTop = row.offsetTop - box.clientHeight / 2;
  }, [selected]);

  const field = {fontSize: 16, padding: '6px 8px', marginLeft: 6};
  return (
    <>
      <div style={{display: 'flex', flexWrap: 'wrap', gap: '10px 20px', alignItems: 'center', marginBottom: 10}}>
        <label>
          Search
          <input
            type="text"
            value={text}
            onChange={e => setText(e.target.value)}
            placeholder="e.g. TCGA-CJ-5681"
            style={field}
          />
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
          <input type="checkbox" checked={onlyFlags} onChange={e => setOnlyFlags(e.target.checked)} style={{width: 18, height: 18}} />{' '}
          Only confident disagreements
        </label>
      </div>
      <p style={{fontSize: 16, margin: '4px 0'}}>
        Showing {shown.length} of {data.length} samples, least sure first.
        {selectedHidden && ' The selected sample is hidden by the filters.'}
        {selected && (
          <>
            {' '}
            <button type="button" onClick={() => onSelect(null)} style={{fontSize: 16}}>
              Clear selection
            </button>
          </>
        )}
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
            </tr>
          </thead>
          <tbody>
            {shown.map(r => {
              const isSel = r.sample === selected;
              return (
                <tr
                  key={r.sample}
                  ref={el => {
                    if (el) rowRefs.current.set(r.sample, el);
                    else rowRefs.current.delete(r.sample);
                  }}
                  style={isSel ? {background: '#ede9fe', outline: `3px solid ${COLORS.selected}`} : undefined}
                >
                  <td style={cell}>
                    <button
                      type="button"
                      onClick={() => onSelect(isSel ? null : r.sample)}
                      aria-pressed={isSel}
                      title="Select this sample to highlight it in the plot"
                      style={{fontSize: 16, background: 'none', border: 'none', padding: 0, color: '#1d4ed8', textDecoration: 'underline', cursor: 'pointer'}}
                    >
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
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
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
  const [selected, setSelected] = useState<string | null>(null);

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
  const cuts: Cuts = {xist: xistCut, y: yCut};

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
      <h1 style={{fontSize: 30}}>Is the recorded sex wrong, or did the tumour lose its Y chromosome?</h1>
      <p>
        In TCGA, the sex of each patient comes from the clinical record. Gene expression also tells us sex: <em>XIST</em>{' '}
        is switched on in female cells, and genes on the Y chromosome are switched on in male cells. When the two
        disagree, either the label is wrong, or the cells changed. Kidney tumours from men often <strong>lose the Y
        chromosome</strong>.
      </p>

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
        onSelect={setSelected}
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
            onSelect={setSelected}
          />
          <p>
            The model confidently disagrees with <strong>{tumourFlags.length}</strong> of {tumours.length} tumours (
            {pct(tumourFlags.length / tumours.length)}, against {pct(normalFlags.length / normals.length)} in normal tissue). My
            guess was 3 to 10, so the guess was <strong>{guessHit ? 'right' : 'wrong'}</strong>.
          </p>
          <p>
            <strong>A limit of this model:</strong> it can't flag Y loss when XIST is also off. A sample with no XIST and no Y
            gets σ(w₀) = {pct(sigmoid(w[0]), 0)} chance of male, because in normal tissue “female” always meant “XIST on”. So a
            male tumour that lost its Y still looks male to the model. Here, {tumours.filter(r => r.recordedSex === 'male' && patternOf(r, cuts) === 'neither on').length}{' '}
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
        Filter the samples, or click a sample name to highlight it in the plots (click a point in a plot to find it here).
        The pattern uses both genes: “on” means above the halfway point between male and female normals (XIST{' '}
        {xistCut.toFixed(1)}, Y-score {yCut.toFixed(1)}).{open ? '' : ' Tumours appear here after the locked test set is opened.'}
      </p>
      <SampleExplorer data={open ? rows : normals} w={w} cuts={cuts} selected={selected} onSelect={setSelected} open={open} />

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

          <h2>What it means</h2>
          <p>
            <em>To be written by the student, after opening the locked test set.</em> Limit: a model can show that a label
            and the genes disagree, but it can't prove which one is wrong.
          </p>
        </>
      )}

      <p style={{fontSize: 16, marginTop: 32}}>
        Data: TCGA-KIRC (The Cancer Genome Atlas, kidney renal clear cell carcinoma) gene expression (IlluminaHiSeq,
        log2(RSEM+1)) and clinical table, from the UCSC Xena TCGA hub,{' '}
        <a href="https://xenabrowser.net/datapages/?cohort=TCGA%20Kidney%20Clear%20Cell%20Carcinoma%20(KIRC)">
          xenabrowser.net
        </a>
        . TCGA open-access data. Real data, not simulated.
      </p>
    </main>
  );
}
