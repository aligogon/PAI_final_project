// Background for readers new to biology: an intro, a drawn diagram (made for this project, not a photo),
// the possible explanations for a mismatch, and the reference list.

export const REFERENCES = [
  {
    id: 1,
    text: 'Brown CJ, et al. A gene from the region of the human X inactivation centre is expressed exclusively from the inactive X chromosome. Nature 349:38–44 (1991).',
    url: 'https://doi.org/10.1038/349038a0',
  },
  {
    id: 2,
    text: 'Skaletsky H, et al. The male-specific region of the human Y chromosome is a mosaic of discrete sequence classes. Nature 423:825–837 (2003).',
    url: 'https://doi.org/10.1038/nature01722',
  },
  {
    id: 3,
    text: 'Toker L, Feng M, Pavlidis P. Whose sample is it anyway? Widespread misannotation of samples in transcriptomics studies. F1000Research 5:2103 (2016).',
    url: 'https://pmc.ncbi.nlm.nih.gov/articles/PMC5034794/',
  },
  {
    id: 4,
    text: 'Arseneault M, et al. Loss of chromosome Y leads to down regulation of KDM5D and KDM6C epigenetic modifiers in clear cell renal cell carcinoma. Scientific Reports 7:44876 (2017).',
    url: 'https://doi.org/10.1038/srep44876',
  },
  {
    id: 5,
    text: 'Büscheck F, et al. Y-chromosome loss is frequent in male renal tumors. Annals of Translational Medicine 9(3):209 (2021).',
    url: 'https://doi.org/10.21037/atm-20-3061',
  },
  {
    id: 6,
    text: 'Qi M, et al. Loss of chromosome Y in primary tumors. Cell 186:3125–3136 (2023).',
    url: 'https://pubmed.ncbi.nlm.nih.gov/37385248/',
  },
  {
    id: 7,
    text: 'Sadagopan A, et al. Somatic XIST activation and features of X chromosome inactivation in male human cancers. Cell Systems 13:932–944 (2022).',
    url: 'https://doi.org/10.1016/j.cels.2022.10.002',
  },
  {
    id: 8,
    text: 'Aran D, Sirota M, Butte AJ. Systematic pan-cancer analysis of tumour purity. Nature Communications 6:8971 (2015).',
    url: 'https://doi.org/10.1038/ncomms9971',
  },
  {
    id: 9,
    text: 'The Cancer Genome Atlas Research Network. Comprehensive molecular characterization of clear cell renal cell carcinoma. Nature 499:43–49 (2013).',
    url: 'https://doi.org/10.1038/nature12222',
  },
  {
    id: 10,
    text: 'Müller M, Zodel K, Abhari BA, Cuomo F, Nizamuddin S, Metzger P, Boerries M, Timmers HTM, Frew IJ. KDM5C and KDM5D mutations have different consequences in clear cell renal cell carcinoma cells. Communications Biology 8:244 (2025).',
    url: 'https://doi.org/10.1038/s42003-025-07695-8',
  },
  {
    id: 11,
    text: 'Ellrott K, et al. Scalable open science approach for mutation calling of tumor exomes using multiple genomic pipelines. Cell Systems 6:271–281 (2018).',
    url: 'https://doi.org/10.1016/j.cels.2018.03.002',
  },
  {
    id: 12,
    text: 'Mermel CH, et al. GISTIC2.0 facilitates sensitive and confident localization of the targets of focal somatic copy-number alteration in human cancers. Genome Biology 12:R41 (2011).',
    url: 'https://doi.org/10.1186/gb-2011-12-4-r41',
  },
  {
    id: 13,
    text: 'Chapman AG, Cotton AM, Kelsey AD, Brown CJ. Differentially methylated CpG island within human XIST mediates alternative P2 transcription and YY1 binding. BMC Genetics 15:89 (2014).',
    url: 'https://doi.org/10.1186/s12863-014-0089-4',
  },
  {
    id: 14,
    text: 'Kawakami T, Okamoto K, Ogawa O, Okada Y. XIST unmethylated DNA fragments in male-derived plasma as a tumour marker for testicular cancer. Lancet 363:40–42 (2004).',
    url: 'https://pubmed.ncbi.nlm.nih.gov/14723995/',
  },
];

/** A citation like [4], linking to the reference list at the bottom of the page. */
export function Cite({ids}: {ids: number[]}) {
  return (
    <span>
      {' '}[
      {ids.map((id, i) => (
        <span key={id}>
          {i > 0 && ', '}
          <a href={`#ref-${id}`} aria-label={`reference ${id}`}>
            {id}
          </a>
        </span>
      ))}
      ]
    </span>
  );
}

/** A chromosome drawn as an X: two crossing thick lines. */
function XChrom({x, y, color}: {x: number; y: number; color: string}) {
  return (
    <g stroke={color} strokeWidth={14} strokeLinecap="round">
      <line x1={x - 22} y1={y - 40} x2={x + 22} y2={y + 40} />
      <line x1={x + 22} y1={y - 40} x2={x - 22} y2={y + 40} />
    </g>
  );
}

/** The Y chromosome: a short V on top of a stem. */
function YChrom({x, y, color}: {x: number; y: number; color: string}) {
  return (
    <g stroke={color} strokeWidth={14} strokeLinecap="round">
      <line x1={x - 16} y1={y - 28} x2={x} y2={y - 4} />
      <line x1={x + 16} y1={y - 28} x2={x} y2={y - 4} />
      <line x1={x} y1={y - 4} x2={x} y2={y + 26} />
    </g>
  );
}

/** One RNA molecule, drawn as a short wavy strand, centred at (x, y) and turned by `angle` degrees. */
function Rna({x, y, angle, color}: {x: number; y: number; angle: number; color: string}) {
  return (
    <path
      d="M -10 0 q 2.5 -5 5 0 t 5 0 t 5 0 t 5 0"
      transform={`translate(${x} ${y}) rotate(${angle})`}
      fill="none"
      stroke={color}
      strokeWidth={3.5}
      strokeLinecap="round"
    />
  );
}

const XIST_RNA = '#7c3aed';
const Y_RNA = '#1e40af';

function CellDiagram() {
  // XIST RNA: many strands lying along both arms of the inactive X (centre 252, 155), covering it.
  const coat: number[][] = [];
  [-0.9, -0.6, -0.3, 0.3, 0.6, 0.9].forEach((t, i) => {
    const side = i % 2 ? 11 : -11; // alternate sides of each arm
    coat.push([252 + 22 * t + side, 155 + 40 * t, 60]); // along the "\" arm
    coat.push([252 - 22 * t - side, 155 + 40 * t, -60]); // along the "/" arm
  });
  coat.push([252, 140, 0], [252, 170, 0], [240, 155, 90], [264, 155, 90]); // around the centre
  // Y-gene RNA: strands made at the Y and floating away into the cell.
  const yRna = [
    [700, 112, 20],
    [716, 145, -15],
    [720, 180, 35],
    [705, 212, -25],
    [684, 236, 10],
    [690, 128, 50],
  ];
  return (
    <svg viewBox="0 0 820 380" role="img" style={{width: '100%', height: 'auto', margin: '12px 0'}}>
      <title>
        Diagram. Left: a female cell with two X chromosomes; one X is switched off and covered by many XIST RNA molecules.
        Right: a male cell with one X and one Y chromosome; RNA molecules made from Y genes float away from the Y. Each RNA
        molecule is drawn as a short wavy line.
      </title>
      {/* Female cell */}
      <text x={200} y={26} fontSize={20} fontWeight={700} textAnchor="middle" fill="#111827">
        Female cell (XX)
      </text>
      <circle cx={200} cy={155} r={115} fill="#fff7ed" stroke="#9a3412" strokeWidth={2} />
      <XChrom x={150} y={155} color="#c2410c" />
      <XChrom x={252} y={155} color="#9ca3af" />
      {coat.map(([x, y, a]) => (
        <Rna key={`${x}-${y}`} x={x} y={y} angle={a} color={XIST_RNA} />
      ))}
      <text x={150} y={300} fontSize={16} textAnchor="middle" fill="#111827">
        active X
      </text>
      <text x={262} y={300} fontSize={16} textAnchor="middle" fill="#5b21b6">
        inactive X,
      </text>
      <text x={262} y={320} fontSize={16} textAnchor="middle" fill="#5b21b6">
        covered by XIST RNA
      </text>

      {/* Male cell */}
      <text x={620} y={26} fontSize={20} fontWeight={700} textAnchor="middle" fill="#111827">
        Male cell (XY)
      </text>
      <circle cx={620} cy={155} r={115} fill="#eff6ff" stroke="#1e3a8a" strokeWidth={2} />
      <XChrom x={575} y={155} color="#c2410c" />
      <YChrom x={665} y={160} color="#1d4ed8" />
      {yRna.map(([x, y, a]) => (
        <Rna key={`${x}-${y}`} x={x} y={y} angle={a} color={Y_RNA} />
      ))}
      <text x={555} y={300} fontSize={16} textAnchor="middle" fill="#111827">
        active X,
      </text>
      <text x={555} y={320} fontSize={16} textAnchor="middle" fill="#111827">
        no XIST
      </text>
      <text x={700} y={300} fontSize={16} textAnchor="middle" fill={Y_RNA}>
        Y, making RNA
      </text>
      <text x={700} y={320} fontSize={16} textAnchor="middle" fill={Y_RNA}>
        from Y genes
      </text>

      {/* Key */}
      <Rna x={300} y={360} angle={0} color={XIST_RNA} />
      <Rna x={330} y={360} angle={0} color={Y_RNA} />
      <text x={352} y={366} fontSize={16} fill="#111827">
        = one RNA molecule (a copy made from a gene)
      </text>
    </svg>
  );
}

const card = {border: '1px solid #9ca3af', borderRadius: 8, padding: '10px 14px', background: '#f9fafb'};

export function Background() {
  return (
    <>
      <h2>Background</h2>
      <p>
        Every human cell carries its DNA packed into 46 <strong>chromosomes</strong>, in 23 pairs. One pair decides sex:
        females usually have two X chromosomes (XX), and males have one X and one Y (XY).
      </p>
      <p>
        A <strong>gene</strong> is a recipe written in the DNA. When a cell uses a recipe, it makes copies of a message
        molecule called RNA. A gene’s <strong>expression</strong> is how many copies the cell makes. In this project, the Cancer Genome Atlas (TCGA) measured the
        expression of about 20,000 genes in every sample, by reading the RNA (RNA sequencing). The values here are on a
        log2 scale: +1 means twice as many copies, and a value near 0 means almost none.
      </p>
      <p>
        <strong>XIST gene (X-inactive specific transcript), the female signal.</strong> A female cell has two X chromosomes but for some genes, needs only one working copy, so
        in each female cell one X is switched off. The gene <em>XIST</em> makes an RNA that covers the X being switched
        off, and it is made only from that inactive X
        <Cite ids={[1]} />. So XIST is high in female cells and almost zero in male cells.
      </p>
      <p>
        <strong>Y genes, the male signal.</strong> Only male cells have a Y chromosome. We use five Y genes that are
        active in most tissues (<em>RPS4Y1, DDX3Y, KDM5D, UTY, EIF1AY</em>) and average them into one{' '}
        <strong>Y-score</strong>. Many Y genes have a similar partner gene on the X chromosome
        <Cite ids={[2]} />, so a single gene can be measured with some noise; averaging five makes the score steadier.
      </p>
      <CellDiagram />
      <p>
        <strong>The data.</strong> The Cancer Genome Atlas (TCGA) is a public project that measured thousands of tumours.
        For some patients it also measured nearby normal tissue. Here we use kidney renal clear cell carcinoma (KIRC), the
        most common kind of kidney cancer
        <Cite ids={[9]} />. Each patient’s sex comes from the clinical record, which people typed in.
      </p>
      <p>
        <strong>Why would the label and the genes disagree?</strong> Checks like this one find at least one sample whose
        genes disagree with its recorded sex in almost half of public gene-expression studies
        <Cite ids={[3]} />. But a tumour is not a normal tissue: the cancer cells themselves can change. These are the
        explanations we consider:
      </p>
      <div style={{display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 12, margin: '8px 0 16px'}}>
        <div style={card}>
          <strong>1. Label error or sample swap.</strong> The genes show the full pattern of the other sex: XIST on and no
          Y in a “male”, or Y on and no XIST in a “female”
          <Cite ids={[3]} />.
        </div>
        <div style={card}>
          <strong>2. Y loss in the tumour.</strong> The cancer cells of a man lose the Y chromosome: the Y genes drop and
          XIST stays off. This is found in about 40% of male clear cell kidney tumours
          <Cite ids={[4, 5]} />, and in many other cancers
          <Cite ids={[6]} />. A tumour sample also contains normal cells that keep their Y
          <Cite ids={[8]} />, so the Y signal drops but rarely reaches zero.
        </div>
        <div style={card}>
          <strong>3. XIST switched on in a male tumour.</strong> Some male cancers switch XIST on, sometimes together with
          an extra copy of the X chromosome. In one large study, about 4% of male cancers did this
          <Cite ids={[7]} />. The Y genes stay on.
        </div>
        <div style={card}>
          <strong>4. XIST switched off in a female tumour.</strong> Some female cancers lose XIST
          <Cite ids={[7]} /> or lose an X chromosome
          <Cite ids={[4]} />. The female signal drops, and there is still no Y.
        </div>
        <div style={card}>
          <strong>5. A mixed sample.</strong> A little material from another person’s sample ends up in this one (our
          suggestion, not tested here). Both signals are partly on.
        </div>
      </div>
    </>
  );
}

export function References() {
  return (
    <>
      <h2>References</h2>
      <ol style={{paddingLeft: 24}}>
        {REFERENCES.map(r => (
          <li key={r.id} id={`ref-${r.id}`} style={{marginBottom: 6}}>
            {r.text} <a href={r.url}>{r.url.replace('https://', '')}</a>
          </li>
        ))}
      </ol>
    </>
  );
}
