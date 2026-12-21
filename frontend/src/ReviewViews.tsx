import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { ArrowLeft, ArrowUpRight, ChevronLeft, ChevronRight, FileText, Focus, Minus, Plus, X } from "lucide-react";
import { explain, fields, percent, request, scoped, suggestion } from "./checks";
import type { Box, Document, Evidence, Match, Page, Source, Target } from "./checks";

export function Dialog({ title, close, children }: { title: string; close: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { ref.current?.showModal(); }, []);
  return <dialog className="dialog" ref={ref} onCancel={close} aria-labelledby="dialog-title">
    <div className="dialog-head"><h2 id="dialog-title">{title}</h2><button className="icon-button" onClick={close} aria-label="Close dialog"><X size={19}/></button></div>
    {children}
  </dialog>;
}

type Eval = {
  model: { lower: number; upper: number };
  extraction: { model: { status: string }; rules: { pages: number; metrics: Record<string, {f1: number}> }; rules_stress: { pages: number; metrics: Record<string, {f1: number}> } };
  matching: Record<string, Record<string, { counts: Record<string, number>; coverage: number; pairs: number }>>;
  matching_stress: Eval["matching"];
};

export function HowItWorks({ close, match, openEngine }: { close: () => void; match?: Match; openEngine: () => void }) {
  const [data, setData] = useState<Eval>();
  const [error, setError] = useState("");
  const [stress, setStress] = useState(false);
  useEffect(() => { request<Eval>("/evaluation").then(setData).catch(e => setError(e.message)); }, []);
  const evaluation = stress ? data?.matching_stress : data?.matching;
  const rules = stress ? data?.extraction.rules_stress : data?.extraction.rules;
  const limits = match || data?.model;
  return <Dialog title="How it works" close={close}>
    <div className="dialog-body measurements">
      <p>The app extracts property fields from each PDF and compares the property ID, plot number, address and PIN. A pair with no comparable fields goes to review.</p>
      {limits && <p className="score-line">{match && <>Model score <strong>{percent(match.score)}</strong> · </>}
        Below {percent(limits.lower)} suggests different properties. Above {percent(limits.upper)} suggests the same property. Scores in between go to review.</p>}
      <button className="secondary" onClick={openEngine}>View engine evaluation <ArrowUpRight size={15}/></button>
      <h3>Original matcher evaluation</h3>
      {error ? <p role="alert">{error}</p> : !data ? <p>Loading results…</p> : <>
        <label className="holdout">Test set <select value={stress ? "stress" : "standard"} onChange={e => setStress(e.target.value === "stress")}>
          <option value="standard">Standard synthetic records</option><option value="stress">Degraded scan stress set</option>
        </select></label>
        <div className="table-scroll"><table><thead><tr><th>Inputs and method</th><th>Correct links</th><th>False merges</th><th>Missed links</th><th>Correct rejections</th><th>Review + / −</th><th>Coverage</th></tr></thead>
          <tbody>{Object.entries(evaluation || {}).flatMap(([input, methods]) => Object.entries(methods).map(([method, stats]) =>
            <tr key={input + method}><td>{input === "generator_reference" ? "Reference" : "Extracted"} · {method}</td>
              <td>{stats.counts.correct_links}</td><td>{stats.counts.false_merges}</td><td>{stats.counts.missed_links}</td>
              <td>{stats.counts.correct_rejections}</td><td>{stats.counts.review_positive} / {stats.counts.review_negative}</td><td>{percent(stats.coverage)}</td></tr>))}</tbody>
        </table></div>
        {rules && <details><summary>Extraction results on {rules.pages} pages</summary><ul>{Object.entries(rules.metrics).map(([key, stats]) =>
          <li key={key}>{fields.find(([id]) => id === key)?.[1] || key.replaceAll("_", " ")} · F1 {percent(stats.f1)}</li>)}</ul></details>}
        <p>LayoutLMv3 · {data.extraction.model.status}</p>
      </>}
    </div>
  </Dialog>;
}

export function ReadingEditor({ target, value, saving, cancel, save }: {
  target: Target; value: string; saving: boolean; cancel: () => void; save: (value: string) => void;
}) {
  const [reading, setReading] = useState(value);
  const label = fields.find(([key]) => key === target.evidence.field)?.[1] || target.evidence.field.replaceAll("_", " ");
  return <form className="reading-editor" onSubmit={e => { e.preventDefault(); if (reading.trim()) save(reading.trim()); }}>
    <p><strong>{label}</strong> <span>· {target.document.source_name} · page {target.evidence.page}</span></p>
    <p>Original reading <strong>{target.evidence.original}</strong></p>
    <label htmlFor="corrected-value">Corrected value</label>
    <input autoFocus id="corrected-value" maxLength={300} value={reading} onChange={e => setReading(e.target.value)}/>
    <div className="button-row"><button type="button" className="secondary" onClick={cancel} disabled={saving}>Cancel</button>
      <button type="submit" className="primary" disabled={saving || !reading.trim()}>{saving ? "Saving…" : "Save correction"}</button></div>
  </form>;
}

function position(box: Box, page: Page) {
  const [a, b, c, d, e, f] = page.rotation;
  const corners = [[box[0], box[1]], [box[2], box[1]], [box[0], box[3]], [box[2], box[3]]];
  const x = corners.map(([i, j]) => a * i + c * j + e);
  const y = corners.map(([i, j]) => b * i + d * j + f);
  return {
    left: (Math.min(...x) * 100 / page.width) + "%", top: (Math.min(...y) * 100 / page.height) + "%",
    width: ((Math.max(...x) - Math.min(...x)) * 100 / page.width) + "%",
    height: ((Math.max(...y) - Math.min(...y)) * 100 / page.height) + "%",
  };
}

export function Viewer({ source, caseId, back, backLabel, setPage, openField, remove, busy, children }: {
  source: Source; caseId: string; back: () => void; backLabel: string; setPage: (page: number) => void;
  openField: (field: Evidence) => void; remove: (document: Document) => void; busy: boolean; children?: ReactNode;
}) {
  const { document, evidence } = source;
  const page = document.pages[source.page - 1];
  const desk = useRef<HTMLDivElement>(null);
  const overlay = useRef<HTMLSpanElement>(null);
  const [width, setWidth] = useState(720);
  const [zoom, setZoom] = useState<number>();
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const element = desk.current;
    if (!element) return;
    const observer = new ResizeObserver(() => setWidth(element.clientWidth));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    setFailed(false);
    if (!desk.current) return;
    desk.current.scrollTop = 0;
    if (overlay.current && overlay.current.offsetTop > desk.current.clientHeight * .8) {
      desk.current.scrollTop = Math.max(0, overlay.current.offsetTop - 60);
    }
  }, [document.id, page.page, evidence?.id]);
  const fit = Math.min(1.7, Math.max(.25, (width - 24) / page.width));
  const scale = zoom ?? fit;
  const image = "/api" + scoped("/documents/" + document.id + "/page/" + page.page, caseId);
  return <section className="source-view" aria-label="Source PDF">
    <button className="text-button back" onClick={back}><ArrowLeft size={17}/> {backLabel}</button>
    <div className="section-title source-title"><div><h1>{document.source_name}</h1><p>Original PDF · {page.method === "ocr" ? "Scanned text" : "Embedded text"}</p></div>
      <button className="text-button remove-source" disabled={busy} onClick={() => remove(document)}>Remove document</button></div>
    <div className="reader-layout">
      <div className="reader-notes">
        {children}
        {!evidence && page.fields.length > 0 && <div className="source-fields">{page.fields.map(field =>
          <button key={field.id} className="secondary" onClick={() => openField(field)}>{fields.find(([key]) => key === field.field)?.[1] || field.field.replaceAll("_", " ")}</button>)}</div>}
      </div>
      <div className="pdf-panel">
        <div className="pdf-tools">
          <div className="tool-group">
            <button className="icon-button" aria-label="Previous page" disabled={page.page === 1} onClick={() => setPage(page.page - 1)}><ChevronLeft size={19}/></button>
            <span>Page {page.page} of {document.pages.length}</span>
            <button className="icon-button" aria-label="Next page" disabled={page.page === document.pages.length} onClick={() => setPage(page.page + 1)}><ChevronRight size={19}/></button>
          </div>
          <div className="tool-group">
            <button className="icon-button" aria-label="Zoom out" disabled={scale <= .35} onClick={() => setZoom(Math.max(.3, scale - .15))}><Minus size={17}/></button>
            <button className="icon-button" aria-label="Zoom in" disabled={scale >= 2.5} onClick={() => setZoom(Math.min(2.5, scale + .15))}><Plus size={17}/></button>
            <button className="icon-button" aria-label="Fit width" title="Fit width" onClick={() => setZoom(undefined)}><Focus size={17}/></button>
            <a aria-label="Open source page in a new tab" className="icon-button" href={image} target="_blank" rel="noreferrer"><ArrowUpRight size={17}/></a>
          </div>
        </div>
        <div className="pdf-desk" ref={desk} tabIndex={0} aria-label="Scrollable PDF page">
          {failed ? <p className="surface-message">The source page could not be displayed.</p> :
            <div className="paper" style={{ width: page.width * scale, height: page.height * scale }}>
              <img src={image} alt={document.source_name + " page " + page.page} draggable={false} onError={() => setFailed(true)}/>
              {evidence?.page === page.page && evidence.boxes.map((box, i) => <span ref={i === 0 ? overlay : undefined}
                className="highlight" title={evidence.original} key={i} style={position(box, page)}/>)}
            </div>}
        </div>
      </div>
    </div>
    {page.issue && <p className="surface-message">{page.issue}</p>}
  </section>;
}

export function PairLabel({ match }: { match: Match }) {
  return <span className={"pair-label " + match.decision}><i aria-hidden="true"/>{suggestion[match.decision]}</span>;
}

export function ResultSummary({ pair, first }: { pair: Parameters<typeof explain>[0]; first: string }) {
  return <><PairLabel match={pair.current}/><p className="reason">{explain(pair, first)}</p></>;
}

export function DocumentIcon() {
  return <span className="document-icon" aria-hidden="true"><FileText size={20}/></span>;
}

