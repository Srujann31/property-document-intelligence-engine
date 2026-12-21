import { useEffect, useState } from "react";
import { ArrowLeft, ArrowUpRight, Search } from "lucide-react";
import { percent, request, scoped } from "./checks";
import type { Case, Source } from "./checks";

type Hit = {document_id: string; name: string; page: number; excerpt: string; score: number; field_id?: string; context?: string};
type Method = "keyword" | "semantic" | "hybrid";
const methods = { keyword: "Keyword", semantic: "Semantic", hybrid: "Hybrid" };

export function DocumentSearch({ check, back, open }: { check: Case; back: () => void; open: (source: Source) => void }) {
  const [query, setQuery] = useState("");
  const [method, setMethod] = useState<Method>("hybrid");
  const [hits, setHits] = useState<Hit[]>();
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function run() {
    setLoading(true);
    setError("");
    try {
      const data = await request<{results: Hit[]}>(scoped("/case/search", check.id, { q: query.trim(), method }));
      setHits(data.results);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  return <section aria-label="Document search">
    <button className="text-button back" onClick={back}><ArrowLeft size={17}/> Back to check</button>
    <div className="section-title"><h1>Search documents</h1><p>Find a name, address, survey number or recorded discrepancy in this check.</p></div>
    <form className="search-form" onSubmit={event => {event.preventDefault(); if (query.trim() && !loading) void run();}}>
      <label>Search query <input value={query} maxLength={300} placeholder="e.g. survey number 17/2" onChange={e => setQuery(e.target.value)}/></label>
      <label>Method <select value={method} onChange={e => setMethod(e.target.value as Method)}>
        {Object.entries(methods).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
      </select></label>
      <button className="primary" disabled={!query.trim() || loading}><Search size={16}/> {loading ? "Searching…" : "Search"}</button>
    </form>
    {error && <p className="notification has-error" role="alert">{error}</p>}
    {hits && !hits.length && <p className="surface-message" role="status">No matching passages.</p>}
    <div className="search-results">{hits?.map(hit => <article className="search-hit" key={hit.document_id + ":" + hit.page}>
      <h2>{hit.name} <small>Page {hit.page}</small></h2>
      <p>{hit.excerpt}</p>{hit.context && <p className="excluded">{hit.context}</p>}
      <button className="text-button" onClick={() => {
        const document = check.documents.find(doc => doc.id === hit.document_id);
        if (document) open({document, page: hit.page,
          evidence: document.pages[hit.page - 1]?.fields.find(field => field.id === hit.field_id)});
      }}>Open source <ArrowUpRight size={15}/></button>
    </article>)}</div>
  </section>;
}

type ModelMetrics = {accuracy: number; precision: number; recall: number; f1: number;
  inference_ms_per_pair: number; confusion_matrix: number[][]; errors: Record<string, {
    left: string; right: string; left_page?: number; right_page?: number}[]>;
  review_policy?: {coverage: number; counts: Record<string, number>}};
type Report = {
  model: {algorithm: string; lower: number; upper: number};
  inventory: Record<string, {documents: number; properties: number; pages: number; positives: number; negatives: number; hard_negatives: number}>;
  matching: Record<string, ModelMetrics>;
  search: {query_count: number; methods: Record<string, {recall_at_1: number; recall_at_5: number; recall_at_10: number; rr: number; ms: number}>};
  extraction: {fields: Record<string, Record<string, {gold: number; extracted: number; correct: number; f1: number}>>};
};

export function EngineEvaluation({back}: {back: () => void}) {
  const [report, setReport] = useState<Report>();
  const [error, setError] = useState("");
  useEffect(() => {request<Report>("/engine-evaluation").then(setReport).catch(e => setError(e.message));}, []);
  const selected = report?.matching[report.model.algorithm];
  const test = report?.inventory.test;
  return <section aria-label="Engine evaluation" className="engine-evaluation">
    <button className="text-button back" onClick={back}><ArrowLeft size={17}/> Back to check</button>
    <div className="section-title"><h1>Engine evaluation</h1><p>Held-out synthetic records with property-level splits.</p></div>
    {error && <p className="notification has-error" role="alert">{error}</p>}
    {!report && !error && <p role="status">Loading measured results…</p>}
    {report && test && selected && <>
      <p className="score-line"><strong>{report.model.algorithm}</strong> selected on validation.
        {" "}{test.documents} test documents from {test.properties} properties · {test.positives} positive and {test.negatives} negative pairs.</p>
      <h2>Property matching</h2>
      <p>Binary metrics at a score of 0.50. Review referrals are reported separately.</p>
      <div className="table-scroll"><table><thead><tr>
        <th>Method</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>TN / FP / FN / TP</th><th>ms / pair</th>
      </tr></thead><tbody>{Object.entries(report.matching).map(([name, row]) => <tr key={name}>
        <th scope="row">{name}</th><td>{percent(row.accuracy)}</td><td>{percent(row.precision)}</td>
        <td>{percent(row.recall)}</td><td>{row.f1.toFixed(3)}</td><td>{row.confusion_matrix.flat().join(" / ")}</td>
        <td>{row.inference_ms_per_pair < .001 ? "<0.001" : row.inference_ms_per_pair.toFixed(3)}</td></tr>)}</tbody></table></div>
      {selected.review_policy && <p className="notification">Review band {percent(report.model.lower)}–{percent(report.model.upper)}
        {" "}· {percent(selected.review_policy.coverage)} decision coverage · {selected.review_policy.counts.same_review +
        selected.review_policy.counts.different_review} pairs referred · {selected.review_policy.counts.different_link} false links among decisions.</p>}
      <h2>Document search</h2><p>{report.search.query_count} labelled queries scored on original extracted pages.</p>
      <div className="table-scroll"><table><thead><tr><th>Method</th><th>Recall@1</th><th>Recall@5</th><th>Recall@10</th><th>MRR</th><th>ms / query</th></tr></thead>
        <tbody>{Object.entries(report.search.methods).map(([name, row]) => <tr key={name}><th scope="row">{name}</th>
          <td>{row.recall_at_1.toFixed(3)}</td><td>{row.recall_at_5.toFixed(3)}</td><td>{row.recall_at_10.toFixed(3)}</td>
          <td>{row.rr.toFixed(3)}</td><td>{row.ms.toFixed(1)}</td></tr>)}</tbody></table></div>
      <h2>Field extraction</h2>
      <div className="table-scroll"><table><thead><tr><th>Field</th><th>Reference values</th><th>Correct</th><th>Embedded F1</th><th>OCR F1</th></tr></thead>
        <tbody>{Object.entries(report.extraction.fields.all).map(([key, row]) => <tr key={key}><th scope="row">{key.replaceAll("_", " ")}</th>
          <td>{row.gold}</td><td>{row.correct}</td><td>{report.extraction.fields.embedded?.[key]?.f1.toFixed(3) ?? "—"}</td>
          <td>{report.extraction.fields.ocr?.[key]?.f1.toFixed(3) ?? "—"}</td></tr>)}</tbody></table></div>
    </>}
  </section>;
}

