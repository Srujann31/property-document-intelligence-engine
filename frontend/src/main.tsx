import { useEffect, useRef, useState } from "react";
import type { DragEvent } from "react";
import { createRoot } from "react-dom/client";
import { ArrowLeft, ArrowRight, ArrowUpRight, BookOpen, Check, ChevronRight, CircleAlert, FileText, FolderOpen, Layers3, Plus, Search, Upload } from "lucide-react";
import { changes, fields, formatDate, percent, post, request, sampleId, scoped, suggestion } from "./checks";
import type { Case, CaseSummary, Document, Pair, Source, Target } from "./checks";
import { Dialog, DocumentIcon, HowItWorks, ReadingEditor, ResultSummary, Viewer } from "./ReviewViews";
import { DocumentSearch, EngineEvaluation } from "./EngineViews";
import "./style.css";

type Screen = "files" | "results" | "why" | "source" | "timeline" | "search" | "evaluation";
type Pick = { key: string; file: File };
type Row = { key: string; name: string; status: "Waiting" | "Reading" | "Ready" | "Failed";
  file?: File; documentId?: string; error?: string };
const savedKey = "document-intelligence-check";
const screenKey = "document-intelligence-screen";
const pairKey = (pair: Pair) => pair.left + ":" + pair.right;
const fromDocuments = (docs: Document[]): Row[] => docs.map(doc => ({
  key: doc.id, documentId: doc.id, name: doc.source_name, status: "Ready",
}));
const message = (error: unknown) => error instanceof Error ? error.message : "Something went wrong. Please try again.";

function App() {
  const [screen, setScreen] = useState<Screen>("files");
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [check, setCheck] = useState<Case>();
  const [rows, setRows] = useState<Row[]>([]);
  const [busy, setBusy] = useState("");
  const [processing, setProcessing] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [dragging, setDragging] = useState(false);
  const [saved, setSaved] = useState(false);
  const [how, setHow] = useState(false);
  const [removing, setRemoving] = useState<Document>();
  const [pairId, setPairId] = useState("");
  const [source, setSource] = useState<Source>();
  const [sourceReturn, setSourceReturn] = useState<"why" | "timeline" | "search">("why");
  const [engineReturn, setEngineReturn] = useState<Screen>("files");
  const [timelineReturn, setTimelineReturn] = useState<"files" | "results">("files");
  const [editing, setEditing] = useState(false);
  const [editId, setEditId] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const queue = useRef<Pick[]>([]);
  const sequence = useRef(0);
  const uploading = useRef(false);
  const currentCase = useRef<CaseSummary | undefined>(undefined);
  const dragDepth = useRef(0);
  const working = !!busy || processing;
  const ready = rows.filter(row => row.status === "Ready").length;
  const failed = rows.filter(row => row.status === "Failed");
  const comparing = screen === "results" || screen === "why" || (screen === "source" && sourceReturn === "why");
  const complete = !!check && check.documents.length >= 2 &&
    check.pairs.length === check.documents.length * (check.documents.length - 1) / 2 && !check.dirty;
  const pair = check?.pairs.find(item => pairKey(item) === pairId);
  const documents = new Map(check?.documents.map(doc => [doc.id, doc]));
  const order = new Map(rows.filter(row => row.documentId).map((row, index) => [row.documentId, index]));
  const index = (id: string) => order.get(id) ?? 0;
  const sides = (item: Pair) => [item.left, item.right].sort((a, b) => index(a) - index(b));
  const pairs = [...(check?.pairs || [])].sort((a, b) => {
    const [first, second] = sides(a);
    const [otherFirst, otherSecond] = sides(b);
    return index(first) - index(otherFirst) || index(second) - index(otherSecond);
  });

  function go(next: Screen) {
    setScreen(next);
    if (next === "files" || next === "results") localStorage.setItem(screenKey, next);
    window.scrollTo(0, 0);
  }

  async function refresh(caseId: string) {
    const data = await request<Case>(scoped("/case", caseId));
    setCheck(data);
    return data;
  }

  async function openCase(caseId: string, restoreResults = false) {
    const data = await refresh(caseId);
    currentCase.current = data;
    localStorage.setItem(savedKey, caseId);
    setRows(fromDocuments(data.documents));
    setPairId(""); setSource(undefined); setEditing(false);
    setSaved(false);
    const allPairs = data.pairs.length === data.documents.length * (data.documents.length - 1) / 2;
    go(restoreResults && data.documents.length >= 2 && allPairs && !data.dirty ? "results" : "files");
  }

  useEffect(() => {
    const remembered = localStorage.getItem(savedKey);
    if (remembered) setBusy("Opening your check…");
    request<CaseSummary[]>("/cases").then(items => {
      setCases(existing => [...items, ...existing.filter(item => !items.some(record => record.id === item.id))]);
      if (remembered && items.some(item => item.id === remembered)) {
        return openCase(remembered, localStorage.getItem(screenKey) === "results");
      }
    }).catch(e => setError(message(e))).finally(() => setBusy(""));
  }, []);

  async function action(label: string, run: () => Promise<void>) {
    setBusy(label); setError(""); setNotice("");
    try { await run(); } catch (e) { setError(message(e)); }
    finally { setBusy(""); }
  }

  function startNew() {
    if (working || uploading.current) return;
    currentCase.current = undefined;
    localStorage.removeItem(savedKey);
    setCheck(undefined); setRows([]); setSource(undefined); setPairId(""); setEditing(false); setError(""); setNotice("");
    go("files");
  }

  async function ensureCase() {
    if (currentCase.current) return currentCase.current;
    const created = await request<CaseSummary>("/cases", {method: "POST"});
    currentCase.current = created;
    localStorage.setItem(savedKey, created.id);
    setCases(items => [...items.filter(item => item.id !== created.id), created]);
    setCheck({...created, documents: [], corrections: [], pairs: [], dirty: false});
    return created;
  }

  function updateRow(key: string, value: Partial<Row>) {
    setRows(items => items.map(row => row.key === key ? {...row, ...value} : row));
  }

  async function drainQueue() {
    if (uploading.current) return;
    uploading.current = true;
    setProcessing(true);
    try {
      // All picker events and drops share this queue and its one case creation request.
      const selectedCase = await ensureCase();
      while (queue.current.length) {
        const item = queue.current.shift()!;
        updateRow(item.key, {status: "Reading", error: undefined});
        const form = new FormData();
        form.append("file", item.file);
        try {
          const uploaded = await request<{id: string; added: boolean}>(scoped("/uploads", selectedCase.id), {method: "POST", body: form});
          setRows(items => items.some(row => row.key !== item.key && row.documentId === uploaded.id)
            ? items.filter(row => row.key !== item.key)
            : items.map(row => row.key === item.key ? {...row, documentId: uploaded.id, status: "Ready", file: undefined} : row));
          if (!uploaded.added) setNotice(item.file.name + " was already in this check.");
        } catch (e) {
          updateRow(item.key, {status: "Failed", error: message(e)});
        }
      }
      const data = await refresh(selectedCase.id);
      const filenames = new Map(data.documents.map(doc => [doc.id, doc.source_name]));
      setRows(items => items.map(row => row.documentId && filenames.has(row.documentId)
        ? {...row, name: filenames.get(row.documentId)!} : row));
    } catch (e) {
      const pending = new Set(queue.current.splice(0).map(item => item.key));
      setRows(items => items.map(row => pending.has(row.key) ? {...row, status: "Failed", error: message(e)} : row));
      if (!pending.size) setError(message(e));
    } finally {
      uploading.current = false;
      if (queue.current.length) void drainQueue();
      else setProcessing(false);
    }
  }

  function addFiles(files: File[]) {
    if (!files.length || busy) return;
    go("files");
    setError(""); setNotice("");
    const waiting: Row[] = files.map(file => ({key: "upload-" + ++sequence.current, name: file.name, file, status: "Waiting"}));
    setRows(items => [...items, ...waiting]);
    queue.current.push(...waiting.map(row => ({key: row.key, file: row.file!})));
    void drainQueue();
  }

  function retry(row: Row) {
    if (!row.file || row.status !== "Failed" || busy) return;
    updateRow(row.key, {status: "Waiting", error: undefined});
    queue.current.push({key: row.key, file: row.file});
    void drainQueue();
  }

  function dragIn(event: DragEvent) {
    if (!event.dataTransfer.types.includes("Files")) return;
    event.preventDefault();
    dragDepth.current++;
    if (!busy) setDragging(true);
  }

  function drop(event: DragEvent) {
    event.preventDefault();
    dragDepth.current = 0;
    setDragging(false);
    addFiles(Array.from(event.dataTransfer.files));
  }

  function compare() {
    const caseId = currentCase.current?.id;
    if (!caseId || ready < 2 || working) return;
    void action("Comparing documents…", async () => {
      await request(scoped("/match-runs", caseId, {include_all: "true"}), {method: "POST"});
      await refresh(caseId);
      go("results");
    });
  }

  function viewSource(target: Source, back: "why" | "timeline" | "search") {
    setSource(target); setSourceReturn(back); setEditing(false); go("source");
  }

  function reading(target: Target) {
    return check?.corrections.filter(c => c.field_id === target.evidence.id).at(-1)?.value ?? target.evidence.original;
  }

  function saveCorrection(target: Target, value: string) {
    const caseId = currentCase.current?.id;
    if (!caseId) return;
    void action("Saving correction…", async () => {
      await request(scoped("/documents/" + target.document.id + "/corrections", caseId),
        post({field_id: target.evidence.id, value, rerun: true}));
      await refresh(caseId);
      setEditing(false);
      setNotice("Reading corrected. Comparisons have been updated.");
    });
  }

  function markReview(item: Pair, status: string) {
    if (!check) return;
    void action("Saving review…", async () => {
      await request(scoped("/review", check.id), post({left: item.left, right: item.right, status}));
      await refresh(check.id);
      setNotice(status === "open" ? "Review reopened." : "Review marked " + status + ".");
    });
  }

  function remove(doc: Document) {
    const caseId = currentCase.current?.id;
    if (!caseId) return;
    setRemoving(undefined);
    void action("Removing PDF…", async () => {
      await request(scoped("/documents/" + doc.id, caseId), {method: "DELETE"});
      const next = await refresh(caseId);
      setRows(items => items.filter(item => item.documentId !== doc.id));
      setEditing(false); setSource(undefined);
      if (screen === "source" || screen === "why" || next.documents.length < 2) {
        go(comparing && next.documents.length >= 2 ? "results" : "files");
      }
      setNotice(doc.source_name + " was removed.");
    });
  }

  function reviewTimeline() {
    setTimelineReturn(screen === "files" ? "files" : "results");
    go("timeline");
  }

  const left = pair && documents.get(sides(pair)[0]);
  const right = pair && documents.get(sides(pair)[1]);
  const fieldRows = left && right ? fields.map(([key, label]) => ({
    key, label, targets: [left, right].map(document => {
      const evidence = document.pages.flatMap(page => page.fields).find(field => field.field === key);
      return evidence ? {document, evidence} : undefined;
    }),
  })) : [];
  const fixable = fieldRows.flatMap(row => row.targets.flatMap(target => target ? [target] : []));
  const editingTarget = fixable.find(target => target.evidence.id === editId);
  const sourceTarget = source?.evidence ? {document: source.document, evidence: source.evidence} : undefined;

  return <div className="app" onDragEnter={dragIn} onDragOver={e => {
    if (e.dataTransfer.types.includes("Files")) { e.preventDefault(); e.dataTransfer.dropEffect = busy ? "none" : "copy"; }
  }} onDragLeave={() => { if (--dragDepth.current <= 0) { dragDepth.current = 0; setDragging(false); } }} onDrop={drop}>
    <header className="masthead"><div className="masthead-inner">
      <div className="brand"><span className="brand-icon"><Layers3 size={20}/></span><span>AI Document Intelligence System</span></div>
      <div className="head-actions">
        {!!check?.documents.length && <button className="text-button" onClick={() => go("search")} disabled={working}>
          <Search size={16}/> Search documents</button>}
        <button className="text-button how" onClick={() => setHow(true)}><BookOpen size={16}/> How it works</button>
        <button className="secondary new-check" onClick={startNew} disabled={working}><Plus size={17}/> Start a new check</button>
      </div>
    </div></header>
    <input ref={input} type="file" accept=".pdf,application/pdf" multiple hidden aria-label="Choose property PDFs"
      onChange={event => { const files = Array.from(event.target.files || []); event.target.value = ""; addFiles(files); }}/>

    <main className={screen === "source" ? "main wide" : "main"}>
      <nav className="steps" aria-label="Check steps">
        <button className={screen === "files" ? "current" : ""} aria-current={screen === "files" ? "step" : undefined}
          onClick={() => go("files")} disabled={!!busy}><span>1</span>Choose PDFs</button>
        <ChevronRight className="step-arrow" size={15}/>
        <button className={screen === "results" ? "current" : ""} aria-current={screen === "results" ? "step" : undefined}
          onClick={() => go("results")} disabled={!complete || working}><span>2</span>Compare documents</button>
        <ChevronRight className="step-arrow" size={15}/>
        <span className={"step " + (comparing && screen !== "results" ? "current" : "")}
          aria-current={comparing && screen !== "results" ? "step" : undefined}><span>3</span>See why</span>
        {check && <span className="active-check" title={check.title}>{check.title}</span>}
      </nav>

      {(error || notice || busy) && <div className={"notification " + (error ? "has-error" : "")}
        role={error ? "alert" : "status"}>{error || busy || notice}</div>}

      {check && (screen === "search" || screen === "source" && sourceReturn === "search") &&
        <div hidden={screen !== "search"}><DocumentSearch key={check.id} check={check}
          back={() => go(complete ? "results" : "files")} open={source => viewSource(source, "search")}/></div>}
      {screen === "evaluation" && <EngineEvaluation back={() => go(engineReturn)}/>}

      {screen === "files" && <section className="files-screen" aria-label="Choose PDFs">
        <div className="section-title intro"><h1>Check property documents</h1>
          <p>Compare property records and see the original evidence behind each suggestion.</p></div>
        <div className={"drop-area " + (dragging ? "dragging" : "")}>
          <div className="upload-mark" aria-hidden="true"><FileText size={26}/><span><Upload size={14}/></span></div>
          <button className={(ready >= 2 ? "secondary" : "primary") + " choose"} disabled={!!busy} onClick={() => input.current?.click()}><Upload size={17}/>
            {rows.length ? "Add more PDFs" : "Choose PDFs"}</button>
          <p>Select several PDFs at once, or drag them here.</p>
        </div>
        {rows.length > 0 && <section className="queue" aria-label="Files in this check">
          <div className="section-line">
            <div className="queue-heading"><h2>Files in this check</h2><span className="ready-count" aria-live="polite">{ready} of {rows.length} ready</span></div>
            {(ready >= 2 || (processing && rows.length >= 2)) && <div className="queue-next">
              <button className="primary" onClick={compare} disabled={working}>Compare documents <ArrowRight size={17}/></button>
            </div>}
          </div>
          <ul className="file-list">
            {rows.map(row => <li className="file-row" key={row.key} data-status={row.status}>
              <DocumentIcon/><div className="file-info"><strong>{row.name}</strong>
                {row.error && <p className="file-error">{row.error}</p>}</div>
              <span className={"file-status " + row.status.toLowerCase()}>{row.status === "Ready" ? <Check size={14}/> : row.status === "Failed" ? <CircleAlert size={14}/> : <i/>}{row.status}</span>
              {row.status === "Failed" && <button className="text-button file-action" onClick={() => retry(row)} aria-label={"Retry " + row.name}>Retry</button>}
              {row.status === "Ready" && <button className="text-button file-action" disabled={working} aria-label={"Remove " + row.name} onClick={() => {
                const doc = row.documentId && documents.get(row.documentId);
                if (doc) setRemoving(doc);
              }}>Remove</button>}
            </li>)}
          </ul>
          {!processing && ready >= 2 && failed.length > 0 &&
            <p className="excluded">Excluded from the comparison: {failed.map(row => row.name).join(", ")}.</p>}
          {!processing && ready === 1 && <p className="next-hint">Add one more PDF to compare.</p>}
        </section>}
        <div className="secondary-links">
          <button className="text-button" disabled={working} onClick={() => void action("Opening sample documents…", () => openCase(sampleId))}><FileText size={16}/> Try sample documents</button>
          <button className="text-button" disabled={working} onClick={() => void action("Loading saved checks…", async () => {
            setCases(await request<CaseSummary[]>("/cases")); setSaved(true);
          })}><FolderOpen size={16}/> Open a saved check</button>
          {check && rows.length > 0 && <button className="text-button" disabled={working} onClick={reviewTimeline}>View timeline</button>}
        </div>
      </section>}

      {screen === "results" && <section aria-label="Comparison results">
        <div className="section-title results-title"><div><h1>Compare documents</h1>
          <p>{check?.documents.length || 0} documents · {pairs.length} {pairs.length === 1 ? "comparison" : "comparisons"}</p></div>
          <button className="secondary" disabled={working} onClick={() => input.current?.click()}><Plus size={16}/> Add more PDFs</button></div>
        {failed.length > 0 && <p className="excluded">Excluded from the comparison: {failed.map(row => row.name).join(", ")}.</p>}
        <div className="results-list">
          {pairs.map(item => {
            const [a, b] = sides(item);
            const changed = changes(item);
            return <article className="result-card" key={pairKey(item)} data-pair={pairKey(item)}>
              <div className="pair-files"><FileText size={17}/><div className="pair-names">
                <strong>{documents.get(a)?.source_name}</strong>{" "}<span>and</span>{" "}<strong>{documents.get(b)?.source_name}</strong>
              </div></div>
              <ResultSummary pair={item} first={a}/>
              {changed.length > 0 && <p className="updated"><Check size={14}/> {changed[0].label} updated
                {item.previous?.decision !== item.current.decision && <> · Previously {suggestion[item.previous!.decision].toLowerCase()}</>}</p>}
              <button className="secondary see-why" onClick={() => {setPairId(pairKey(item)); setEditing(false); go("why");}}>See why <ArrowRight size={16}/></button>
            </article>;
          })}
        </div>
        <div className="under-results"><button className="text-button" onClick={() => go("files")}><ArrowLeft size={16}/> Back to PDFs</button>
          <button className="text-button" onClick={reviewTimeline}>View timeline <ArrowUpRight size={15}/></button></div>
      </section>}

      {screen === "why" && pair && left && right && <section aria-label="Evidence comparison">
        <button className="text-button back" onClick={() => {setEditing(false); go("results");}}><ArrowLeft size={17}/> Back to results</button>
        <div className="section-title why-title"><h1>See why</h1></div>
        <div className="why-summary"><ResultSummary pair={pair} first={left.id}/></div>
        {pair.current.signals && <div className="engine-evidence">
          <p>{pair.current.model_id} · Model score <strong>{percent(pair.current.score)}</strong></p>
          {pair.current.review_reason && <p className="excluded">{pair.current.review_reason}</p>}
          <p>Scores suggest document relationships. They do not establish ownership or legal validity.</p>
        </div>}
        {changes(pair).length > 0 && <div className="change-card">
          <h2>What changed</h2>
          {changes(pair).map(change => <p key={change.id + change.label}>{change.label} in <strong>{documents.get(change.id)?.source_name}</strong>
            {" "}changed from <s>{change.oldValue || "missing"}</s> to <strong>{change.newValue || "missing"}</strong>.</p>)}
          {pair.previous?.decision !== pair.current.decision && <p>Previous suggestion: {suggestion[pair.previous!.decision]}.</p>}
        </div>}
        <div className="evidence-table" role="table" aria-label="Property fields side by side">
          <div role="row" className="evidence-row evidence-header"><div role="columnheader">Field</div>
            <div role="columnheader">{left.source_name}</div><div role="columnheader">{right.source_name}</div></div>
          {fieldRows.map(row => <div key={row.key} role="row" className="evidence-row" data-field={row.key}>
            <div role="rowheader">{row.label}{pair.current.signals?.find(signal => signal.field === row.key)?.status === "differs"
              && <small className="field-conflict">Differs</small>}</div>
            {row.targets.map((target, i) => <div key={i} role="cell">
              {target ? <button className="evidence-value" aria-label={"View " + row.label + " in " + target.document.source_name +
                ", " + reading(target) + ", page " + target.evidence.page}
                onClick={() => viewSource({document: target.document, page: target.evidence.page, evidence: target.evidence}, "why")}>
                <span>{reading(target)}</span><small>Page {target.evidence.page} <ArrowUpRight size={12}/></small></button> :
                <span className="missing">Missing</span>}
            </div>)}
          </div>)}
        </div>
        <div className="evidence-actions">
          <button className="secondary" disabled={!fixable.length || working} onClick={() => {
            setEditId((fixable.find(target => target.evidence.field === "plot") || fixable[0]).evidence.id); setEditing(true);
          }}>Fix a reading mistake</button>
          <button className="text-button" onClick={reviewTimeline}>View timeline <ArrowUpRight size={15}/></button>
        </div>
        {editing && editingTarget && <section className="fix-section" aria-label="Fix a reading mistake">
          <label className="field-select">Reading to fix <select value={editingTarget.evidence.id} onChange={event => setEditId(event.target.value)}>
            {fixable.map(target => <option value={target.evidence.id} key={target.evidence.id}>
              {target.document.source_name} · {fields.find(([key]) => key === target.evidence.field)?.[1]}
            </option>)}
          </select></label>
          <ReadingEditor key={editingTarget.evidence.id} target={editingTarget} value={reading(editingTarget)}
            saving={!!busy} cancel={() => setEditing(false)} save={value => saveCorrection(editingTarget, value)}/>
        </section>}
        {pair.review && <details className="review-details"><summary>Review status · {pair.review === "open" ? "Open" : pair.review}</summary>
          <div className="button-row">{(pair.review === "open" ? ["deferred", "resolved"] : ["open"]).map(status =>
            <button className="secondary" key={status} disabled={working} onClick={() => markReview(pair, status)}>
              {status === "resolved" ? "Resolve review" : status === "deferred" ? "Defer review" : "Reopen review"}</button>)}</div>
        </details>}
      </section>}

      {screen === "source" && source && check && <Viewer source={source} caseId={check.id}
        backLabel={sourceReturn === "why" ? "Back to comparison" : sourceReturn === "search" ? "Back to search" : "Back to timeline"}
        back={() => {setEditing(false); go(sourceReturn);}} remove={setRemoving} busy={working}
        setPage={page => {setEditing(false); setSource({...source, page, evidence: source.evidence?.page === page ? source.evidence : undefined});}}
        openField={evidence => {setEditing(false); setSource({...source, evidence});}}>
        {sourceTarget && <div className="source-reading">
          <div><p>Source reading</p><strong>{reading(sourceTarget)}</strong>
            {reading(sourceTarget) !== sourceTarget.evidence.original && <p>Original reading: {sourceTarget.evidence.original}</p>}
            {!sourceTarget.evidence.boxes.length && <p>{sourceTarget.evidence.source_line}</p>}</div>
          <button className="secondary" disabled={working} onClick={() => setEditing(true)}>Fix a reading mistake</button>
        </div>}
        {editing && sourceTarget && <ReadingEditor key={sourceTarget.evidence.id} target={sourceTarget} value={reading(sourceTarget)}
          saving={!!busy} cancel={() => setEditing(false)} save={value => saveCorrection(sourceTarget, value)}/>}
      </Viewer>}

      {screen === "timeline" && <section aria-label="Timeline">
        <button className="text-button back" onClick={() => go(timelineReturn)}><ArrowLeft size={17}/> {timelineReturn === "results" ? "Back to results" : "Back to PDFs"}</button>
        <div className="section-title"><h1>Timeline</h1><p>Dates and statements recorded in this check.</p></div>
        {check?.groups?.length ? <section className="timeline-groups" aria-label="Potential property groups">
          <h2>Potential property groups</h2><p>Each pair in a group has a link suggestion. Review the source documents before relying on it.</p>
          {check.groups.map((group, index) => <p key={group[0]}><strong>Group {index + 1}</strong> · {group.map(id => documents.get(id)?.source_name).join(", ")}</p>)}
        </section> : null}
        {!!check?.pairs.some(item => item.review === "open") && <details className="review-details timeline-conflicts"><summary>Comparisons to review</summary>
          {check.pairs.filter(item => item.review === "open").map(item => <button key={pairKey(item)} className="text-button"
            onClick={() => {setPairId(pairKey(item)); setEditing(false); go("why");}}>
            {documents.get(item.left)?.source_name} and {documents.get(item.right)?.source_name} <ArrowUpRight size={15}/></button>)}
        </details>}
        <div className="timeline-list">{(check?.documents || []).map(doc => {
          const pageFields = doc.pages[doc.page - 1].fields;
          const party = pageFields.find(field => ["buyer", "purchaser", "owner", "person"].includes(field.field));
          const plot = pageFields.find(field => field.field === "plot");
          const detail = party ? "Names " + reading({document: doc, evidence: party}) +
            (party.field === "person" ? "" : " as " + (party.field === "owner" ? "recorded owner" : party.field)) :
            plot ? "Lists plot " + reading({document: doc, evidence: plot}) : "";
          return <button className="timeline-item" key={doc.id} onClick={() => viewSource({document: doc, page: doc.page}, "timeline")}>
            <DocumentIcon/><span><small>{doc.date ? formatDate(doc.date) : "Undated"}</small><strong>{doc.source_name}</strong>
              {detail && <span>{detail}</span>}
              {!doc.date && <span>Date unavailable</span>}</span>
            {check?.pairs.some(item => [item.left, item.right].includes(doc.id) && item.review === "open") && <small className="timeline-review">Open review</small>}
            <ArrowUpRight size={16}/>
          </button>;
        })}</div>
      </section>}
    </main>

    {saved && <Dialog title="Open a saved check" close={() => setSaved(false)}>
      <div className="saved-list">{cases.map(item => <button key={item.id} className="saved-item" disabled={!!busy}
        onClick={() => void action("Opening check…", () => openCase(item.id))}>
        <FolderOpen size={19}/><span>{item.title}</span><ChevronRight size={17}/></button>)}
        {busy && <p role="status">{busy}</p>}
        {error && <p role="alert">{error}</p>}
      </div>
    </Dialog>}
    {how && <HowItWorks match={pair?.current} close={() => setHow(false)} openEngine={() => {
      setHow(false); setEngineReturn(screen); go("evaluation");
    }}/>}
    {removing && <Dialog title="Remove document?" close={() => setRemoving(undefined)}>
      <div className="dialog-body"><p><strong>{removing.source_name}</strong> will be removed from this check along with its timeline entry and comparisons.</p>
        <div className="button-row"><button autoFocus className="secondary" onClick={() => setRemoving(undefined)}>Cancel</button>
          <button className="primary danger" onClick={() => remove(removing)}>Remove document</button></div></div>
    </Dialog>}
  </div>;
}

createRoot(document.getElementById("root")!).render(<App/>);

