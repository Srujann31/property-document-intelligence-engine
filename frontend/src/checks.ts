export type Box = [number, number, number, number];
export type Evidence = { id: string; field: string; original: string; cleaned: string; source_line: string; page: number; method: string; boxes: Box[] };
export type Page = { page: number; width: number; height: number; rotation: number[]; fields: Evidence[]; method: string; issue?: string };
export type Document = { id: string; title: string; source_name: string; date?: string; page: number; pages: Page[] };
export type Correction = { id: number; field_id: string; value: string };
export type Match = { score: number; decision: "link" | "review" | "different"; features: Record<string, number>;
  values: Record<string, Record<string, string>>; lower: number; upper: number; model_id?: string;
  review_reason?: string; signals?: {field: string; label: string; status: string}[] };
export type Pair = { left: string; right: string; current: Match; previous?: Match; review?: string };
export type CaseSummary = { id: string; title: string };
export type Case = CaseSummary & { documents: Document[]; pairs: Pair[]; corrections: Correction[]; groups?: string[][]; run?: { all_pairs: number }; dirty: boolean };
export type Target = { document: Document; evidence: Evidence };
export type Source = { document: Document; page: number; evidence?: Evidence };

export const sampleId = "fern-road";
export const fields = [
  ["property_id", "Property ID"],
  ["plot", "Plot number"],
  ["survey", "Survey number"],
  ["property_address", "Property address"],
  ["pin", "PIN code"],
  ["owner", "Recorded owner"],
  ["assessed_party", "Assessed party"],
  ["area", "Property area"],
  ["registration_date", "Registration date"],
  ["document_date", "Document date"],
  ["document_type", "Document type"],
] as const;

export const suggestion = {
  link: "Likely same property",
  review: "Needs a closer look",
  different: "Likely different properties",
};

export function scoped(path: string, caseId: string, extra?: Record<string, string>) {
  return path + "?" + new URLSearchParams({ case_id: caseId, ...extra });
}

export async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch("/api" + path, options);
  const body = await response.json();
  if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : "The request could not be completed.");
  return body;
}

export const post = (body: unknown): RequestInit => ({
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

export const formatDate = (date: string) => new Date(date + "T00:00:00Z").toLocaleDateString("en-GB", {
  day: "2-digit", month: "short", year: "numeric", timeZone: "UTC",
});
export const percent = (value: number) => (value * 100).toFixed(1) + "%";

export function explain(pair: Pair, first = pair.left) {
  const { features, values } = pair.current;
  const left = values[first];
  const right = values[first === pair.left ? pair.right : pair.left];
  const address = !features.missing_address && features.address_similarity >= .99;
  const pin = Boolean(features.pin_exact);
  const context = address && pin ? "The property address and PIN match"
    : address ? "The property address matches" : pin ? "The PIN matches" : "";
  if (!features.missing_plot && !features.plot_exact) {
    const difference = "the plot numbers are " + left.plot + " and " + right.plot;
    return context ? context + ", but " + difference + "." : "The documents list different plot numbers, " + left.plot + " and " + right.plot + ".";
  }
  if (!features.missing_id && !features.id_exact) {
    const difference = "the property IDs are " + left.property_id + " and " + right.property_id;
    return context ? context + ", but " + difference + "." : "The documents list different property IDs, " + left.property_id + " and " + right.property_id + ".";
  }
  if (features.survey_conflict) {
    const difference = "the survey numbers are " + left.survey + " and " + right.survey;
    return context ? context + ", but " + difference + "." : "The documents list different survey numbers, " + left.survey + " and " + right.survey + ".";
  }
  if (features.plot_exact) {
    return context ? context + ", and both documents list plot " + left.plot + "." : "Both documents list plot " + left.plot + ".";
  }
  if (features.id_exact) return "Both documents list the same property ID, " + left.property_id + ".";
  if (features.survey_exact) return "Both documents list survey " + left.survey + ". A survey can contain several plots.";
  if (context) return context + ", and a plot number or property ID is missing.";
  if (!features.missing_address) return "The property addresses differ, and the documents lack comparable plot numbers and property IDs.";
  if (!features.missing_pin) return "The PIN codes differ, and the documents lack comparable plot numbers and property IDs.";
  return "The documents lack property fields that can be compared directly.";
}

export function changes(pair: Pair) {
  const before = pair.previous;
  if (!before || before.model_id !== pair.current.model_id) return [];
  return [pair.left, pair.right].flatMap(id => fields.flatMap(([key, label]) => {
    const oldValue = before.values[id]?.[key] || "";
    const newValue = pair.current.values[id]?.[key] || "";
    return oldValue !== newValue ? [{ id, label, oldValue, newValue }] : [];
  }));
}

