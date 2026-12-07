// API helper - calls Next.js API routes which proxy to the ML service
const API_BASE = "/api";

async function fetchFromAPI(endpoint: string): Promise<any> {
  const res = await fetch(`${API_BASE}${endpoint}`);
  if (!res.ok) throw new Error(`API error: ${res.status}`);
  return res.json();
}

export async function getOverview() {
  return fetchFromAPI("/overview");
}

export async function getClassDistribution() {
  return fetchFromAPI("/eda/class-distribution");
}

export async function getCorrelation() {
  return fetchFromAPI("/eda/correlation");
}

export async function getFraudTrends() {
  return fetchFromAPI("/eda/fraud-trends");
}

export async function getIndustryAnalysis() {
  return fetchFromAPI("/eda/industry-analysis");
}

export async function getStateAnalysis() {
  return fetchFromAPI("/eda/state-analysis");
}

export async function getFilingBehavior() {
  return fetchFromAPI("/eda/filing-behavior");
}

export async function getModelComparison() {
  return fetchFromAPI("/models/comparison");
}

export async function getRocCurves() {
  return fetchFromAPI("/models/roc-curves");
}

export async function getConfusionMatrices() {
  return fetchFromAPI("/models/confusion-matrices");
}

export async function getAnomalyResults() {
  return fetchFromAPI("/anomaly/results");
}

export async function getAnomalySummary() {
  return fetchFromAPI("/anomaly/summary");
}

export async function getRiskRanking(limit = 100, category?: string) {
  const params = new URLSearchParams({ limit: String(limit) });
  if (category && category !== "All") params.set("category", category);
  return fetchFromAPI(`/risk/ranking?${params.toString()}`);
}

export async function getRiskSummary() {
  return fetchFromAPI("/risk/summary");
}

export async function getShapFeatureImportance() {
  return fetchFromAPI("/explainability/shap");
}

export async function getIndividualExplanations() {
  return fetchFromAPI("/explainability/individual");
}

export async function getShapSummary() {
  return fetchFromAPI("/explainability/summary");
}
