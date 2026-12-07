import { NextRequest, NextResponse } from "next/server";
import fs from "fs";
import path from "path";

const ML_SERVICE_URL = "http://localhost:3030";

// In-memory cache for ML service responses
let dataCache: Record<string, any> | null = null;

function loadCachedData(): Record<string, any> | null {
  if (dataCache) return dataCache;
  try {
    const filePath = path.join(process.cwd(), "public", "ml-data.json");
    const raw = fs.readFileSync(filePath, "utf-8");
    dataCache = JSON.parse(raw);
    return dataCache;
  } catch {
    return null;
  }
}

// ============================================================
// Rule-based Fraud Prediction (works without Python ML service)
// ============================================================
function ruleBasedPredict(record: Record<string, any>) {
  const itc_ratio = (record.itc_claimed || 0) / ((record.gst_amount || 0) + 1);
  const itc_util_rate = (record.itc_utilized || 0) / ((record.itc_claimed || 0) + 1);
  const gst_to_amount = (record.gst_amount || 0) / ((record.transaction_amount || 0) + 1);
  const filing_delay = record.return_filing_delay || 0;
  const prev_violations = record.previous_violations || 0;
  const filing_history = record.tax_filing_history || "Regular";
  const tx_frequency = record.transaction_frequency || 1;

  // Rule-based scoring (same weights as the ML risk scoring)
  let fraud_score = 0;

  // ITC ratio indicators (strongest fraud signal)
  if (itc_ratio > 2.0) fraud_score += 0.35;
  else if (itc_ratio > 1.5) fraud_score += 0.25;
  else if (itc_ratio > 1.0) fraud_score += 0.10;

  // Filing delay indicators
  if (filing_delay > 30) fraud_score += 0.25;
  else if (filing_delay > 10) fraud_score += 0.15;
  else if (filing_delay > 5) fraud_score += 0.05;

  // Previous violations
  if (prev_violations >= 3) fraud_score += 0.20;
  else if (prev_violations >= 2) fraud_score += 0.15;
  else if (prev_violations >= 1) fraud_score += 0.08;

  // Tax filing history
  if (filing_history === "Missing") fraud_score += 0.15;
  else if (filing_history === "Delayed") fraud_score += 0.08;

  // ITC utilization rate (low utilization + high claims = suspicious)
  if (itc_util_rate < 0.3 && itc_ratio > 1.0) fraud_score += 0.10;
  else if (itc_util_rate < 0.5 && itc_ratio > 1.0) fraud_score += 0.05;

  // Transaction frequency anomalies
  if (tx_frequency > 100) fraud_score += 0.05; // Circular trading pattern
  if (tx_frequency < 3 && itc_ratio > 1.5) fraud_score += 0.10; // Shell company pattern

  // GST to amount ratio anomaly
  if (gst_to_amount > 0.5) fraud_score += 0.05;

  // Cap the score
  fraud_score = Math.min(fraud_score, 1.0);

  // Determine risk category
  let risk_category: string;
  if (fraud_score >= 0.8) risk_category = "Critical";
  else if (fraud_score >= 0.6) risk_category = "High";
  else if (fraud_score >= 0.3) risk_category = "Medium";
  else risk_category = "Low";

  const prediction = fraud_score >= 0.5 ? 1 : 0;

  return {
    fraud_probability: Math.round(fraud_score * 10000) / 10000,
    risk_score: Math.round(fraud_score * 10000) / 10000,
    risk_category,
    prediction,
    label: prediction === 1 ? "FRAUDULENT" : "GENUINE",
    risk_factors: [
      ...(itc_ratio > 1.5 ? [{ factor: "High ITC Ratio", value: itc_ratio.toFixed(2), severity: "High" }] : []),
      ...(filing_delay > 10 ? [{ factor: "Filing Delay", value: `${filing_delay} days`, severity: filing_delay > 30 ? "High" : "Medium" }] : []),
      ...(prev_violations >= 2 ? [{ factor: "Previous Violations", value: `${prev_violations}`, severity: "High" }] : []),
      ...(filing_history === "Missing" ? [{ factor: "Missing Tax Filing", value: "Missing", severity: "High" }] : []),
      ...(itc_util_rate < 0.3 && itc_ratio > 1.0 ? [{ factor: "Low ITC Utilization", value: `${(itc_util_rate * 100).toFixed(1)}%`, severity: "Medium" }] : []),
      ...(tx_frequency < 3 && itc_ratio > 1.5 ? [{ factor: "Shell Company Pattern", value: `Freq: ${tx_frequency}`, severity: "High" }] : []),
    ],
  };
}

// Simple CSV parser
function parseCSV(text: string): Record<string, any>[] {
  const lines = text.trim().split("\n");
  if (lines.length < 2) return [];

  const headers = lines[0].split(",").map(h => h.trim().replace(/^"|"$/g, ""));
  const rows: Record<string, any>[] = [];

  for (let i = 1; i < lines.length; i++) {
    const values = splitCSVLine(lines[i]);
    if (values.length !== headers.length) continue;

    const row: Record<string, any> = {};
    headers.forEach((header, idx) => {
      const val = values[idx].trim().replace(/^"|"$/g, "");
      const num = Number(val);
      if (val !== "" && !isNaN(num)) {
        row[header] = num;
      } else {
        row[header] = val;
      }
    });
    rows.push(row);
  }

  return rows;
}

function splitCSVLine(line: string): string[] {
  const result: string[] = [];
  let current = "";
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const char = line[i];
    if (char === '"') {
      inQuotes = !inQuotes;
    } else if (char === "," && !inQuotes) {
      result.push(current);
      current = "";
    } else {
      current += char;
    }
  }
  result.push(current);
  return result;
}

export async function GET(
  request: NextRequest,
  { params }: { params: Promise<{ path: string[] }> }
) {
  const { path: pathSegments } = await params;
  const pathStr = pathSegments.join("/");
  const searchParams = request.nextUrl.searchParams.toString();
  const fullUrl = searchParams ? `${pathStr}?${searchParams}` : pathStr;

  // First, try the live ML service
  try {
    const url = `${ML_SERVICE_URL}/api/${fullUrl}`;
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      signal: AbortSignal.timeout(5000),
    });
    if (res.ok) {
      const data = await res.json();
      return NextResponse.json(data);
    }
  } catch {
    // ML service unavailable, fall through to cache
  }

  // Fallback: serve from cached JSON data
  const cached = loadCachedData();
  if (cached && cached[pathStr]) {
    return NextResponse.json(cached[pathStr]);
  }

  return NextResponse.json(
    { error: "Data not available", path: pathStr },
    { status: 404 }
  );
}

export async function POST(
  request: NextRequest,
  { params }: { params: Promise<{ path: string[] }> }
) {
  const { path: pathSegments } = await params;
  const pathStr = pathSegments.join("/");

  // ---- Single Transaction Prediction ----
  if (pathStr === "predict/single") {
    let body: Record<string, any>;
    try {
      body = await request.json();
    } catch {
      return NextResponse.json({ error: "Invalid JSON body" }, { status: 400 });
    }

    // First try the ML service
    try {
      const url = `${ML_SERVICE_URL}/api/predict/single`;
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(10000),
      });
      if (res.ok) {
        const data = await res.json();
        return NextResponse.json(data);
      }
    } catch {
      // ML service unavailable, use rule-based prediction
    }

    // Rule-based fallback prediction
    const pred = ruleBasedPredict(body);
    return NextResponse.json({
      input: body,
      prediction: pred.prediction,
      fraud_probability: pred.fraud_probability,
      risk_score: pred.risk_score,
      risk_category: pred.risk_category,
      label: pred.label,
      risk_factors: pred.risk_factors,
      source: "rule_based",
    });
  }

  // ---- CSV Batch Prediction ----
  if (pathStr === "predict/upload") {
    let file: File | null = null;
    try {
      const formData = await request.formData();
      file = formData.get("file") as File;
    } catch {
      return NextResponse.json({ error: "Invalid form data" }, { status: 400 });
    }

    if (!file) {
      return NextResponse.json({ error: "No file provided" }, { status: 400 });
    }

    // Try ML service first
    try {
      const fileText = await file.text();
      const mlFormData = new FormData();
      mlFormData.append("file", new Blob([fileText], { type: "text/csv" }), file.name);
      const url = `${ML_SERVICE_URL}/api/predict/upload`;
      const res = await fetch(url, {
        method: "POST",
        body: mlFormData,
        signal: AbortSignal.timeout(15000),
      });
      if (res.ok) {
        const data = await res.json();
        return NextResponse.json(data);
      }
    } catch {
      // ML service unavailable, use rule-based prediction
    }

    // Rule-based CSV processing fallback
    try {
      const text = await file.text();
      const rows = parseCSV(text);
      if (rows.length === 0) {
        return NextResponse.json({ error: "CSV file is empty or invalid" }, { status: 400 });
      }

      // Check required columns
      const required = ["transaction_amount", "gst_amount", "itc_claimed", "itc_utilized",
                        "return_filing_delay", "previous_violations", "annual_turnover",
                        "transaction_frequency"];
      const missing = required.filter(c => !(c in rows[0]));
      if (missing.length > 0) {
        return NextResponse.json({
          error: `Missing required columns: ${missing.join(", ")}`,
          required_columns: required,
          optional_columns: ["cgst", "sgst", "igst", "tax_filing_history", "industry_type", "state", "invoice_date"],
          found_columns: Object.keys(rows[0]),
        }, { status: 400 });
      }

      // Process each row with rule-based prediction
      const results = rows.map(row => {
        const pred = ruleBasedPredict(row);
        return {
          ...row,
          fraud_prediction: pred.prediction,
          fraud_probability: pred.fraud_probability,
          risk_score: pred.risk_score,
          risk_category: pred.risk_category,
          risk_factors: pred.risk_factors,
        };
      });

      const fraudCount = results.filter(r => r.fraud_prediction === 1).length;
      const riskScores = results.map(r => r.risk_score);
      const avgRisk = riskScores.reduce((a, b) => a + b, 0) / riskScores.length;

      const riskCategories = results.reduce((acc, r) => {
        acc[r.risk_category] = (acc[r.risk_category] || 0) + 1;
        return acc;
      }, {} as Record<string, number>);

      return NextResponse.json({
        total_transactions: results.length,
        predicted_fraud: fraudCount,
        predicted_genuine: results.length - fraudCount,
        fraud_rate: Math.round((fraudCount / results.length) * 10000) / 100,
        avg_risk_score: Math.round(avgRisk * 10000) / 10000,
        critical_count: riskCategories["Critical"] || 0,
        high_count: riskCategories["High"] || 0,
        medium_count: riskCategories["Medium"] || 0,
        low_count: riskCategories["Low"] || 0,
        rows: results,
        columns: Object.keys(rows[0]),
        filename: file.name,
        source: "rule_based",
      });
    } catch {
      return NextResponse.json(
        { error: "Failed to process CSV file. Please check the format and try again." },
        { status: 500 }
      );
    }
  }

  return NextResponse.json(
    { error: "POST not supported for this endpoint" },
    { status: 405 }
  );
}
