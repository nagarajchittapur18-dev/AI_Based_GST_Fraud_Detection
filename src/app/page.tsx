"use client";

import React, { useState, useEffect, useCallback } from "react";
import {
  AlertTriangle,
  BarChart3,
  Brain,
  Eye,
  LayoutDashboard,
  Radar,
  Shield,
  TrendingUp,
  IndianRupee,
  Users,
  MapPin,
  Building2,
  Activity,
  ChevronRight,
  Loader2,
  Search,
  ArrowUpDown,
  ArrowUp,
  ArrowDown,
  Info,
  CheckCircle2,
  XCircle,
  Upload,
  FileSpreadsheet,
  Download,
  BookOpen,
  Lightbulb,
  Zap,
  Target,
  FileText,
} from "lucide-react";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import { ScrollArea } from "@/components/ui/scroll-area";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip as RechartsTooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  LineChart,
  Line,
  AreaChart,
  Area,
  Legend,
  ScatterChart,
  Scatter,
  ZAxis,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Radar as RechartsRadar,
} from "recharts";

// Colors
const COLORS = {
  primary: "#10b981",
  danger: "#ef4444",
  warning: "#f59e0b",
  info: "#06b6d4",
  purple: "#8b5cf6",
  slate: "#64748b",
  emerald: "#059669",
  rose: "#e11d48",
  orange: "#ea580c",
};

const CHART_COLORS = [
  "#10b981",
  "#ef4444",
  "#f59e0b",
  "#06b6d4",
  "#8b5cf6",
  "#ec4899",
  "#f97316",
  "#14b8a6",
  "#6366f1",
  "#84cc16",
  "#e11d48",
  "#0891b2",
  "#7c3aed",
  "#db2777",
  "#ea580c",
  "#0d9488",
  "#4f46e5",
  "#be185d",
  "#c2410c",
  "#059669",
];

const RISK_COLORS: Record<string, string> = {
  Critical: "#ef4444",
  High: "#f59e0b",
  Medium: "#06b6d4",
  Low: "#10b981",
};

// Types
interface OverviewData {
  total_transactions: number;
  total_fraud: number;
  fraud_rate: number;
  total_amount: number;
  fraud_amount: number;
  fraud_amount_pct: number;
  avg_fraud_amount: number;
  avg_genuine_amount: number;
  high_risk_taxpayers: number;
  medium_risk_taxpayers: number;
  best_model: string;
  best_model_auc: number;
  anomalies_detected: number;
  states_covered: number;
  industries_covered: number;
}

interface ClassDistribution {
  genuine: number;
  fraudulent: number;
  fraud_rate: number;
}

interface FraudTrends {
  months: string[];
  total_transactions: number[];
  fraud_transactions: number[];
  fraud_rate: number[];
}

interface IndustryAnalysis {
  industries: string[];
  total_transactions: number[];
  fraud_transactions: number[];
  fraud_rates: number[];
  avg_amounts: number[];
  avg_itc_ratios: number[];
}

interface StateAnalysis {
  states: string[];
  total_transactions: number[];
  fraud_transactions: number[];
  fraud_rates: number[];
  avg_amounts: number[];
}

interface ModelComparison {
  model: string;
  training_accuracy?: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number;
  training_time_seconds?: number;
  training_samples_per_second?: number;
}

const MODEL_GUIDE = [
  {
    model: "Logistic Regression",
    purpose: "Fast, interpretable linear baseline; useful for checking whether fraud signals combine in a mostly linear way.",
    tradeoff: "May miss complex nonlinear patterns.",
  },
  {
    model: "Random Forest",
    purpose: "Combines many decision trees to capture nonlinear relationships and feature interactions.",
    tradeoff: "More robust than one tree, but larger and slower to explain.",
  },
  {
    model: "XGBoost",
    purpose: "Boosted trees that iteratively correct earlier errors; often strong on structured transaction data.",
    tradeoff: "Needs tuning and can take longer to train.",
  },
  {
    model: "LightGBM",
    purpose: "Efficient gradient-boosted trees, designed to train quickly on larger tabular datasets.",
    tradeoff: "Performance depends on suitable tree and leaf settings.",
  },
  {
    model: "Decision Tree",
    purpose: "Learns rule-like splits that are easy to inspect and explain.",
    tradeoff: "A single tree can overfit and be less accurate than an ensemble.",
  },
  {
    model: "SVM",
    purpose: "Finds a separating boundary; an RBF kernel can model nonlinear patterns in scaled features.",
    tradeoff: "Can be slower as the number of records grows.",
  },
  {
    model: "Neural Network",
    purpose: "Learns layered nonlinear patterns and interactions between transaction features.",
    tradeoff: "Needs feature scaling and is less directly interpretable.",
  },
] as const;

interface AnomalyResult {
  n_anomalies: number;
  anomaly_rate: number;
}

interface RiskItem {
  taxpayer_id: string;
  gstin: string;
  state: string;
  industry_type: string;
  fraud_probability: number;
  anomaly_score: number;
  risk_score: number;
  risk_category: string;
  transaction_amount: number;
  itc_claimed: number;
  previous_violations: number;
  return_filing_delay: number;
  actual_label: number;
}

interface RiskSummary {
  total: number;
  critical: number;
  high: number;
  medium: number;
  low: number;
  avg_risk_score: number;
}

interface ShapFeature {
  feature: string;
  importance: number;
}

interface IndividualExplanation {
  index: number;
  base_value: number;
  features: {
    feature: string;
    value: number;
    shap_value: number;
  }[];
}

// ============================================================
// MAIN DASHBOARD COMPONENT
// ============================================================
export default function GSTDashboard() {
  const [activeTab, setActiveTab] = useState("overview");
  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [mlServiceActive, setMlServiceActive] = useState(false);

  // Fetch overview on mount
  useEffect(() => {
    async function fetchOverview() {
      try {
        setLoading(true);
        const [res, healthResponse] = await Promise.all([
          fetch("/api/overview"),
          fetch("/api/health").catch(() => null),
        ]);
        if (!res.ok) throw new Error("Failed to fetch overview");
        const [data, health] = await Promise.all([
          res.json(),
          healthResponse?.ok ? healthResponse.json() : Promise.resolve(null),
        ]);
        setOverview(data);
        setMlServiceActive(health?.status === "ok" && health.models_loaded === true);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Unknown error");
      } finally {
        setLoading(false);
      }
    }
    fetchOverview();
  }, []);

  const navItems = [
    { id: "overview", label: "Overview", icon: LayoutDashboard },
    { id: "predict", label: "Upload & Predict", icon: Upload },
    { id: "eda", label: "Exploratory Analysis", icon: BarChart3 },
    { id: "models", label: "Model Comparison", icon: Brain },
    { id: "anomaly", label: "Anomaly Detection", icon: Radar },
    { id: "risk", label: "Risk Ranking", icon: Shield },
    { id: "explainability", label: "Explainable AI", icon: Eye },
    { id: "guide", label: "How It Works", icon: BookOpen },
  ];

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-gray-50">
        <div className="text-center">
          <Loader2 className="h-12 w-12 animate-spin text-emerald-600 mx-auto mb-4" />
          <h2 className="text-xl font-semibold text-gray-700">
            Initializing AI-Based GST Fraud Detection and Risk Analysis System
          </h2>
          <p className="text-gray-500 mt-2">
            Loading ML models and computing analytics...
          </p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-gray-50">
        <Card className="max-w-md">
          <CardHeader>
            <CardTitle className="text-red-600 flex items-center gap-2">
              <AlertTriangle className="h-5 w-5" /> Connection Error
            </CardTitle>
          </CardHeader>
          <CardContent>
            <p className="text-gray-600">{error}</p>
            <p className="text-gray-400 text-sm mt-2">
              Please ensure the ML service is running on port 3030.
            </p>
          </CardContent>
        </Card>
      </div>
    );
  }

  return (
    <div className="min-h-screen flex flex-col bg-gray-50">
      {/* Header */}
      <header className="bg-white border-b border-gray-200 shadow-sm sticky top-0 z-50">
        <div className="max-w-[1600px] mx-auto px-4 sm:px-6">
          <div className="flex items-center justify-between h-16">
            <div className="flex items-center gap-3">
              <div className="flex items-center justify-center w-10 h-10 rounded-lg bg-emerald-600">
                <Shield className="h-6 w-6 text-white" />
              </div>
              <div>
                <h1 className="text-lg font-bold text-gray-900">
                  AI-Based GST Fraud Detection and Risk Analysis System
                </h1>
                <p className="text-xs text-gray-500">
                  Economic Anomaly Prediction System
                </p>
              </div>
            </div>
            <div className="flex items-center gap-3">
              <Badge
                variant="outline"
                className={
                  mlServiceActive
                    ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                    : "bg-amber-50 text-amber-700 border-amber-200"
                }
              >
                {mlServiceActive ? (
                  <Activity className="h-3 w-3 mr-1" />
                ) : (
                  <AlertTriangle className="h-3 w-3 mr-1" />
                )}
                {mlServiceActive ? "ML Service Active" : "Showing Cached Data"}
              </Badge>
              <Badge
                variant="outline"
                className="bg-blue-50 text-blue-700 border-blue-200"
              >
                Best Model: {overview?.best_model || "N/A"}
              </Badge>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-[1600px] mx-auto w-full px-4 sm:px-6 py-6">
        <Tabs
          value={activeTab}
          onValueChange={setActiveTab}
          className="space-y-6"
        >
          {/* Navigation Tabs */}
          <div className="overflow-x-auto">
            <TabsList className="inline-flex h-auto p-1 bg-white border border-gray-200 rounded-lg shadow-sm">
              {navItems.map((item) => (
                <TabsTrigger
                  key={item.id}
                  value={item.id}
                  className="flex items-center gap-2 px-4 py-2.5 data-[state=active]:bg-emerald-50 data-[state=active]:text-emerald-700"
                >
                  <item.icon className="h-4 w-4" />
                  <span className="hidden sm:inline">{item.label}</span>
                  <span className="sm:hidden">{item.label.split(" ")[0]}</span>
                </TabsTrigger>
              ))}
            </TabsList>
          </div>

          {/* Overview Tab */}
          <TabsContent value="overview">
            <OverviewSection overview={overview} />
          </TabsContent>

          {/* Upload & Predict Tab */}
          <TabsContent value="predict">
            <UploadPredictSection />
          </TabsContent>

          {/* EDA Tab */}
          <TabsContent value="eda">
            <EDASection />
          </TabsContent>

          {/* Model Comparison Tab */}
          <TabsContent value="models">
            <ModelComparisonSection />
          </TabsContent>

          {/* Anomaly Detection Tab */}
          <TabsContent value="anomaly">
            <AnomalyDetectionSection />
          </TabsContent>

          {/* Risk Ranking Tab */}
          <TabsContent value="risk">
            <RiskRankingSection />
          </TabsContent>

          {/* Explainable AI Tab */}
          <TabsContent value="explainability">
            <ExplainableAISection />
          </TabsContent>

          {/* How It Works Tab */}
          <TabsContent value="guide">
            <HowItWorksSection />
          </TabsContent>
        </Tabs>
      </main>

      {/* Footer */}
      <footer className="bg-white border-t border-gray-200 mt-auto">
        <div className="max-w-[1600px] mx-auto px-4 sm:px-6 py-4">
          <div className="flex flex-col sm:flex-row items-center justify-between gap-2 text-sm text-gray-500">
            <p>
              © AI-Based GST Fraud Detection and Risk Analysis System. All rights reserved.
            </p>
            <p>
              Powered by ML • XGBoost • LightGBM • SHAP • FastAPI • Next.js
            </p>
          </div>
        </div>
      </footer>
    </div>
  );
}

// ============================================================
// OVERVIEW SECTION
// ============================================================
function OverviewSection({ overview }: { overview: OverviewData | null }) {
  if (!overview) return null;

  const kpiCards = [
    {
      title: "Total Transactions",
      value: overview.total_transactions.toLocaleString(),
      icon: Activity,
      color: "text-emerald-600",
      bg: "bg-emerald-50",
    },
    {
      title: "Fraud Rate",
      value: `${overview.fraud_rate}%`,
      icon: AlertTriangle,
      color: "text-red-600",
      bg: "bg-red-50",
    },
    {
      title: "Total Amount (₹)",
      value: `₹${(overview.total_amount / 1e7).toFixed(2)}Cr`,
      icon: IndianRupee,
      color: "text-blue-600",
      bg: "bg-blue-50",
    },
    {
      title: "Fraud Amount (₹)",
      value: `₹${(overview.fraud_amount / 1e7).toFixed(2)}Cr`,
      icon: TrendingUp,
      color: "text-orange-600",
      bg: "bg-orange-50",
    },
    {
      title: "High Risk Taxpayers",
      value: `${overview.high_risk_taxpayers + overview.medium_risk_taxpayers}`,
      icon: Users,
      color: "text-rose-600",
      bg: "bg-rose-50",
    },
    {
      title: "Anomalies Detected",
      value: overview.anomalies_detected.toLocaleString(),
      icon: Radar,
      color: "text-purple-600",
      bg: "bg-purple-50",
    },
    {
      title: "States Covered",
      value: overview.states_covered.toString(),
      icon: MapPin,
      color: "text-teal-600",
      bg: "bg-teal-50",
    },
    {
      title: "Industries Covered",
      value: overview.industries_covered.toString(),
      icon: Building2,
      color: "text-indigo-600",
      bg: "bg-indigo-50",
    },
  ];

  return (
    <div className="space-y-6">
      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {kpiCards.map((kpi, idx) => (
          <Card key={idx} className="hover:shadow-md transition-shadow">
            <CardContent className="p-4">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-sm text-gray-500">{kpi.title}</p>
                  <p className={`text-2xl font-bold mt-1 ${kpi.color}`}>
                    {kpi.value}
                  </p>
                </div>
                <div className={`p-3 rounded-lg ${kpi.bg}`}>
                  <kpi.icon className={`h-6 w-6 ${kpi.color}`} />
                </div>
              </div>
            </CardContent>
          </Card>
        ))}
      </div>

      {/* Quick Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Fraud Distribution */}
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Fraud Distribution</CardTitle>
            <CardDescription>
              Genuine vs Fraudulent transactions
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={280}>
              <PieChart>
                <Pie
                  data={[
                    {
                      name: "Genuine",
                      value: overview.total_transactions - overview.total_fraud,
                    },
                    { name: "Fraudulent", value: overview.total_fraud },
                  ]}
                  cx="50%"
                  cy="50%"
                  innerRadius={60}
                  outerRadius={100}
                  paddingAngle={5}
                  dataKey="value"
                  label={({ name, percent }) =>
                    `${name} ${(percent * 100).toFixed(1)}%`
                  }
                >
                  <Cell fill={COLORS.primary} />
                  <Cell fill={COLORS.danger} />
                </Pie>
                <RechartsTooltip />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>

        {/* Amount Comparison */}
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Transaction Amount Analysis</CardTitle>
            <CardDescription>
              Average amounts: Genuine vs Fraudulent
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={280}>
              <BarChart
                data={[
                  {
                    category: "Avg Transaction",
                    Genuine: overview.avg_genuine_amount,
                    Fraudulent: overview.avg_fraud_amount,
                  },
                ]}
                layout="vertical"
              >
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis type="number" tickFormatter={(v) => `₹${(v/1000).toFixed(0)}K`} />
                <YAxis dataKey="category" type="category" width={120} />
                <RechartsTooltip
                  formatter={(value: number) => `₹${value.toLocaleString()}`}
                />
                <Legend />
                <Bar
                  dataKey="Genuine"
                  fill={COLORS.primary}
                  radius={[0, 4, 4, 0]}
                />
                <Bar
                  dataKey="Fraudulent"
                  fill={COLORS.danger}
                  radius={[0, 4, 4, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>
      </div>

      {/* System Status */}
      <Card>
        <CardHeader>
          <CardTitle className="text-base">System Performance Summary</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-6">
            <div className="space-y-2">
              <div className="flex justify-between text-sm">
                <span className="text-gray-600">Best Model</span>
                <span className="font-semibold text-emerald-600">
                  {overview.best_model}
                </span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-gray-600">ROC-AUC Score</span>
                <span className="font-semibold text-emerald-600">
                  {overview.best_model_auc}
                </span>
              </div>
              <Progress value={overview.best_model_auc * 100} className="h-2" />
            </div>
            <div className="space-y-2">
              <div className="flex justify-between text-sm">
                <span className="text-gray-600">Fraud Amount Share</span>
                <span className="font-semibold text-red-600">
                  {overview.fraud_amount_pct}%
                </span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-gray-600">Detection Coverage</span>
                <span className="font-semibold text-blue-600">
                  {((overview.anomalies_detected / overview.total_transactions) * 100).toFixed(1)}%
                </span>
              </div>
              <Progress value={overview.fraud_amount_pct} className="h-2" />
            </div>
            <div className="space-y-2">
              <div className="flex justify-between text-sm">
                <span className="text-gray-600">Critical Risk</span>
                <span className="font-semibold text-red-600">
                  {overview.high_risk_taxpayers}
                </span>
              </div>
              <div className="flex justify-between text-sm">
                <span className="text-gray-600">High Risk</span>
                <span className="font-semibold text-orange-600">
                  {overview.medium_risk_taxpayers}
                </span>
              </div>
              <Progress
                value={
                  ((overview.high_risk_taxpayers + overview.medium_risk_taxpayers) /
                    overview.total_transactions) *
                  100
                }
                className="h-2"
              />
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

// ============================================================
// EDA SECTION
// ============================================================
function EDASection() {
  const [classDist, setClassDist] = useState<ClassDistribution | null>(null);
  const [fraudTrends, setFraudTrends] = useState<FraudTrends | null>(null);
  const [industry, setIndustry] = useState<IndustryAnalysis | null>(null);
  const [stateData, setStateData] = useState<StateAnalysis | null>(null);
  const [filingData, setFilingData] = useState<any>(null);
  const [correlation, setCorrelation] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function fetchData() {
      try {
        const [cd, ft, ia, sa, fb, corr] = await Promise.all([
          fetch(`/api/eda/class-distribution`).then((r) => r.json()),
          fetch(`/api/eda/fraud-trends`).then((r) => r.json()),
          fetch(`/api/eda/industry-analysis`).then((r) => r.json()),
          fetch(`/api/eda/state-analysis`).then((r) => r.json()),
          fetch(`/api/eda/filing-behavior`).then((r) => r.json()),
          fetch(`/api/eda/correlation`).then((r) => r.json()),
        ]);
        setClassDist(cd);
        setFraudTrends(ft);
        setIndustry(ia);
        setStateData(sa);
        setFilingData(fb);
        setCorrelation(corr);
      } catch (err) {
        console.error("EDA fetch error:", err);
      } finally {
        setLoading(false);
      }
    }
    fetchData();
  }, []);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20">
        <Loader2 className="h-8 w-8 animate-spin text-emerald-600" />
      </div>
    );
  }

  const industryChartData = industry
    ? industry.industries.map((ind, i) => ({
        industry: ind.length > 12 ? ind.substring(0, 12) + "…" : ind,
        fullName: ind,
        fraud_rate: industry.fraud_rates[i],
        total: industry.total_transactions[i],
        fraud: industry.fraud_transactions[i],
        avg_itc: industry.avg_itc_ratios[i],
      }))
    : [];

  const stateChartData = stateData
    ? stateData.states.slice(0, 15).map((s, i) => ({
        state: s.length > 10 ? s.substring(0, 10) + "…" : s,
        fullName: s,
        fraud_rate: stateData.fraud_rates[i],
        total: stateData.total_transactions[i],
        fraud: stateData.fraud_transactions[i],
      }))
    : [];

  const trendChartData = fraudTrends
    ? fraudTrends.months.map((m, i) => ({
        month: m,
        total: fraudTrends.total_transactions[i],
        fraud: fraudTrends.fraud_transactions[i],
        fraud_rate: fraudTrends.fraud_rate[i],
      }))
    : [];

  const filingChartData = filingData
    ? filingData.categories.map((cat: string, i: number) => ({
        category: cat,
        total: filingData.totals[i],
        fraud: filingData.frauds[i],
        fraud_rate: filingData.fraud_rates[i],
      }))
    : [];

  return (
    <div className="space-y-6">
      {/* Class Distribution + Filing Behavior */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Class Distribution</CardTitle>
            <CardDescription>
              Genuine vs Fraudulent transactions
            </CardDescription>
          </CardHeader>
          <CardContent>
            {classDist && (
              <ResponsiveContainer width="100%" height={300}>
                <PieChart>
                  <Pie
                    data={[
                      { name: "Genuine", value: classDist.genuine },
                      { name: "Fraudulent", value: classDist.fraudulent },
                    ]}
                    cx="50%"
                    cy="50%"
                    innerRadius={70}
                    outerRadius={110}
                    paddingAngle={5}
                    dataKey="value"
                    label={({ name, percent }) =>
                      `${name}: ${(percent * 100).toFixed(1)}%`
                    }
                  >
                    <Cell fill={COLORS.primary} />
                    <Cell fill={COLORS.danger} />
                  </Pie>
                  <RechartsTooltip />
                  <Legend />
                </PieChart>
              </ResponsiveContainer>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">Tax Filing Behavior</CardTitle>
            <CardDescription>Fraud rate by filing category</CardDescription>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={filingChartData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="category" />
                <YAxis yAxisId="left" />
                <YAxis yAxisId="right" orientation="right" />
                <RechartsTooltip />
                <Legend />
                <Bar
                  yAxisId="left"
                  dataKey="total"
                  fill={COLORS.info}
                  name="Total"
                  radius={[4, 4, 0, 0]}
                />
                <Bar
                  yAxisId="left"
                  dataKey="fraud"
                  fill={COLORS.danger}
                  name="Fraud"
                  radius={[4, 4, 0, 0]}
                />
                <Bar
                  yAxisId="right"
                  dataKey="fraud_rate"
                  fill={COLORS.warning}
                  name="Fraud Rate (%)"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>
      </div>

      {/* Fraud Trends */}
      <Card>
        <CardHeader>
          <CardTitle className="text-base">Fraud Trends Over Time</CardTitle>
          <CardDescription>
            Monthly transaction and fraud patterns
          </CardDescription>
        </CardHeader>
        <CardContent>
          <ResponsiveContainer width="100%" height={350}>
            <AreaChart data={trendChartData}>
              <defs>
                <linearGradient id="colorTotal" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor={COLORS.info} stopOpacity={0.3} />
                  <stop offset="95%" stopColor={COLORS.info} stopOpacity={0} />
                </linearGradient>
                <linearGradient id="colorFraud" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor={COLORS.danger} stopOpacity={0.3} />
                  <stop offset="95%" stopColor={COLORS.danger} stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="month" />
              <YAxis yAxisId="left" />
              <YAxis yAxisId="right" orientation="right" />
              <RechartsTooltip />
              <Legend />
              <Area
                yAxisId="left"
                type="monotone"
                dataKey="total"
                stroke={COLORS.info}
                fill="url(#colorTotal)"
                name="Total Transactions"
              />
              <Area
                yAxisId="left"
                type="monotone"
                dataKey="fraud"
                stroke={COLORS.danger}
                fill="url(#colorFraud)"
                name="Fraud Transactions"
              />
              <Line
                yAxisId="right"
                type="monotone"
                dataKey="fraud_rate"
                stroke={COLORS.warning}
                name="Fraud Rate (%)"
                strokeWidth={2}
                dot={{ r: 4 }}
              />
            </AreaChart>
          </ResponsiveContainer>
        </CardContent>
      </Card>

      {/* Industry + State Analysis */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Industry-wise Fraud Analysis</CardTitle>
            <CardDescription>Fraud rates across industries</CardDescription>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={400}>
              <BarChart data={industryChartData} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis type="number" />
                <YAxis dataKey="industry" type="category" width={100} tick={{ fontSize: 11 }} />
                <RechartsTooltip
                  content={({ payload }) => {
                    if (!payload?.length) return null;
                    const d = payload[0].payload;
                    return (
                      <div className="bg-white p-3 border rounded-lg shadow-lg">
                        <p className="font-semibold">{d.fullName}</p>
                        <p className="text-sm">Fraud Rate: {d.fraud_rate}%</p>
                        <p className="text-sm">Total: {d.total}</p>
                        <p className="text-sm">Fraud: {d.fraud}</p>
                      </div>
                    );
                  }}
                />
                <Bar dataKey="fraud_rate" fill={COLORS.danger} name="Fraud Rate (%)" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">State-wise Fraud Distribution</CardTitle>
            <CardDescription>Top 15 states by fraud volume</CardDescription>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={400}>
              <BarChart data={stateChartData} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis type="number" />
                <YAxis dataKey="state" type="category" width={90} tick={{ fontSize: 11 }} />
                <RechartsTooltip
                  content={({ payload }) => {
                    if (!payload?.length) return null;
                    const d = payload[0].payload;
                    return (
                      <div className="bg-white p-3 border rounded-lg shadow-lg">
                        <p className="font-semibold">{d.fullName}</p>
                        <p className="text-sm">Fraud Rate: {d.fraud_rate}%</p>
                        <p className="text-sm">Total: {d.total}</p>
                        <p className="text-sm">Fraud: {d.fraud}</p>
                      </div>
                    );
                  }}
                />
                <Bar dataKey="fraud" fill={COLORS.warning} name="Fraud Transactions" radius={[0, 4, 4, 0]} />
                <Bar dataKey="total" fill={COLORS.info} name="Total Transactions" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>
      </div>

      {/* Correlation Heatmap (simplified as table) */}
      {correlation && (
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Feature Correlation Matrix</CardTitle>
            <CardDescription>Key feature correlations with fraud label</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="overflow-x-auto">
              <div className="min-w-[600px]">
                {(() => {
                  const features = correlation.features;
                  const matrix = correlation.matrix;
                  const fraudIdx = features.indexOf("fraud_label");
                  const correlations = features
                    .map((f: string, i: number) => ({
                      feature: f,
                      correlation: matrix[i][fraudIdx],
                    }))
                    .filter((item: any) => item.feature !== "fraud_label")
                    .sort(
                      (a: any, b: any) =>
                        Math.abs(b.correlation) - Math.abs(a.correlation)
                    );

                  return (
                    <div className="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-5 gap-3">
                      {correlations.map((item: any, idx: number) => {
                        const intensity = Math.abs(item.correlation);
                        const color =
                          item.correlation > 0
                            ? `rgba(239, 68, 68, ${intensity})`
                            : `rgba(16, 185, 129, ${intensity})`;
                        return (
                          <div
                            key={idx}
                            className="p-3 rounded-lg border text-center"
                            style={{ backgroundColor: color + "20" }}
                          >
                            <p className="text-xs font-medium truncate">
                              {item.feature.replace(/_/g, " ")}
                            </p>
                            <p
                              className="text-lg font-bold"
                              style={{ color }}
                            >
                              {item.correlation.toFixed(3)}
                            </p>
                          </div>
                        );
                      })}
                    </div>
                  );
                })()}
              </div>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}

// ============================================================
// MODEL COMPARISON SECTION
// ============================================================
function ModelComparisonSection() {
  const [models, setModels] = useState<ModelComparison[]>([]);
  const [rocCurves, setRocCurves] = useState<any>(null);
  const [confMatrices, setConfMatrices] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [selectedModel, setSelectedModel] = useState<string>("");

  useEffect(() => {
    async function fetchData() {
      try {
        const [mc, rc, cm] = await Promise.all([
          fetch(`/api/models/comparison`).then((r) => r.json()),
          fetch(`/api/models/roc-curves`).then((r) => r.json()),
          fetch(`/api/models/confusion-matrices`).then((r) => r.json()),
        ]);
        setModels(mc);
        setRocCurves(rc);
        setConfMatrices(cm);
        if (mc.length > 0) setSelectedModel(mc[0].model);
      } catch (err) {
        console.error("Model fetch error:", err);
      } finally {
        setLoading(false);
      }
    }
    fetchData();
  }, []);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20">
        <Loader2 className="h-8 w-8 animate-spin text-emerald-600" />
      </div>
    );
  }

  // Prepare radar chart data
  const radarData = models.map((m) => ({
    model: m.model.length > 10 ? m.model.substring(0, 10) + "…" : m.model,
    Accuracy: m.accuracy,
    Precision: m.precision,
    Recall: m.recall,
    "F1 Score": m.f1_score,
    "ROC-AUC": m.roc_auc,
  }));

  // Prepare grouped bar chart data
  const metricsData = models.map((m) => ({
    model: m.model,
    Accuracy: m.accuracy,
    Precision: m.precision,
    Recall: m.recall,
    "F1 Score": m.f1_score,
    "ROC-AUC": m.roc_auc,
  }));
  const hasTrainingMetrics =
    models.length > 0 &&
    models.every(
      (model) =>
        typeof model.training_accuracy === "number" &&
        typeof model.training_time_seconds === "number" &&
        typeof model.training_samples_per_second === "number"
    );

  return (
    <div className="space-y-6">
      {/* Performance Table */}
      <Card>
        <CardHeader>
          <CardTitle className="text-base">Model Performance Comparison</CardTitle>
          <CardDescription>
            Test metrics use held-out data; training details are shown when available from the ML service.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Rank</TableHead>
                  <TableHead>Model</TableHead>
                  <TableHead className="text-center">Train Accuracy</TableHead>
                  <TableHead className="text-center">Test Accuracy</TableHead>
                  <TableHead className="text-center">Precision</TableHead>
                  <TableHead className="text-center">Recall</TableHead>
                  <TableHead className="text-center">F1 Score</TableHead>
                  <TableHead className="text-center">ROC-AUC</TableHead>
                  <TableHead className="text-center">Fit Time</TableHead>
                  <TableHead className="text-center">Samples/sec</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {models.map((m, idx) => (
                  <TableRow key={m.model} className={idx === 0 ? "bg-emerald-50" : ""}>
                    <TableCell>
                      <Badge
                        variant={idx === 0 ? "default" : "outline"}
                        className={
                          idx === 0 ? "bg-emerald-600" : ""
                        }
                      >
                        #{idx + 1}
                      </Badge>
                    </TableCell>
                    <TableCell className="font-medium">{m.model}</TableCell>
                    <TableCell className="text-center">
                      {typeof m.training_accuracy === "number" && Number.isFinite(m.training_accuracy)
                        ? `${(m.training_accuracy * 100).toFixed(1)}%`
                        : "N/A"}
                    </TableCell>
                    <TableCell className="text-center">
                      {(m.accuracy * 100).toFixed(1)}%
                    </TableCell>
                    <TableCell className="text-center">
                      {(m.precision * 100).toFixed(1)}%
                    </TableCell>
                    <TableCell className="text-center">
                      {(m.recall * 100).toFixed(1)}%
                    </TableCell>
                    <TableCell className="text-center">
                      {(m.f1_score * 100).toFixed(1)}%
                    </TableCell>
                    <TableCell className="text-center font-semibold text-emerald-600">
                      {m.roc_auc.toFixed(4)}
                    </TableCell>
                    <TableCell className="text-center">
                      {typeof m.training_time_seconds === "number" && Number.isFinite(m.training_time_seconds)
                        ? `${m.training_time_seconds.toFixed(2)}s`
                        : "N/A"}
                    </TableCell>
                    <TableCell className="text-center">
                      {typeof m.training_samples_per_second === "number" && Number.isFinite(m.training_samples_per_second)
                        ? m.training_samples_per_second.toFixed(0)
                        : "N/A"}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </CardContent>
      </Card>

      {models.length > 0 && !hasTrainingMetrics && (
        <div
          className="rounded-md border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900"
          role="status"
        >
          <p className="font-semibold">Legacy or cached model results are being shown.</p>
          <p className="mt-1">
            Training details are missing. Start or restart the ML service on port 3030 to run the updated benchmark.
          </p>
        </div>
      )}

      <Card>
        <CardHeader>
          <CardTitle className="text-base">Why compare different algorithms?</CardTitle>
          <CardDescription>
            Each model learns patterns differently. No algorithm is guaranteed to win; compare test metrics, fraud recall, and training cost on the same held-out data.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
            {MODEL_GUIDE.map((item) => (
              <div key={item.model} className="rounded-lg border p-4">
                <h3 className="font-semibold text-sm">{item.model}</h3>
                <p className="mt-2 text-sm text-gray-600">{item.purpose}</p>
                <p className="mt-2 text-xs text-gray-500">
                  Trade-off: {item.tradeoff}
                </p>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>

      {/* ROC Curves + Metrics Comparison */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">ROC Curves</CardTitle>
            <CardDescription>
              Receiver Operating Characteristic curves for all models
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={350}>
              <LineChart>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis
                  type="number"
                  dataKey="fpr"
                  domain={[0, 1]}
                  label={{ value: "False Positive Rate", position: "bottom" }}
                />
                <YAxis
                  type="number"
                  dataKey="tpr"
                  domain={[0, 1]}
                  label={{
                    value: "True Positive Rate",
                    angle: -90,
                    position: "left",
                  }}
                />
                <RechartsTooltip />
                <Legend />
                {rocCurves &&
                  Object.entries(rocCurves).map(([name, data]: [string, any], idx) => {
                    const chartData = data.fpr.map(
                      (fpr: number, i: number) => ({
                        fpr,
                        tpr: data.tpr[i],
                      })
                    );
                    return (
                      <Line
                        key={name}
                        data={chartData}
                        type="monotone"
                        dataKey="tpr"
                        stroke={CHART_COLORS[idx % CHART_COLORS.length]}
                        name={`${name} (AUC=${data.auc})`}
                        dot={false}
                        strokeWidth={2}
                      />
                    );
                  })}
                {/* Diagonal line */}
                <Line
                  data={[
                    { fpr: 0, tpr: 0 },
                    { fpr: 1, tpr: 1 },
                  ]}
                  type="linear"
                  dataKey="tpr"
                  stroke="#999"
                  strokeDasharray="5 5"
                  name="Random"
                  dot={false}
                  strokeWidth={1}
                />
              </LineChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">Metrics Comparison</CardTitle>
            <CardDescription>
              Side-by-side model performance metrics
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={350}>
              <BarChart data={metricsData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="model" tick={{ fontSize: 10 }} angle={-20} textAnchor="end" height={60} />
                <YAxis domain={[0, 1]} />
                <RechartsTooltip />
                <Legend />
                <Bar dataKey="Accuracy" fill={COLORS.primary} radius={[2, 2, 0, 0]} />
                <Bar dataKey="Precision" fill={COLORS.info} radius={[2, 2, 0, 0]} />
                <Bar dataKey="Recall" fill={COLORS.warning} radius={[2, 2, 0, 0]} />
                <Bar dataKey="F1 Score" fill={COLORS.purple} radius={[2, 2, 0, 0]} />
                <Bar dataKey="ROC-AUC" fill={COLORS.danger} radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>
      </div>

      {/* Confusion Matrices */}
      <Card>
        <CardHeader>
          <CardTitle className="text-base">Confusion Matrices</CardTitle>
          <CardDescription>
            Classification results for each model
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
            {confMatrices &&
              Object.entries(confMatrices).map(([name, matrix]: [string, any]) => {
                const total =
                  matrix[0][0] + matrix[0][1] + matrix[1][0] + matrix[1][1];
                return (
                  <div key={name} className="border rounded-lg p-4">
                    <h4 className="font-semibold text-sm mb-3 text-center">
                      {name}
                    </h4>
                    <div className="grid grid-cols-2 gap-1 text-center text-sm">
                      <div className="bg-emerald-100 p-2 rounded">
                        <p className="text-xs text-gray-500">TN</p>
                        <p className="font-bold text-emerald-700">
                          {matrix[0][0]}
                        </p>
                      </div>
                      <div className="bg-red-100 p-2 rounded">
                        <p className="text-xs text-gray-500">FP</p>
                        <p className="font-bold text-red-700">
                          {matrix[0][1]}
                        </p>
                      </div>
                      <div className="bg-orange-100 p-2 rounded">
                        <p className="text-xs text-gray-500">FN</p>
                        <p className="font-bold text-orange-700">
                          {matrix[1][0]}
                        </p>
                      </div>
                      <div className="bg-emerald-100 p-2 rounded">
                        <p className="text-xs text-gray-500">TP</p>
                        <p className="font-bold text-emerald-700">
                          {matrix[1][1]}
                        </p>
                      </div>
                    </div>
                  </div>
                );
              })}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

// ============================================================
// ANOMALY DETECTION SECTION
// ============================================================
function AnomalyDetectionSection() {
  const [anomalySummary, setAnomalySummary] = useState<Record<string, AnomalyResult> | null>(null);
  const [anomalyResults, setAnomalyResults] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function fetchData() {
      try {
        const [summary, results] = await Promise.all([
          fetch(`/api/anomaly/summary`).then((r) => r.json()),
          fetch(`/api/anomaly/results`).then((r) => r.json()),
        ]);
        setAnomalySummary(summary);
        setAnomalyResults(results);
      } catch (err) {
        console.error("Anomaly fetch error:", err);
      } finally {
        setLoading(false);
      }
    }
    fetchData();
  }, []);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20">
        <Loader2 className="h-8 w-8 animate-spin text-emerald-600" />
      </div>
    );
  }

  const summaryCards = anomalySummary
    ? Object.entries(anomalySummary).map(([name, data]) => ({
        name,
        ...data,
      }))
    : [];

  const algoColors: Record<string, string> = {
    "Isolation Forest": COLORS.primary,
    LOF: COLORS.info,
    "One-Class SVM": COLORS.warning,
    Ensemble: COLORS.danger,
  };

  return (
    <div className="space-y-6">
      {/* Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {summaryCards.map((algo) => (
          <Card key={algo.name}>
            <CardContent className="p-4">
              <div className="flex items-center justify-between mb-3">
                <h3 className="font-semibold text-sm">{algo.name}</h3>
                <div
                  className="w-3 h-3 rounded-full"
                  style={{ backgroundColor: algoColors[algo.name] || COLORS.slate }}
                />
              </div>
              <div className="space-y-2">
                <div className="flex justify-between">
                  <span className="text-gray-500 text-sm">Anomalies</span>
                  <span className="font-bold text-lg">{algo.n_anomalies}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-gray-500 text-sm">Anomaly Rate</span>
                  <span className="font-semibold">{algo.anomaly_rate}%</span>
                </div>
                <Progress value={algo.anomaly_rate} className="h-2" />
              </div>
            </CardContent>
          </Card>
        ))}
      </div>

      {/* Anomaly Detection Comparison Chart */}
      <Card>
        <CardHeader>
          <CardTitle className="text-base">Algorithm Comparison</CardTitle>
          <CardDescription>
            Number of anomalies detected by each algorithm
          </CardDescription>
        </CardHeader>
        <CardContent>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={summaryCards}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis />
              <RechartsTooltip />
              <Bar dataKey="n_anomalies" name="Anomalies Detected" radius={[4, 4, 0, 0]}>
                {summaryCards.map((entry, idx) => (
                  <Cell
                    key={idx}
                    fill={algoColors[entry.name] || CHART_COLORS[idx]}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </CardContent>
      </Card>

      {/* Anomaly Detection Patterns */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">
              Anomaly Detection Methodology
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            {[
              {
                name: "Isolation Forest",
                desc: "Isolates anomalies by randomly selecting features and split values. Anomalies require fewer splits to isolate.",
                icon: "🌲",
              },
              {
                name: "Local Outlier Factor (LOF)",
                desc: "Measures local deviation of density of a sample w.r.t. its neighbors. Anomalies have substantially lower density.",
                icon: "📍",
              },
              {
                name: "One-Class SVM",
                desc: "Learns a decision boundary for normal data in a high-dimensional space. Points outside are anomalies.",
                icon: "⭕",
              },
              {
                name: "Ensemble Method",
                desc: "Combines results from all algorithms. A point is flagged if 2+ algorithms agree it is anomalous.",
                icon: "🎯",
              },
            ].map((method) => (
              <div key={method.name} className="flex gap-3 p-3 rounded-lg bg-gray-50">
                <span className="text-2xl">{method.icon}</span>
                <div>
                  <h4 className="font-semibold text-sm">{method.name}</h4>
                  <p className="text-xs text-gray-600 mt-1">{method.desc}</p>
                </div>
              </div>
            ))}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">Fraud Pattern Types Detected</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            {[
              {
                pattern: "Inflated ITC Claims",
                desc: "Input Tax Credit claimed significantly exceeds GST paid on purchases",
                severity: "High",
                color: "text-red-600",
              },
              {
                pattern: "Circular Trading",
                desc: "Goods circulate among related entities to generate fake invoices",
                severity: "Critical",
                color: "text-red-700",
              },
              {
                pattern: "Fake Invoice Generation",
                desc: "Invoices issued without actual supply of goods or services",
                severity: "Critical",
                color: "text-red-700",
              },
              {
                pattern: "Shell Company Activities",
                desc: "Entities exist only on paper to facilitate fraudulent transactions",
                severity: "High",
                color: "text-red-600",
              },
              {
                pattern: "Unusual Transaction Volumes",
                desc: "Transaction patterns deviate significantly from industry norms",
                severity: "Medium",
                color: "text-orange-600",
              },
            ].map((pattern) => (
              <div
                key={pattern.pattern}
                className="flex items-center justify-between p-3 rounded-lg bg-gray-50"
              >
                <div>
                  <h4 className="font-semibold text-sm">{pattern.pattern}</h4>
                  <p className="text-xs text-gray-600 mt-1">{pattern.desc}</p>
                </div>
                <Badge
                  variant="outline"
                  className={pattern.color}
                >
                  {pattern.severity}
                </Badge>
              </div>
            ))}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

// ============================================================
// RISK RANKING SECTION
// ============================================================
function RiskRankingSection() {
  const [riskSummary, setRiskSummary] = useState<RiskSummary | null>(null);
  const [riskData, setRiskData] = useState<RiskItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [categoryFilter, setCategoryFilter] = useState("All");
  const [searchQuery, setSearchQuery] = useState("");
  const [sortField, setSortField] = useState<string>("risk_score");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");

  const fetchRiskData = useCallback(async () => {
    try {
      const [summary, ranking] = await Promise.all([
        fetch(`/api/risk/summary`).then((r) => r.json()),
        fetch(
          `/api/risk/ranking?limit=200${categoryFilter !== "All" ? `&category=${categoryFilter}` : ""}`
        ).then((r) => r.json()),
      ]);
      setRiskSummary(summary);
      setRiskData(ranking);
    } catch (err) {
      console.error("Risk fetch error:", err);
    } finally {
      setLoading(false);
    }
  }, [categoryFilter]);

  useEffect(() => {
    fetchRiskData();
  }, [fetchRiskData]);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20">
        <Loader2 className="h-8 w-8 animate-spin text-emerald-600" />
      </div>
    );
  }

  const filteredData = riskData
    .filter(
      (item) =>
        item.taxpayer_id.toLowerCase().includes(searchQuery.toLowerCase()) ||
        item.gstin.toLowerCase().includes(searchQuery.toLowerCase()) ||
        item.state.toLowerCase().includes(searchQuery.toLowerCase()) ||
        item.industry_type.toLowerCase().includes(searchQuery.toLowerCase())
    )
    .sort((a, b) => {
      const aVal = (a as any)[sortField];
      const bVal = (b as any)[sortField];
      return sortDir === "asc"
        ? aVal > bVal
          ? 1
          : -1
        : aVal < bVal
        ? 1
        : -1;
    });

  const handleSort = (field: string) => {
    if (sortField === field) {
      setSortDir(sortDir === "asc" ? "desc" : "asc");
    } else {
      setSortField(field);
      setSortDir("desc");
    }
  };

  const SortIcon = ({ field }: { field: string }) => {
    if (sortField !== field) return <ArrowUpDown className="h-3 w-3 ml-1" />;
    return sortDir === "asc" ? (
      <ArrowUp className="h-3 w-3 ml-1" />
    ) : (
      <ArrowDown className="h-3 w-3 ml-1" />
    );
  };

  return (
    <div className="space-y-6">
      {/* Risk Summary Cards */}
      {riskSummary && (
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-4">
          <Card>
            <CardContent className="p-4 text-center">
              <p className="text-2xl font-bold">{riskSummary.total}</p>
              <p className="text-sm text-gray-500">Total Taxpayers</p>
            </CardContent>
          </Card>
          <Card className="border-red-200">
            <CardContent className="p-4 text-center">
              <p className="text-2xl font-bold text-red-600">
                {riskSummary.critical}
              </p>
              <p className="text-sm text-gray-500">Critical Risk</p>
            </CardContent>
          </Card>
          <Card className="border-orange-200">
            <CardContent className="p-4 text-center">
              <p className="text-2xl font-bold text-orange-600">
                {riskSummary.high}
              </p>
              <p className="text-sm text-gray-500">High Risk</p>
            </CardContent>
          </Card>
          <Card className="border-blue-200">
            <CardContent className="p-4 text-center">
              <p className="text-2xl font-bold text-blue-600">
                {riskSummary.medium}
              </p>
              <p className="text-sm text-gray-500">Medium Risk</p>
            </CardContent>
          </Card>
          <Card className="border-emerald-200">
            <CardContent className="p-4 text-center">
              <p className="text-2xl font-bold text-emerald-600">
                {riskSummary.low}
              </p>
              <p className="text-sm text-gray-500">Low Risk</p>
            </CardContent>
          </Card>
        </div>
      )}

      {/* Risk Distribution Chart */}
      {riskSummary && (
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Risk Category Distribution</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <ResponsiveContainer width="100%" height={280}>
                <PieChart>
                  <Pie
                    data={[
                      { name: "Critical", value: riskSummary.critical },
                      { name: "High", value: riskSummary.high },
                      { name: "Medium", value: riskSummary.medium },
                      { name: "Low", value: riskSummary.low },
                    ]}
                    cx="50%"
                    cy="50%"
                    innerRadius={50}
                    outerRadius={90}
                    paddingAngle={3}
                    dataKey="value"
                    label={({ name, percent }) =>
                      `${name} ${(percent * 100).toFixed(1)}%`
                    }
                  >
                    <Cell fill={RISK_COLORS.Critical} />
                    <Cell fill={RISK_COLORS.High} />
                    <Cell fill={RISK_COLORS.Medium} />
                    <Cell fill={RISK_COLORS.Low} />
                  </Pie>
                  <RechartsTooltip />
                  <Legend />
                </PieChart>
              </ResponsiveContainer>

              <ResponsiveContainer width="100%" height={280}>
                <BarChart
                  data={[
                    { name: "Critical", value: riskSummary.critical, color: RISK_COLORS.Critical },
                    { name: "High", value: riskSummary.high, color: RISK_COLORS.High },
                    { name: "Medium", value: riskSummary.medium, color: RISK_COLORS.Medium },
                    { name: "Low", value: riskSummary.low, color: RISK_COLORS.Low },
                  ]}
                >
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="name" />
                  <YAxis />
                  <RechartsTooltip />
                  <Bar dataKey="value" name="Count" radius={[4, 4, 0, 0]}>
                    {[
                      { name: "Critical", value: riskSummary.critical },
                      { name: "High", value: riskSummary.high },
                      { name: "Medium", value: riskSummary.medium },
                      { name: "Low", value: riskSummary.low },
                    ].map((entry, idx) => (
                      <Cell
                        key={idx}
                        fill={
                          [RISK_COLORS.Critical, RISK_COLORS.High, RISK_COLORS.Medium, RISK_COLORS.Low][idx]
                        }
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Risk Ranking Table */}
      <Card>
        <CardHeader>
          <CardTitle className="text-base">Taxpayer Risk Ranking</CardTitle>
          <CardDescription>
            Top flagged taxpayers sorted by risk score
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="flex flex-col sm:flex-row gap-3 mb-4">
            <div className="relative flex-1">
              <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-gray-400" />
              <Input
                placeholder="Search by ID, GSTIN, state, or industry..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="pl-9"
              />
            </div>
            <Select value={categoryFilter} onValueChange={setCategoryFilter}>
              <SelectTrigger className="w-full sm:w-[180px]">
                <SelectValue placeholder="Filter by risk" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="All">All Categories</SelectItem>
                <SelectItem value="Critical">Critical</SelectItem>
                <SelectItem value="High">High</SelectItem>
                <SelectItem value="Medium">Medium</SelectItem>
                <SelectItem value="Low">Low</SelectItem>
              </SelectContent>
            </Select>
          </div>

          <ScrollArea className="max-h-[500px]">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="cursor-pointer" onClick={() => handleSort("taxpayer_id")}>
                    Taxpayer ID <SortIcon field="taxpayer_id" />
                  </TableHead>
                  <TableHead>GSTIN</TableHead>
                  <TableHead>State</TableHead>
                  <TableHead>Industry</TableHead>
                  <TableHead className="cursor-pointer" onClick={() => handleSort("risk_score")}>
                    Risk Score <SortIcon field="risk_score" />
                  </TableHead>
                  <TableHead>Category</TableHead>
                  <TableHead className="cursor-pointer" onClick={() => handleSort("fraud_probability")}>
                    Fraud Prob <SortIcon field="fraud_probability" />
                  </TableHead>
                  <TableHead className="cursor-pointer" onClick={() => handleSort("transaction_amount")}>
                    Amount (₹) <SortIcon field="transaction_amount" />
                  </TableHead>
                  <TableHead>ITC Claimed</TableHead>
                  <TableHead>Violations</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {filteredData.slice(0, 50).map((item, idx) => (
                  <TableRow key={idx}>
                    <TableCell className="font-mono text-xs">
                      {item.taxpayer_id}
                    </TableCell>
                    <TableCell className="font-mono text-xs">
                      {item.gstin}
                    </TableCell>
                    <TableCell className="text-xs">{item.state}</TableCell>
                    <TableCell className="text-xs">
                      {item.industry_type}
                    </TableCell>
                    <TableCell>
                      <div className="flex items-center gap-2">
                        <Progress
                          value={item.risk_score * 100}
                          className="h-2 w-16"
                        />
                        <span className="text-xs font-semibold">
                          {(item.risk_score * 100).toFixed(1)}%
                        </span>
                      </div>
                    </TableCell>
                    <TableCell>
                      <Badge
                        style={{
                          backgroundColor: RISK_COLORS[item.risk_category] + "20",
                          color: RISK_COLORS[item.risk_category],
                          borderColor: RISK_COLORS[item.risk_category],
                        }}
                        variant="outline"
                      >
                        {item.risk_category}
                      </Badge>
                    </TableCell>
                    <TableCell className="text-xs">
                      {(item.fraud_probability * 100).toFixed(1)}%
                    </TableCell>
                    <TableCell className="text-xs font-mono">
                      ₹{item.transaction_amount.toLocaleString()}
                    </TableCell>
                    <TableCell className="text-xs font-mono">
                      ₹{item.itc_claimed.toLocaleString()}
                    </TableCell>
                    <TableCell className="text-xs">
                      {item.previous_violations}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </ScrollArea>
        </CardContent>
      </Card>
    </div>
  );
}

// ============================================================
// EXPLAINABLE AI SECTION
// ============================================================
function ExplainableAISection() {
  const [shapFeatures, setShapFeatures] = useState<ShapFeature[]>([]);
  const [explanations, setExplanations] = useState<IndividualExplanation[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedExplanation, setSelectedExplanation] = useState(0);

  useEffect(() => {
    async function fetchData() {
      try {
        const [fi, ie] = await Promise.all([
          fetch(`/api/explainability/shap`).then((r) =>
            r.json()
          ),
          fetch(`/api/explainability/individual`).then(
            (r) => r.json()
          ),
        ]);
        setShapFeatures(fi);
        setExplanations(ie);
      } catch (err) {
        console.error("SHAP fetch error:", err);
      } finally {
        setLoading(false);
      }
    }
    fetchData();
  }, []);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20">
        <Loader2 className="h-8 w-8 animate-spin text-emerald-600" />
      </div>
    );
  }

  const topFeatures = shapFeatures.slice(0, 15);
  const featureChartData = topFeatures.map((f) => ({
    feature: f.feature.replace(/_/g, " "),
    importance: f.importance,
  }));

  const currentExplanation = explanations[selectedExplanation];

  return (
    <div className="space-y-6">
      {/* SHAP Feature Importance */}
      <Card>
        <CardHeader>
          <CardTitle className="text-base">SHAP Feature Importance</CardTitle>
          <CardDescription>
            Mean absolute SHAP values showing feature contribution to fraud
            prediction
          </CardDescription>
        </CardHeader>
        <CardContent>
          <ResponsiveContainer width="100%" height={400}>
            <BarChart data={featureChartData} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" />
              <YAxis
                dataKey="feature"
                type="category"
                width={140}
                tick={{ fontSize: 11 }}
              />
              <RechartsTooltip
                formatter={(value: number) => value.toFixed(4)}
              />
              <Bar dataKey="importance" name="SHAP Importance" radius={[0, 4, 4, 0]}>
                {featureChartData.map((_, idx) => (
                  <Cell
                    key={idx}
                    fill={idx < 5 ? COLORS.danger : idx < 10 ? COLORS.warning : COLORS.info}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </CardContent>
      </Card>

      {/* Top Features Summary */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <Card className="lg:col-span-1">
          <CardHeader>
            <CardTitle className="text-base">Top Risk Factors</CardTitle>
            <CardDescription>Features most indicative of fraud</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            {topFeatures.slice(0, 10).map((f, idx) => (
              <div key={idx} className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span className="w-6 h-6 rounded-full bg-red-100 text-red-700 text-xs flex items-center justify-center font-bold">
                    {idx + 1}
                  </span>
                  <span className="text-sm">
                    {f.feature.replace(/_/g, " ")}
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <Progress
                    value={
                      (f.importance / topFeatures[0].importance) * 100
                    }
                    className="h-2 w-20"
                  />
                  <span className="text-xs font-mono w-16 text-right">
                    {f.importance.toFixed(3)}
                  </span>
                </div>
              </div>
            ))}
          </CardContent>
        </Card>

        {/* Individual Explanation */}
        <Card className="lg:col-span-2">
          <CardHeader>
            <div className="flex items-center justify-between">
              <div>
                <CardTitle className="text-base">
                  Individual Explanation
                </CardTitle>
                <CardDescription>
                  SHAP values for a specific flagged taxpayer
                </CardDescription>
              </div>
              <div className="flex gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() =>
                    setSelectedExplanation(Math.max(0, selectedExplanation - 1))
                  }
                  disabled={selectedExplanation === 0}
                >
                  Previous
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() =>
                    setSelectedExplanation(
                      Math.min(
                        explanations.length - 1,
                        selectedExplanation + 1
                      )
                    )
                  }
                  disabled={selectedExplanation === explanations.length - 1}
                >
                  Next
                </Button>
              </div>
            </div>
          </CardHeader>
          <CardContent>
            {currentExplanation && (
              <div className="space-y-4">
                <div className="flex items-center gap-2 text-sm text-gray-600">
                  <Info className="h-4 w-4" />
                  <span>
                    Base Value: {currentExplanation.base_value.toFixed(4)} •
                    Showing top 10 contributing features
                  </span>
                </div>
                <ResponsiveContainer width="100%" height={350}>
                  <BarChart
                    data={currentExplanation.features
                      .slice(0, 10)
                      .map((f) => ({
                        feature: f.feature.replace(/_/g, " "),
                        shap_value: f.shap_value,
                        value: f.value,
                      }))}
                    layout="vertical"
                  >
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis type="number" />
                    <YAxis
                      dataKey="feature"
                      type="category"
                      width={140}
                      tick={{ fontSize: 11 }}
                    />
                    <RechartsTooltip
                      content={({ payload }) => {
                        if (!payload?.length) return null;
                        const d = payload[0].payload;
                        return (
                          <div className="bg-white p-3 border rounded-lg shadow-lg">
                            <p className="font-semibold">{d.feature}</p>
                            <p className="text-sm">
                              SHAP Value: {d.shap_value.toFixed(4)}
                            </p>
                            <p className="text-sm">
                              Feature Value: {d.value.toFixed(4)}
                            </p>
                          </div>
                        );
                      }}
                    />
                    <Bar dataKey="shap_value" name="SHAP Value" radius={[0, 4, 4, 0]}>
                      {currentExplanation.features
                        .slice(0, 10)
                        .map((f, idx) => (
                          <Cell
                            key={idx}
                            fill={f.shap_value > 0 ? COLORS.danger : COLORS.primary}
                          />
                        ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>

                {/* Feature contribution details */}
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                  {currentExplanation.features.slice(0, 6).map((f, idx) => (
                    <div
                      key={idx}
                      className={`p-2 rounded-lg text-xs ${
                        f.shap_value > 0
                          ? "bg-red-50 border border-red-200"
                          : "bg-emerald-50 border border-emerald-200"
                      }`}
                    >
                      <p className="font-semibold">
                        {f.feature.replace(/_/g, " ")}
                      </p>
                      <p>Value: {f.value.toFixed(3)}</p>
                      <p
                        className={`font-mono ${
                          f.shap_value > 0 ? "text-red-600" : "text-emerald-600"
                        }`}
                      >
                        SHAP: {f.shap_value > 0 ? "+" : ""}
                        {f.shap_value.toFixed(4)}
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      </div>

      {/* SHAP Explanation Guide */}
      <Card>
        <CardHeader>
          <CardTitle className="text-base">Understanding SHAP Explanations</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div className="flex gap-3 p-3 rounded-lg bg-red-50 border border-red-200">
              <ArrowUp className="h-5 w-5 text-red-600 shrink-0 mt-0.5" />
              <div>
                <h4 className="font-semibold text-sm text-red-700">
                  Positive SHAP Value
                </h4>
                <p className="text-xs text-red-600 mt-1">
                  Feature increases fraud probability. Red bars indicate risk
                  factors that push the prediction toward fraud.
                </p>
              </div>
            </div>
            <div className="flex gap-3 p-3 rounded-lg bg-emerald-50 border border-emerald-200">
              <ArrowDown className="h-5 w-5 text-emerald-600 shrink-0 mt-0.5" />
              <div>
                <h4 className="font-semibold text-sm text-emerald-700">
                  Negative SHAP Value
                </h4>
                <p className="text-xs text-emerald-600 mt-1">
                  Feature decreases fraud probability. Green bars indicate
                  protective factors that push the prediction toward genuine.
                </p>
              </div>
            </div>
            <div className="flex gap-3 p-3 rounded-lg bg-blue-50 border border-blue-200">
              <Info className="h-5 w-5 text-blue-600 shrink-0 mt-0.5" />
              <div>
                <h4 className="font-semibold text-sm text-blue-700">
                  Base Value
                </h4>
                <p className="text-xs text-blue-600 mt-1">
                  The average model prediction across all samples. Individual
                  predictions deviate from this based on feature contributions.
                </p>
              </div>
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

// ============================================================
// UPLOAD & PREDICT SECTION
// ============================================================
function UploadPredictSection() {
  const [activeSubTab, setActiveSubTab] = useState<"csv" | "manual">("csv");
  const [uploading, setUploading] = useState(false);
  const [uploadResult, setUploadResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);

  // Manual prediction form state
  const [manualForm, setManualForm] = useState({
    transaction_amount: 50000,
    gst_amount: 9000,
    cgst: 4500,
    sgst: 4500,
    igst: 0,
    itc_claimed: 8500,
    itc_utilized: 7000,
    return_filing_delay: 0,
    previous_violations: 0,
    annual_turnover: 5000000,
    transaction_frequency: 15,
    tax_filing_history: "Regular",
    industry_type: "Trading",
    state: "Maharashtra",
    invoice_date: "2024-01-15",
  });
  const [manualResult, setManualResult] = useState<any>(null);
  const [manualLoading, setManualLoading] = useState(false);

  const handleFileUpload = async (file: File) => {
    if (!file.name.endsWith(".csv")) {
      setError("Please upload a CSV file");
      return;
    }
    setUploading(true);
    setError(null);
    setUploadResult(null);

    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await fetch("/api/predict/upload", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (data.error) {
        setError(data.error);
      } else {
        setUploadResult(data);
      }
    } catch (err) {
      setError("Failed to process CSV. Ensure ML service is running.");
    } finally {
      setUploading(false);
    }
  };

  const handleManualPredict = async () => {
    setManualLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/predict/single", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(manualForm),
      });
      const data = await res.json();
      if (data.error) {
        setError(data.error);
      } else {
        setManualResult(data);
      }
    } catch (err) {
      setError("Failed to predict. Ensure ML service is running.");
    } finally {
      setManualLoading(false);
    }
  };

  const handleDownloadTemplate = async () => {
    try {
      const res = await fetch("/api/sample-csv");
      const blob = await res.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "gst_sample_template.csv";
      a.click();
      window.URL.revokeObjectURL(url);
    } catch {
      setError("Failed to download template");
    }
  };

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileUpload(e.dataTransfer.files[0]);
    }
  };

  return (
    <div className="space-y-6">
      {/* Sub-tab toggle */}
      <div className="flex gap-2">
        <Button
          variant={activeSubTab === "csv" ? "default" : "outline"}
          className={activeSubTab === "csv" ? "bg-emerald-600" : ""}
          onClick={() => setActiveSubTab("csv")}
        >
          <FileSpreadsheet className="h-4 w-4 mr-2" />
          Upload CSV
        </Button>
        <Button
          variant={activeSubTab === "manual" ? "default" : "outline"}
          className={activeSubTab === "manual" ? "bg-emerald-600" : ""}
          onClick={() => setActiveSubTab("manual")}
        >
          <Target className="h-4 w-4 mr-2" />
          Manual Entry
        </Button>
      </div>

      {error && (
        <Card className="border-red-200 bg-red-50">
          <CardContent className="p-4 flex items-center gap-2 text-red-700">
            <AlertTriangle className="h-5 w-5" />
            <span className="text-sm">{error}</span>
          </CardContent>
        </Card>
      )}

      {activeSubTab === "csv" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Upload Area */}
          <Card>
            <CardHeader>
              <CardTitle className="text-base">Upload GST Transaction CSV</CardTitle>
              <CardDescription>
                Upload a CSV file with GST transaction data for batch fraud prediction
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div
                className={`border-2 border-dashed rounded-xl p-8 text-center transition-colors ${
                  dragActive ? "border-emerald-500 bg-emerald-50" : "border-gray-300 hover:border-emerald-400"
                }`}
                onDragEnter={handleDrag}
                onDragLeave={handleDrag}
                onDragOver={handleDrag}
                onDrop={handleDrop}
              >
                {uploading ? (
                  <div className="flex flex-col items-center gap-3">
                    <Loader2 className="h-10 w-10 animate-spin text-emerald-600" />
                    <p className="text-sm text-gray-600">Processing your CSV file...</p>
                  </div>
                ) : (
                  <div className="flex flex-col items-center gap-3">
                    <Upload className="h-10 w-10 text-gray-400" />
                    <p className="font-semibold text-gray-700">
                      Drag & drop your CSV file here
                    </p>
                    <p className="text-sm text-gray-500">or click to browse</p>
                    <input
                      type="file"
                      accept=".csv"
                      className="hidden"
                      id="csv-upload"
                      onChange={(e) => {
                        if (e.target.files?.[0]) handleFileUpload(e.target.files[0]);
                      }}
                    />
                    <Button
                      variant="outline"
                      onClick={() => document.getElementById("csv-upload")?.click()}
                    >
                      Choose File
                    </Button>
                  </div>
                )}
              </div>

              <div className="flex items-center justify-between">
                <Button variant="ghost" size="sm" onClick={handleDownloadTemplate}>
                  <Download className="h-4 w-4 mr-2" />
                  Download Sample Template
                </Button>
              </div>

              <div className="bg-gray-50 rounded-lg p-4">
                <h4 className="font-semibold text-sm mb-2">Required Columns:</h4>
                <div className="flex flex-wrap gap-2">
                  {["transaction_amount", "gst_amount", "itc_claimed", "itc_utilized", "return_filing_delay", "previous_violations", "annual_turnover", "transaction_frequency"].map((col) => (
                    <Badge key={col} variant="outline" className="text-xs">{col}</Badge>
                  ))}
                </div>
                <h4 className="font-semibold text-sm mt-3 mb-2">Optional Columns:</h4>
                <div className="flex flex-wrap gap-2">
                  {["cgst", "sgst", "igst", "tax_filing_history", "industry_type", "state", "invoice_date"].map((col) => (
                    <Badge key={col} variant="secondary" className="text-xs">{col}</Badge>
                  ))}
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Upload Results */}
          {uploadResult && (
            <div className="space-y-4">
              <Card>
                <CardHeader>
                  <CardTitle className="text-base">Batch Prediction Results</CardTitle>
                  <CardDescription>
                    File: {uploadResult.filename} | {uploadResult.total_transactions} transactions analyzed
                  </CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    <div className="p-3 rounded-lg bg-emerald-50 text-center">
                      <p className="text-xs text-gray-500">Genuine</p>
                      <p className="text-xl font-bold text-emerald-600">{uploadResult.predicted_genuine}</p>
                    </div>
                    <div className="p-3 rounded-lg bg-red-50 text-center">
                      <p className="text-xs text-gray-500">Fraudulent</p>
                      <p className="text-xl font-bold text-red-600">{uploadResult.predicted_fraud}</p>
                    </div>
                    <div className="p-3 rounded-lg bg-orange-50 text-center">
                      <p className="text-xs text-gray-500">Fraud Rate</p>
                      <p className="text-xl font-bold text-orange-600">{uploadResult.fraud_rate}%</p>
                    </div>
                    <div className="p-3 rounded-lg bg-blue-50 text-center">
                      <p className="text-xs text-gray-500">Avg Risk</p>
                      <p className="text-xl font-bold text-blue-600">{(uploadResult.avg_risk_score * 100).toFixed(1)}%</p>
                    </div>
                  </div>

                  <div className="grid grid-cols-4 gap-2">
                    <div className="text-center p-2 rounded bg-red-100">
                      <p className="text-lg font-bold text-red-700">{uploadResult.critical_count}</p>
                      <p className="text-xs text-red-600">Critical</p>
                    </div>
                    <div className="text-center p-2 rounded bg-orange-100">
                      <p className="text-lg font-bold text-orange-700">{uploadResult.high_count}</p>
                      <p className="text-xs text-orange-600">High</p>
                    </div>
                    <div className="text-center p-2 rounded bg-blue-100">
                      <p className="text-lg font-bold text-blue-700">{uploadResult.medium_count}</p>
                      <p className="text-xs text-blue-600">Medium</p>
                    </div>
                    <div className="text-center p-2 rounded bg-emerald-100">
                      <p className="text-lg font-bold text-emerald-700">{uploadResult.low_count}</p>
                      <p className="text-xs text-emerald-600">Low</p>
                    </div>
                  </div>

                  <Separator />

                  <ScrollArea className="max-h-[300px]">
                    <Table>
                      <TableHeader>
                        <TableRow>
                          <TableHead>Row</TableHead>
                          <TableHead>Amount</TableHead>
                          <TableHead>Fraud Prob</TableHead>
                          <TableHead>Risk</TableHead>
                          <TableHead>Category</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {uploadResult.rows?.slice(0, 50).map((row: any, idx: number) => (
                          <TableRow key={idx}>
                            <TableCell className="text-xs">#{idx + 1}</TableCell>
                            <TableCell className="text-xs font-mono">₹{row.transaction_amount?.toLocaleString()}</TableCell>
                            <TableCell className="text-xs">{(row.fraud_probability * 100).toFixed(1)}%</TableCell>
                            <TableCell>
                              <Progress value={row.risk_score * 100} className="h-2 w-16" />
                            </TableCell>
                            <TableCell>
                              <Badge
                                variant="outline"
                                style={{
                                  backgroundColor: RISK_COLORS[row.risk_category] + "20",
                                  color: RISK_COLORS[row.risk_category],
                                  borderColor: RISK_COLORS[row.risk_category],
                                }}
                              >
                                {row.risk_category}
                              </Badge>
                            </TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </ScrollArea>
                </CardContent>
              </Card>
            </div>
          )}
        </div>
      )}

      {activeSubTab === "manual" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Manual Entry Form */}
          <Card>
            <CardHeader>
              <CardTitle className="text-base">Single Transaction Prediction</CardTitle>
              <CardDescription>Enter transaction details to check fraud probability</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="text-xs font-medium text-gray-600">Transaction Amount (₹)</label>
                  <Input
                    type="number"
                    value={manualForm.transaction_amount}
                    onChange={(e) => setManualForm({ ...manualForm, transaction_amount: Number(e.target.value) })}
                  />
                </div>
                <div>
                  <label className="text-xs font-medium text-gray-600">GST Amount (₹)</label>
                  <Input
                    type="number"
                    value={manualForm.gst_amount}
                    onChange={(e) => setManualForm({ ...manualForm, gst_amount: Number(e.target.value) })}
                  />
                </div>
                <div>
                  <label className="text-xs font-medium text-gray-600">ITC Claimed (₹)</label>
                  <Input
                    type="number"
                    value={manualForm.itc_claimed}
                    onChange={(e) => setManualForm({ ...manualForm, itc_claimed: Number(e.target.value) })}
                  />
                </div>
                <div>
                  <label className="text-xs font-medium text-gray-600">ITC Utilized (₹)</label>
                  <Input
                    type="number"
                    value={manualForm.itc_utilized}
                    onChange={(e) => setManualForm({ ...manualForm, itc_utilized: Number(e.target.value) })}
                  />
                </div>
                <div>
                  <label className="text-xs font-medium text-gray-600">Return Filing Delay (days)</label>
                  <Input
                    type="number"
                    value={manualForm.return_filing_delay}
                    onChange={(e) => setManualForm({ ...manualForm, return_filing_delay: Number(e.target.value) })}
                  />
                </div>
                <div>
                  <label className="text-xs font-medium text-gray-600">Previous Violations</label>
                  <Input
                    type="number"
                    value={manualForm.previous_violations}
                    onChange={(e) => setManualForm({ ...manualForm, previous_violations: Number(e.target.value) })}
                  />
                </div>
                <div>
                  <label className="text-xs font-medium text-gray-600">Annual Turnover (₹)</label>
                  <Input
                    type="number"
                    value={manualForm.annual_turnover}
                    onChange={(e) => setManualForm({ ...manualForm, annual_turnover: Number(e.target.value) })}
                  />
                </div>
                <div>
                  <label className="text-xs font-medium text-gray-600">Transaction Frequency</label>
                  <Input
                    type="number"
                    value={manualForm.transaction_frequency}
                    onChange={(e) => setManualForm({ ...manualForm, transaction_frequency: Number(e.target.value) })}
                  />
                </div>
                <div>
                  <label className="text-xs font-medium text-gray-600">Industry Type</label>
                  <Select value={manualForm.industry_type} onValueChange={(v) => setManualForm({ ...manualForm, industry_type: v })}>
                    <SelectTrigger><SelectValue /></SelectTrigger>
                    <SelectContent>
                      {["Manufacturing", "Trading", "IT Services", "Textiles", "Chemicals", "Food Processing", "Construction", "Pharmaceuticals", "Automobile", "Electronics", "Retail"].map((ind) => (
                        <SelectItem key={ind} value={ind}>{ind}</SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
                <div>
                  <label className="text-xs font-medium text-gray-600">State</label>
                  <Select value={manualForm.state} onValueChange={(v) => setManualForm({ ...manualForm, state: v })}>
                    <SelectTrigger><SelectValue /></SelectTrigger>
                    <SelectContent>
                      {["Maharashtra", "Gujarat", "Karnataka", "Tamil Nadu", "Uttar Pradesh", "Delhi", "Rajasthan", "West Bengal", "Telangana", "Haryana"].map((s) => (
                        <SelectItem key={s} value={s}>{s}</SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
                <div>
                  <label className="text-xs font-medium text-gray-600">Filing History</label>
                  <Select value={manualForm.tax_filing_history} onValueChange={(v) => setManualForm({ ...manualForm, tax_filing_history: v })}>
                    <SelectTrigger><SelectValue /></SelectTrigger>
                    <SelectContent>
                      <SelectItem value="Regular">Regular</SelectItem>
                      <SelectItem value="Delayed">Delayed</SelectItem>
                      <SelectItem value="Missing">Missing</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
              </div>
              <Button className="w-full bg-emerald-600 hover:bg-emerald-700" onClick={handleManualPredict} disabled={manualLoading}>
                {manualLoading ? <Loader2 className="h-4 w-4 mr-2 animate-spin" /> : <Zap className="h-4 w-4 mr-2" />}
                Predict Fraud Probability
              </Button>
            </CardContent>
          </Card>

          {/* Manual Prediction Result */}
          {manualResult && (
            <Card className={manualResult.prediction === 1 ? "border-red-200" : "border-emerald-200"}>
              <CardHeader>
                <CardTitle className="text-base flex items-center gap-2">
                  {manualResult.prediction === 1 ? (
                    <><AlertTriangle className="h-5 w-5 text-red-600" /> Flagged as FRAUDULENT</>
                  ) : (
                    <><CheckCircle2 className="h-5 w-5 text-emerald-600" /> Appears GENUINE</>
                  )}
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="text-center py-4">
                  <p className="text-sm text-gray-500 mb-2">Fraud Probability</p>
                  <p className={`text-5xl font-bold ${manualResult.fraud_probability > 0.5 ? "text-red-600" : "text-emerald-600"}`}>
                    {(manualResult.fraud_probability * 100).toFixed(1)}%
                  </p>
                  <Progress value={manualResult.fraud_probability * 100} className="h-3 mt-3" />
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="p-3 rounded-lg bg-gray-50">
                    <p className="text-xs text-gray-500">Risk Score</p>
                    <p className="text-lg font-bold">{(manualResult.risk_score * 100).toFixed(1)}%</p>
                  </div>
                  <div className="p-3 rounded-lg bg-gray-50">
                    <p className="text-xs text-gray-500">Risk Category</p>
                    <Badge
                      variant="outline"
                      style={{
                        backgroundColor: RISK_COLORS[manualResult.risk_category] + "20",
                        color: RISK_COLORS[manualResult.risk_category],
                        borderColor: RISK_COLORS[manualResult.risk_category],
                        fontSize: "14px",
                        padding: "4px 12px",
                      }}
                    >
                      {manualResult.risk_category}
                    </Badge>
                  </div>
                </div>

                <div className="bg-gray-50 rounded-lg p-4">
                  <h4 className="font-semibold text-sm mb-2">Transaction Summary</h4>
                  <div className="grid grid-cols-2 gap-2 text-xs">
                    <div>Amount: ₹{manualResult.input?.transaction_amount?.toLocaleString()}</div>
                    <div>GST: ₹{manualResult.input?.gst_amount?.toLocaleString()}</div>
                    <div>ITC Claimed: ₹{manualResult.input?.itc_claimed?.toLocaleString()}</div>
                    <div>ITC Ratio: {(manualResult.input?.itc_claimed / (manualResult.input?.gst_amount + 1)).toFixed(2)}</div>
                    <div>Filing Delay: {manualResult.input?.return_filing_delay} days</div>
                    <div>Violations: {manualResult.input?.previous_violations}</div>
                  </div>
                </div>
              </CardContent>
            </Card>
          )}
        </div>
      )}
    </div>
  );
}

// ============================================================
// HOW IT WORKS SECTION
// ============================================================
function HowItWorksSection() {
  const useCases = [
    {
      icon: Target,
      title: "Tax Authorities",
      description: "Identify high-risk taxpayers and suspicious GST claims. Prioritize audits based on ML-predicted fraud scores instead of random sampling.",
      benefits: ["Reduce revenue leakage by 30-50%", "Focus audits on highest-risk cases", "Detect circular trading automatically", "Monitor ITC claims in real-time"],
      color: "text-emerald-600",
      bg: "bg-emerald-50",
    },
    {
      icon: Building2,
      title: "Businesses & CAs",
      description: "Self-audit your GST filings before submission. Check if your transactions might trigger fraud flags and fix compliance issues proactively.",
      benefits: ["Pre-audit before GST filing", "Avoid penalties and notices", "Validate ITC claims", "Ensure filing compliance"],
      color: "text-blue-600",
      bg: "bg-blue-50",
    },
    {
      icon: Lightbulb,
      title: "Policy Makers",
      description: "Analyze systemic fraud patterns across states and industries. Make data-driven policy decisions to close loopholes in the GST framework.",
      benefits: ["Identify systemic vulnerabilities", "State-wise fraud comparison", "Industry risk profiling", "Evidence-based policy reform"],
      color: "text-purple-600",
      bg: "bg-purple-50",
    },
  ];

  const workflow = [
    { step: 1, title: "Upload Data", desc: "Upload your GST transaction CSV or enter a single transaction manually", icon: Upload },
    { step: 2, title: "Feature Engineering", desc: "System computes 21 engineered features including ITC ratio, filing patterns, and transaction anomalies", icon: Zap },
    { step: 3, title: "ML Prediction", desc: "7 trained models (XGBoost, LightGBM, etc.) predict fraud probability with ensemble scoring", icon: Brain },
    { step: 4, title: "Anomaly Detection", desc: "3 algorithms (Isolation Forest, LOF, One-Class SVM) detect unusual patterns invisible to rules", icon: Radar },
    { step: 5, title: "Risk Scoring", desc: "Composite risk score: 60% ML prediction + 25% anomaly detection + 15% rule-based flags", icon: Shield },
    { step: 6, title: "Explainable Results", desc: "SHAP values show exactly WHY each transaction was flagged — no black box decisions", icon: Eye },
  ];

  const fraudTypes = [
    { type: "Inflated ITC", indicator: "ITC Claimed > GST Paid", itcRatio: "> 1.5x", risk: "Critical" },
    { type: "Circular Trading", indicator: "High-frequency round-trip transactions", itcRatio: "N/A", risk: "Critical" },
    { type: "Fake Invoices", indicator: "Large amounts, no actual supply", itcRatio: "> 2.0x", risk: "High" },
    { type: "Shell Companies", indicator: "Low turnover, high ITC claims", itcRatio: "> 3.0x", risk: "High" },
    { type: "Filing Evasion", indicator: "Consistent filing delays or missing returns", itcRatio: "Any", risk: "Medium" },
  ];

  return (
    <div className="space-y-6">
      {/* Who Is This For */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {useCases.map((uc) => (
          <Card key={uc.title} className="hover:shadow-lg transition-shadow">
            <CardHeader>
              <CardTitle className="text-base flex items-center gap-2">
                <div className={`p-2 rounded-lg ${uc.bg}`}>
                  <uc.icon className={`h-5 w-5 ${uc.color}`} />
                </div>
                {uc.title}
              </CardTitle>
              <CardDescription>{uc.description}</CardDescription>
            </CardHeader>
            <CardContent>
              <ul className="space-y-2">
                {uc.benefits.map((b) => (
                  <li key={b} className="flex items-center gap-2 text-sm">
                    <CheckCircle2 className="h-4 w-4 text-emerald-500 shrink-0" />
                    <span>{b}</span>
                  </li>
                ))}
              </ul>
            </CardContent>
          </Card>
        ))}
      </div>

      {/* How The System Works */}
      <Card>
        <CardHeader>
          <CardTitle className="text-base">How The System Works</CardTitle>
          <CardDescription>Step-by-step fraud detection pipeline</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {workflow.map((wf) => (
              <div key={wf.step} className="flex gap-3 p-4 rounded-lg bg-gray-50 border">
                <div className="flex flex-col items-center">
                  <div className="w-8 h-8 rounded-full bg-emerald-600 text-white flex items-center justify-center font-bold text-sm">
                    {wf.step}
                  </div>
                  {wf.step < 6 && <div className="w-0.5 h-full bg-emerald-200 mt-1" />}
                </div>
                <div className="flex-1">
                  <div className="flex items-center gap-2 mb-1">
                    <wf.icon className="h-4 w-4 text-emerald-600" />
                    <h4 className="font-semibold text-sm">{wf.title}</h4>
                  </div>
                  <p className="text-xs text-gray-600">{wf.desc}</p>
                </div>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>

      {/* Fraud Types Detected */}
      <Card>
        <CardHeader>
          <CardTitle className="text-base">Fraud Types Detected</CardTitle>
          <CardDescription>Common GST evasion patterns the system identifies</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Fraud Type</TableHead>
                  <TableHead>Key Indicator</TableHead>
                  <TableHead>ITC Ratio Flag</TableHead>
                  <TableHead>Risk Level</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {fraudTypes.map((ft) => (
                  <TableRow key={ft.type}>
                    <TableCell className="font-medium">{ft.type}</TableCell>
                    <TableCell className="text-sm text-gray-600">{ft.indicator}</TableCell>
                    <TableCell className="font-mono text-sm">{ft.itcRatio}</TableCell>
                    <TableCell>
                      <Badge
                        variant="outline"
                        style={{
                          backgroundColor: RISK_COLORS[ft.risk] + "20",
                          color: RISK_COLORS[ft.risk],
                          borderColor: RISK_COLORS[ft.risk],
                        }}
                      >
                        {ft.risk}
                      </Badge>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </CardContent>
      </Card>

      {/* Quick Start Guide */}
      <Card>
        <CardHeader>
          <CardTitle className="text-base">Quick Start Guide</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="p-4 rounded-lg border-2 border-emerald-200 bg-emerald-50">
              <h4 className="font-semibold flex items-center gap-2 mb-2">
                <FileSpreadsheet className="h-5 w-5 text-emerald-600" />
                Option A: Upload CSV
              </h4>
              <ol className="space-y-2 text-sm text-gray-700">
                <li className="flex gap-2"><span className="font-bold text-emerald-600">1.</span> Go to "Upload & Predict" tab</li>
                <li className="flex gap-2"><span className="font-bold text-emerald-600">2.</span> Download the CSV template</li>
                <li className="flex gap-2"><span className="font-bold text-emerald-600">3.</span> Fill in your transaction data</li>
                <li className="flex gap-2"><span className="font-bold text-emerald-600">4.</span> Upload the CSV file</li>
                <li className="flex gap-2"><span className="font-bold text-emerald-600">5.</span> View batch prediction results</li>
              </ol>
            </div>
            <div className="p-4 rounded-lg border-2 border-blue-200 bg-blue-50">
              <h4 className="font-semibold flex items-center gap-2 mb-2">
                <Target className="h-5 w-5 text-blue-600" />
                Option B: Manual Entry
              </h4>
              <ol className="space-y-2 text-sm text-gray-700">
                <li className="flex gap-2"><span className="font-bold text-blue-600">1.</span> Go to "Upload & Predict" tab</li>
                <li className="flex gap-2"><span className="font-bold text-blue-600">2.</span> Click "Manual Entry"</li>
                <li className="flex gap-2"><span className="font-bold text-blue-600">3.</span> Enter transaction details</li>
                <li className="flex gap-2"><span className="font-bold text-blue-600">4.</span> Click "Predict Fraud Probability"</li>
                <li className="flex gap-2"><span className="font-bold text-blue-600">5.</span> View instant prediction result</li>
              </ol>
            </div>
          </div>

          <div className="p-4 rounded-lg bg-amber-50 border border-amber-200">
            <h4 className="font-semibold text-amber-800 flex items-center gap-2 mb-1">
              <Lightbulb className="h-5 w-5" />
              Pro Tip
            </h4>
            <p className="text-sm text-amber-700">
              Try entering a transaction with high ITC claimed (e.g., ₹250,000) relative to GST amount (₹9,000), 
              filing delay of 30+ days, and 3+ previous violations to see how the system flags suspicious activity. 
              The fraud probability will jump significantly!
            </p>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
