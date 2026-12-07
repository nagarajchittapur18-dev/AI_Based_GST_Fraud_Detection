# 🚨 GST Fraud Detection using Machine Learning

> An AI-powered GST Fraud Detection Dashboard that leverages Machine Learning to identify suspicious GST transactions, assess taxpayer risk, visualize fraud trends, and assist authorities in preventing tax evasion.

![License](https://img.shields.io/badge/License-MIT-green)
![Next.js](https://img.shields.io/badge/Next.js-16-black)
![TypeScript](https://img.shields.io/badge/TypeScript-5-blue)
![React](https://img.shields.io/badge/React-19-61DAFB)
![TailwindCSS](https://img.shields.io/badge/TailwindCSS-4-38BDF8)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Enabled-success)

---

# 📖 Overview

GST fraud causes significant revenue losses through fake invoices, false Input Tax Credit (ITC) claims, shell companies, and fraudulent tax filings.

This project provides an intelligent dashboard that combines **Machine Learning** and **interactive analytics** to detect suspicious GST transactions and classify taxpayers based on fraud risk.

The application offers real-time visualizations, fraud insights, anomaly detection, and model performance comparisons.

---

# ✨ Features

## 📊 Interactive Dashboard

- Overall GST transaction statistics
- Fraud percentage
- Fraud amount analysis
- High-risk taxpayer count
- Industry-wise analysis
- State-wise fraud distribution
- Monthly fraud trends

---

## 🤖 Machine Learning

Supports multiple ML algorithms including

- Random Forest
- Decision Tree
- Logistic Regression
- Support Vector Machine (SVM)

Provides

- Fraud prediction
- Probability score
- Risk categorization
- Model comparison
- ROC-AUC evaluation

---

## ⚠️ Risk Assessment

Each taxpayer is assigned

- Fraud Probability
- Risk Score
- Risk Category
  - Critical
  - High
  - Medium
  - Low

Additional indicators include

- Previous violations
- Return filing delay
- ITC claimed
- Transaction amount

---

## 📈 Data Visualization

Interactive charts built using **Recharts**

- Bar Charts
- Pie Charts
- Area Charts
- Radar Charts
- Scatter Charts
- Line Charts

---

## 🔍 Fraud Analytics

- Fraud trends over time
- Industry analysis
- State analysis
- Transaction analysis
- Class distribution
- Anomaly detection

---

# 🏗️ Tech Stack

### Frontend

- Next.js 16
- React 19
- TypeScript
- Tailwind CSS 4
- shadcn/ui
- Lucide Icons

### Backend

- Next.js API
- Prisma ORM

### Database

- PostgreSQL / MySQL (via Prisma)

### Machine Learning

- Random Forest
- Decision Tree
- Logistic Regression
- Support Vector Machine

### Visualization

- Recharts

---

# 📂 Project Structure

```
GST_Fraud_Detection/

├── src/
│   ├── app/
│   ├── components/
│   │     ├── dashboard/
│   │     └── ui/
│   ├── lib/
│   └── utils/
│
├── prisma/
├── public/
├── package.json
├── tsconfig.json
├── README.md
└── ...
```

---

# 🚀 Installation

## Clone Repository

```bash
git clone https://github.com/nagarajchittapur18-dev/AI_Based_GST_Fraud_Detection.git
```

## Enter Project

```bash
cd AI_Based_GST_Fraud_Detection
```

## Requirements

- Node.js 20.9 or later
- Python 3.10 or later

## Install Dependencies

```bash
npm install
```

Create and activate a Python virtual environment, then install the ML service dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r mini-services\ml-service\requirements.txt
```

## Run the Application

Start the ML API first from the project root:

```powershell
python mini-services\ml-service\index.py
```

Wait for the service to finish initializing and listen on port 3030. In a second terminal, start the Next.js dashboard:

```powershell
npm run dev
```

Open `http://localhost:3000`. The ML health endpoint is `http://localhost:3030/api/health`.

If the ML service is unavailable, the dashboard can display cached data; live model training details and ML predictions require the service on port 3030.

---

# 🗄 Database Setup

Generate Prisma Client

```bash
npm run db:generate
```

Push Schema

```bash
npm run db:push
```

Run Migration

```bash
npm run db:migrate
```

Reset Database

```bash
npm run db:reset
```

---

# 🧠 Machine Learning Workflow

```
GST Dataset
      │
      ▼
Data Cleaning
      │
      ▼
Feature Engineering
      │
      ▼
Train/Test Split
      │
      ▼
Model Training
      │
      ▼
Fraud Prediction
      │
      ▼
Risk Scoring
      │
      ▼
Dashboard Visualization
```

---

# 📊 Dashboard Modules

✅ Overview

- Total Transactions
- Fraud Count
- Fraud Rate
- Fraud Amount

---

✅ Model Performance

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

---

✅ Fraud Trends

- Monthly analysis
- Transaction growth
- Fraud growth

---

✅ Industry Analytics

- Industry fraud rate
- Average transaction
- ITC ratio

---

✅ State Analytics

- State-wise fraud
- High-risk regions
- Transaction volume

---

✅ High Risk Taxpayers

- GSTIN
- Risk Score
- Fraud Probability
- Previous Violations
- Filing Delay

---

# 📈 Model Evaluation

Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix

---

# 📸 Screenshots

Add screenshots here.

```
screenshots/

dashboard.png

analytics.png

risk-analysis.png

model-performance.png
```

---

# 🔮 Future Enhancements

- Real-time GST monitoring
- AI Explainability (SHAP/LIME)
- Deep Learning models
- Graph Neural Networks for fraud rings
- Email Alerts
- PDF Report Generation
- Live Government API integration
- Role-based Authentication
- Audit Logs

---

# 🤝 Contributing

Contributions are welcome.

1. Fork the repository

2. Create your feature branch

```bash
git checkout -b feature-name
```

3. Commit changes

```bash
git commit -m "Added new feature"
```

4. Push branch

```bash
git push origin feature-name
```

5. Open a Pull Request

---

# 📄 License

This project is licensed under the MIT License.

---

# 👨‍💻 Author

**Niranjan G K**

GitHub

https://github.com/niranjan-00

---

# ⭐ Show Your Support

If you found this project useful,

⭐ Star this repository

🍴 Fork it

🐛 Report issues

💡 Suggest improvements

---

## 🚀 Building Intelligent Tax Systems with AI & Machine Learning
