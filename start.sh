#!/bin/bash
# ============================================================
# GST Tax Evasion Detection System - Startup Script
# ============================================================

echo "============================================================"
echo "  GST Tax Evasion Detection & Economic Anomaly Prediction"
echo "  Startup Script"
echo "============================================================"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed. Please install Python 3.9+"
    exit 1
fi

# Check Node.js
if ! command -v node &> /dev/null; then
    echo "ERROR: Node.js is not installed. Please install Node.js 18+"
    exit 1
fi

# Check if running from project root
if [ ! -f "package.json" ]; then
    echo "ERROR: Please run this script from the project root directory"
    exit 1
fi

# Step 1: Install ML service dependencies
echo ""
echo "[1/4] Installing ML service Python dependencies..."
echo "----------------------------------------------"
cd mini-services/ml-service
pip3 install -r requirements.txt 2>&1 | tail -5
cd ../..
echo "Done!"

# Step 2: Install Next.js dependencies
echo ""
echo "[2/4] Installing Next.js dependencies..."
echo "----------------------------------------------"
npm install 2>&1 | tail -5
echo "Done!"

# Step 3: Start ML service
echo ""
echo "[3/4] Starting ML service on port 3030..."
echo "----------------------------------------------"
cd mini-services/ml-service
python3 index.py > /tmp/ml-service.log 2>&1 &
ML_PID=$!
cd ../..
echo "ML service starting (PID: $ML_PID)..."
echo "  - Initializing models (this takes ~2 minutes)..."

# Wait for ML service to be ready
MAX_WAIT=180
WAITED=0
while ! curl -s http://localhost:3030/api/health > /dev/null 2>&1; do
    sleep 5
    WAITED=$((WAITED + 5))
    if [ $WAITED -ge $MAX_WAIT ]; then
        echo "  WARNING: ML service taking too long. Starting Next.js anyway..."
        echo "  The ML service may still be initializing. Check /tmp/ml-service.log"
        break
    fi
    echo "  - Waiting for ML service... ($WAITED/$MAX_WAIT seconds)"
done

if curl -s http://localhost:3030/api/health > /dev/null 2>&1; then
    echo "  ML service is ready!"
fi

# Step 4: Start Next.js
echo ""
echo "[4/4] Starting Next.js dashboard on port 3000..."
echo "----------------------------------------------"
npm run dev &
NEXT_PID=$!
echo "Next.js starting (PID: $NEXT_PID)..."

echo ""
echo "============================================================"
echo "  SYSTEM READY!"
echo "============================================================"
echo ""
echo "  Dashboard:  http://localhost:3000"
echo "  ML Service: http://localhost:3030"
echo "  ML Health:  http://localhost:3030/api/health"
echo ""
echo "  To stop all services:"
echo "    kill $ML_PID $NEXT_PID"
echo ""
