#!/bin/bash

# 🚀 ML Project - Complete Pipeline Runner
# This script runs the entire ML pipeline with all features

set -e  # Exit on any error

echo "🚀 Starting ML Project Complete Pipeline"
echo "========================================"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Python is installed
if ! command -v python &> /dev/null; then
    print_error "Python is not installed or not in PATH"
    exit 1
fi

# Check if pip is installed
if ! command -v pip &> /dev/null; then
    print_error "pip is not installed or not in PATH"
    exit 1
fi

print_status "Installing dependencies..."
pip install -r requirements.txt

print_status "Creating necessary directories..."
mkdir -p data models plots results logs

print_status "Running unit tests..."
python tests/test_model.py
print_success "All tests passed!"

print_status "Training model with hyperparameter optimization..."
python src/train_model.py

print_status "Running model explainability analysis..."
python src/model_explainability.py

print_status "Starting Streamlit dashboard..."
echo "Dashboard will be available at: http://localhost:8501"
echo "Press Ctrl+C to stop the dashboard and continue with API..."

# Start dashboard in background
streamlit run app.py --server.port=8501 --server.address=0.0.0.0 &
DASHBOARD_PID=$!

# Wait a bit for dashboard to start
sleep 5

print_status "Starting FastAPI server..."
echo "API will be available at: http://localhost:8000"
echo "API documentation at: http://localhost:8000/docs"

# Start API in background
python api/main.py &
API_PID=$!

# Wait a bit for API to start
sleep 5

print_success "🎉 ML Project is now running!"
echo ""
echo "📊 Dashboard: http://localhost:8501"
echo "🚀 API: http://localhost:8000"
echo "📖 API Docs: http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop all services"

# Function to cleanup on exit
cleanup() {
    print_status "Stopping services..."
    kill $DASHBOARD_PID 2>/dev/null || true
    kill $API_PID 2>/dev/null || true
    print_success "All services stopped!"
    exit 0
}

# Set trap to cleanup on script exit
trap cleanup SIGINT SIGTERM

# Wait for user to stop
wait
