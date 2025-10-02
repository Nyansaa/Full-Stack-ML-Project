#!/usr/bin/env python3
"""
🛠️ ML Project Setup Script

This script sets up the complete ML project environment with all dependencies
and configurations for immediate use.
"""

import os
import sys
import subprocess
import platform
from pathlib import Path


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔧 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def create_directories():
    """Create necessary project directories."""
    directories = [
        "data", "models", "plots", "results", "logs", 
        "notebooks", "src", "tests", "api", "scripts"
    ]
    
    print("📁 Creating project directories...")
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"   Created: {directory}/")
    
    print("✅ All directories created successfully")


def install_dependencies():
    """Install Python dependencies."""
    print("📦 Installing Python dependencies...")
    
    # Check if virtual environment exists
    venv_path = Path("venv")
    if not venv_path.exists():
        print("🔧 Creating virtual environment...")
        if not run_command(f"{sys.executable} -m venv venv", "Creating virtual environment"):
            return False
    
    # Determine activation script based on OS
    if platform.system() == "Windows":
        activate_script = "venv\\Scripts\\activate"
        pip_command = "venv\\Scripts\\pip"
    else:
        activate_script = "venv/bin/activate"
        pip_command = "venv/bin/pip"
    
    # Install dependencies
    if not run_command(f"{pip_command} install --upgrade pip", "Upgrading pip"):
        return False
    
    if not run_command(f"{pip_command} install -r requirements.txt", "Installing project dependencies"):
        return False
    
    return True


def setup_git():
    """Initialize Git repository if not already initialized."""
    if not Path(".git").exists():
        print("🔧 Initializing Git repository...")
        commands = [
            "git init",
            "git add .",
            "git commit -m 'Initial commit: ML Project setup'"
        ]
        
        for command in commands:
            if not run_command(command, f"Running: {command}"):
                return False
    
    else:
        print("✅ Git repository already initialized")
    
    return True


def create_startup_scripts():
    """Create platform-specific startup scripts."""
    print("📝 Creating startup scripts...")
    
    # Windows batch file
    windows_script = """@echo off
echo 🚀 Starting ML Project...
echo.

REM Activate virtual environment
call venv\\Scripts\\activate

REM Install dependencies if needed
if not exist venv\\Scripts\\pip (
    echo Installing dependencies...
    python -m pip install --upgrade pip
    pip install -r requirements.txt
)

echo.
echo 📊 Starting Streamlit Dashboard...
echo Dashboard will be available at: http://localhost:8501
echo.
echo 🚀 Starting FastAPI Server...
echo API will be available at: http://localhost:8000
echo API Documentation at: http://localhost:8000/docs
echo.

REM Start services
start "ML Dashboard" cmd /k "streamlit run app.py --server.port=8501 --server.address=0.0.0.0"
timeout /t 3 /nobreak >nul
start "ML API" cmd /k "python api/main.py"

echo.
echo ✅ ML Project started successfully!
echo Press any key to exit...
pause >nul
"""
    
    with open("start_project.bat", "w") as f:
        f.write(windows_script)
    
    # Unix shell script
    unix_script = """#!/bin/bash
echo "🚀 Starting ML Project..."
echo

# Activate virtual environment
source venv/bin/activate

# Install dependencies if needed
if [ ! -f "venv/bin/pip" ]; then
    echo "Installing dependencies..."
    python -m pip install --upgrade pip
    pip install -r requirements.txt
fi

echo
echo "📊 Starting Streamlit Dashboard..."
echo "Dashboard will be available at: http://localhost:8501"
echo
echo "🚀 Starting FastAPI Server..."
echo "API will be available at: http://localhost:8000"
echo "API Documentation at: http://localhost:8000/docs"
echo

# Start services in background
streamlit run app.py --server.port=8501 --server.address=0.0.0.0 &
sleep 3
python api/main.py &

echo
echo "✅ ML Project started successfully!"
echo "Press Ctrl+C to stop all services"

# Wait for user to stop
wait
"""
    
    with open("start_project.sh", "w") as f:
        f.write(unix_script)
    
    # Make shell script executable
    if platform.system() != "Windows":
        os.chmod("start_project.sh", 0o755)
    
    print("✅ Startup scripts created")


def run_initial_tests():
    """Run initial tests to verify setup."""
    print("🧪 Running initial tests...")
    
    if platform.system() == "Windows":
        python_cmd = "venv\\Scripts\\python"
    else:
        python_cmd = "venv/bin/python"
    
    if run_command(f"{python_cmd} tests/test_model.py", "Running unit tests"):
        print("✅ All tests passed!")
        return True
    else:
        print("❌ Some tests failed")
        return False


def print_success_message():
    """Print success message with instructions."""
    print("\n" + "="*60)
    print("🎉 ML Project Setup Completed Successfully!")
    print("="*60)
    print()
    print("📋 What's been set up:")
    print("   ✅ Project directories created")
    print("   ✅ Virtual environment created")
    print("   ✅ Dependencies installed")
    print("   ✅ Git repository initialized")
    print("   ✅ Startup scripts created")
    print("   ✅ Initial tests passed")
    print()
    print("🚀 How to start the project:")
    if platform.system() == "Windows":
        print("   Run: start_project.bat")
    else:
        print("   Run: ./start_project.sh")
    print()
    print("📚 Available features:")
    print("   🌐 Interactive Dashboard (Streamlit)")
    print("   🚀 REST API (FastAPI)")
    print("   🤖 Model Training & Prediction")
    print("   🔍 Model Explainability (SHAP)")
    print("   🎯 Hyperparameter Optimization (Optuna)")
    print("   🐳 Docker Support")
    print("   🔄 CI/CD Pipeline (GitHub Actions)")
    print()
    print("📖 Documentation:")
    print("   📄 README.md - Complete project documentation")
    print("   🌐 http://localhost:8000/docs - API documentation")
    print("   📊 http://localhost:8501 - Interactive dashboard")
    print()
    print("🔧 Development commands:")
    if platform.system() == "Windows":
        print("   venv\\Scripts\\python src/train_model.py")
        print("   venv\\Scripts\\python src/predict.py")
    else:
        print("   venv/bin/python src/train_model.py")
        print("   venv/bin/python src/predict.py")
    print()
    print("Happy Machine Learning! 🎉")


def main():
    """Main setup function."""
    print("🛠️ ML Project Setup Script")
    print("="*40)
    print()
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        sys.exit(1)
    
    print(f"✅ Python {sys.version.split()[0]} detected")
    print()
    
    # Setup steps
    steps = [
        ("Creating directories", create_directories),
        ("Installing dependencies", install_dependencies),
        ("Setting up Git", setup_git),
        ("Creating startup scripts", create_startup_scripts),
        ("Running initial tests", run_initial_tests)
    ]
    
    for step_name, step_function in steps:
        print(f"\n🔄 {step_name}...")
        if not step_function():
            print(f"\n❌ Setup failed at step: {step_name}")
            sys.exit(1)
    
    print_success_message()


if __name__ == "__main__":
    main()
