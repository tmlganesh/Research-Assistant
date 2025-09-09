@echo off
REM Quick start script for RAG application (Windows)

echo 🚀 Starting RAG Application...

REM Check if Docker is running
docker info >nul 2>&1
if errorlevel 1 (
    echo ❌ Docker is not running. Please start Docker and try again.
    exit /b 1
)

REM Check if .env file exists
if not exist .env (
    echo ❌ .env file not found. Please create it with your API keys.
    exit /b 1
)

echo 📋 Checking environment variables...
findstr "your-" .env >nul 2>&1
if not errorlevel 1 (
    echo ⚠️  Warning: Please update placeholder values in .env file
)

echo 🐳 Building and starting containers...
docker-compose up --build -d

echo ⏳ Waiting for services to start...
timeout /t 10 /nobreak >nul

REM Check if services are running
docker-compose ps | findstr "Up" >nul 2>&1
if not errorlevel 1 (
    echo ✅ Services started successfully!
    echo.
    echo 🌐 Access your application:
    echo    Frontend: http://localhost:8501
    echo    Backend API: http://localhost:8000
    echo    API Docs: http://localhost:8000/docs
    echo.
    echo 📊 View logs:
    echo    docker-compose logs -f
    echo.
    echo 🛑 Stop services:
    echo    docker-compose down
) else (
    echo ❌ Failed to start services. Check logs:
    echo    docker-compose logs
)

pause
