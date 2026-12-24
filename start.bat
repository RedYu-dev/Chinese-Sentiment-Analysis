@echo off
setlocal enabledelayedexpansion
title 中文情感分类系统 - 启动器
cd /d "%~dp0"

echo ============================================================
echo            中文文本情感分类系统  一键启动
echo ============================================================
echo.

rem ---- 1. 检查虚拟环境 ----
if not exist "venv\Scripts\python.exe" (
    echo [错误] 未找到虚拟环境 venv\Scripts\python.exe
    echo        请先按 README.md 的「环境准备」一节创建环境。
    echo.
    pause
    exit /b 1
)

rem ---- 2. 检查是否已在运行 ----
netstat -ano | findstr ":8501" | findstr "LISTENING" >nul
if not errorlevel 1 (
    echo [提示] 系统已在运行，直接打开浏览器...
    start "" http://localhost:8501
    ping -n 3 127.0.0.1 >nul
    exit /b 0
)

rem ---- 3. 启动服务（独立窗口，关闭该窗口即停止服务）----
echo [信息] 正在启动服务，请稍候...
start "情感分类服务 - 关闭此窗口即停止" /D "%~dp0" venv\Scripts\python.exe -m streamlit run app\main.py

rem ---- 4. 等待端口就绪后打开浏览器 ----
set /a try=0
:wait
ping -n 3 127.0.0.1 >nul
netstat -ano | findstr ":8501" | findstr "LISTENING" >nul
if not errorlevel 1 goto ready
set /a try+=1
if !try! lss 15 goto wait
echo [警告] 服务启动较慢，请手动在浏览器打开 http://localhost:8501
pause
exit /b 1

:ready
echo [完成] 正在打开浏览器: http://localhost:8501
start "" http://localhost:8501
echo.
echo 提示：如需停止系统，请关闭「情感分类服务」窗口。
ping -n 4 127.0.0.1 >nul
exit /b 0
