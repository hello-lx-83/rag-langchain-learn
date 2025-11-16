@echo off
chcp 65001 >nul
title RAG系统快速启动

echo.
echo ========================================
echo RAG系统快速启动脚本
echo ========================================
echo.

:: 检查Python是否安装
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo 错误: 未检测到Python，请先安装Python
    pause
    exit /b 1
)

:: 检查是否在虚拟环境中
if not defined VIRTUAL_ENV (
    echo 警告: 未检测到虚拟环境，建议使用虚拟环境
    echo.
)

:: 检查依赖是否安装
echo 检查依赖...
python -c "import langchain" >nul 2>&1
if %errorlevel% neq 0 (
    echo 错误: 缺少依赖，请运行以下命令安装:
    echo pip install -r requirements.txt
    pause
    exit /b 1
)

echo 依赖检查完成
echo.

:: 显示菜单
:menu
echo 请选择操作:
echo 1. 快速开始(使用示例文档)
echo 2. 使用指定文件
echo 3. 使用指定目录
echo 4. 执行单个查询
echo 5. 显示系统信息
echo 6. 运行演示程序
echo 7. 运行测试
echo 8. 退出
echo.
set /p choice=请输入选择(1-8): 

if "%choice%"=="1" (
    echo.
    echo 正在启动RAG系统(使用示例文档)...
    python run.py quick
    goto menu
)
if "%choice%"=="2" (
    echo.
    set /p filepath=请输入文件路径: 
    echo 正在启动RAG系统(使用文件: %filepath%)...
    python run.py file "%filepath%"
    goto menu
)
if "%choice%"=="3" (
    echo.
    set /p dirpath=请输入目录路径: 
    echo 正在启动RAG系统(使用目录: %dirpath%)...
    python run.py dir "%dirpath%"
    goto menu
)
if "%choice%"=="4" (
    echo.
    set /p question=请输入查询问题: 
    echo 正在执行查询...
    python run.py query "%question%" --sample
    pause
    goto menu
)
if "%choice%"=="5" (
    echo.
    echo 正在获取系统信息...
    python run.py info
    pause
    goto menu
)
if "%choice%"=="6" (
    echo.
    echo 正在启动演示程序...
    python demo.py
    goto menu
)
if "%choice%"=="7" (
    echo.
    echo 正在运行测试...
    python -m pytest tests/ -v
    pause
    goto menu
)
if "%choice%"=="8" (
    echo 退出程序
    exit /b 0
)

echo 无效选择，请重新输入
goto menu