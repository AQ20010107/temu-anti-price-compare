@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8

echo.
echo  ============================================
echo    Temu 九宫格防比价 — 一键自动切图
echo  ============================================
echo.
echo  模式: V1.0 (九宫格切割 + 重组)
echo  输入: .\input_images
echo  输出: .\output_images
echo.

REM 检查 Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo  [错误] 未找到 Python，请先安装 Python 3.10+
    echo  下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)

REM 检查输入目录
if not exist ".\input_images" (
    mkdir ".\input_images"
    echo  [提示] 已创建 input_images 目录
    echo  请将待处理图片放入 input_images 目录后重新运行。
    echo.
    pause
    exit /b 0
)

REM 检查是否有图片
dir /b ".\input_images\*.jpg" ".\input_images\*.png" ".\input_images\*.jpeg" ".\input_images\*.webp" >nul 2>&1
if %errorlevel% neq 0 (
    echo  [提示] input_images 目录为空
    echo  请放入待处理图片 (支持 jpg / png / jpeg / webp) 后重新运行。
    echo.
    pause
    exit /b 0
)

REM 激活虚拟环境 (如果存在)
if exist ".\venv\Scripts\activate.bat" (
    call .\venv\Scripts\activate.bat
    echo  [环境] 已激活虚拟环境
)

echo  [开始] 正在处理图片...
echo.

pushd "%~dp0"
python batch_process.py -i ./input_images -o ./output_images

echo.
echo  ============================================
echo    处理完成！输出文件在 .\output_images
echo  ============================================
echo.
pause
