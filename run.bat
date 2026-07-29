@echo off
chcp 65001 >nul
echo ============================================================
echo   扑克牌图像识别 - 一键运行脚本
echo ============================================================
echo.

:: 检查 Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] 未找到 Python，请先安装 Python 3.8+
    pause
    exit /b 1
)

:: 检查 PaddlePaddle
python -c "import paddle" >nul 2>&1
if errorlevel 1 (
    echo [INFO] 正在安装 PaddlePaddle...
    pip install paddlepaddle-gpu
    if errorlevel 1 (
        echo [WARN] GPU 版安装失败，尝试安装 CPU 版...
        pip install paddlepaddle
    )
)

:: 检查依赖
echo [INFO] 检查依赖...
pip install opencv-python numpy pyyaml -q

echo.
echo [步骤 1/3] 准备数据集文件...
python tools\prepare_dataset.py
if errorlevel 1 (
    echo [ERROR] 数据集准备失败！
    pause
    exit /b 1
)

echo.
echo [步骤 2/3] 开始训练...
python tools\train.py
if errorlevel 1 (
    echo [ERROR] 训练失败！
    pause
    exit /b 1
)

echo.
echo [步骤 3/3] 推理测试集...
python tools\predict.py
if errorlevel 1 (
    echo [ERROR] 推理失败！
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   全部完成！结果文件在 result/ 目录下
echo ============================================================
pause
