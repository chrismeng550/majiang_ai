@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================
echo 准备推送代码到 GitHub
echo ========================================

:: 检查是否是 git 仓库
if not exist ".git" (
    echo [错误] 当前目录不是 git 仓库！
    echo 请先执行拉取脚本初始化，或手动 git init
    pause
    exit /b 1
)

:: 显示当前状态
echo.
echo 当前改动状态：
git status --short
echo.

:: 检查是否有改动
git status --porcelain > temp_status.txt
for %%A in (temp_status.txt) do set size=%%~zA
del temp_status.txt

if %size% equ 0 (
    echo 没有检测到任何改动，无需推送。
    pause
    exit /b 0
)

:: 添加所有改动
echo 正在添加文件...
git add .

:: 输入提交信息
set /p commit_msg=请输入提交说明（直接回车使用默认说明）: 

if "%commit_msg%"=="" (
    set commit_msg=update: 日常更新
)

echo.
echo 正在提交: %commit_msg%
git commit -m "%commit_msg%"

if errorlevel 1 (
    echo 提交失败，可能没有实际改动。
    pause
    exit /b 1
)

:: 推送
echo.
echo 正在推送到 origin/main ...
:: 显式绕过本机代理（全局 http.proxy=127.0.0.1:7890 没开时会连不上 GitHub）
git -c http.proxy= -c https.proxy= push -u origin main
if errorlevel 1 (
    echo 直连推送失败，尝试按原配置推送...
    git push -u origin main
)

if errorlevel 1 (
    echo.
    echo [推送失败] 可能原因：
    echo 1. 网络问题
    echo 2. 没有推送权限（需要先配置 GitHub 账号）
    echo 3. 远程有新提交，需要先 pull
    echo.
    echo 建议先执行 pull_latest.bat 再重试推送
) else (
    echo.
    echo ========================================
    echo 推送成功！
    echo ========================================
    git log -1 --oneline
)

echo.
pause