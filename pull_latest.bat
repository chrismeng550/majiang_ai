@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================
echo 正在拉取最新代码...
echo ========================================

if not exist ".git" (
    echo 当前不是 git 仓库，正在初始化...
    git init
    git remote add origin https://github.com/chrismeng550/majiang_ai.git
)

git fetch origin
git merge --ff-only origin/main
if errorlevel 1 (
    echo [提示] 本地有未推送提交或与远端分叉，快进失败；改为重置到 origin/main（本地未推送提交会丢，可用 git reflog 找回）
    git reset --hard origin/main
)

echo.
echo ========================================
echo 拉取完成！当前最新提交：
git log -1 --oneline
echo ========================================
pause