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
git reset --hard origin/main

echo.
echo ========================================
echo 拉取完成！当前最新提交：
git log -1 --oneline
echo ========================================
pause