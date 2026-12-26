$py = "D:\AI-Projects\mahjong_ai_v1\.venv\Scripts\python.exe"
$script = "D:\AI-Projects\mahjong_ai_v1\outputs\handoff_1226\ML_r11\scripts\e2e_abba_r11.py"
$outlog = "D:\AI-Projects\mahjong_ai_v1\outputs\handoff_1226\ML_r11\abba11_stdout.log"
$errlog = "D:\AI-Projects\mahjong_ai_v1\outputs\handoff_1226\ML_r11\abba11_stderr.log"
$p = Start-Process -FilePath $py -ArgumentList @("-X","utf8","-u",$script) -WorkingDirectory "D:\AI-Projects\mahjong_ai_v1" -RedirectStandardOutput $outlog -RedirectStandardError $errlog -WindowStyle Hidden -PassThru
Write-Output ("ABBA_PID=" + $p.Id + " start=" + (Get-Date -Format 'HH:mm:ss'))
