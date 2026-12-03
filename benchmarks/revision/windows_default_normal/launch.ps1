# Launch the Windows default-threads, Normal-priority round detached through WMI (session 0).
# Set BENCH_ROOT to the bench folder (yolov8n.onnx, images, image_ids_500.json, src, pydist).
$ErrorActionPreference = "Stop"
$cmd = 'cmd.exe /c ""' + $env:BENCH_ROOT + '\pydist\tools\python.exe" "' + $env:BENCH_ROOT + '\windows_default_normal\phase11_win_driver.py" --seed 20261202w --warmup 20 --timed 1000 --thr-a 10 --window-s 10 --max-wait-s 300 --deadline-s 21600 --priority normal --threads 0,1,2,3,4,5,6,7,8 --bench-root "' + $env:BENCH_ROOT + '" --out "' + $env:BENCH_ROOT + '\windows_default_normal\results\phase11_results.json" > "' + $env:BENCH_ROOT + '\windows_default_normal\results\driver_stdout.txt" 2>&1"'
Write-Output ("CMDLINE=" + $cmd)
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = ($env:BENCH_ROOT + "\windows_default_normal") }
Write-Output ("NOW=" + (Get-Date -Format "yyyy-MM-dd HH:mm:ss zzz"))
Write-Output ("ReturnValue=" + $r.ReturnValue)
Write-Output ("ProcessId=" + $r.ProcessId)
