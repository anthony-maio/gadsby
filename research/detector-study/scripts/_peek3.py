import subprocess
print(subprocess.run("cat /content/step3/out/progress.log; tail -c 1500 /content/step3/out/run.log | tr '\\r' '\\n' | grep -v '^$' | tail -8; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader", shell=True, capture_output=True, text=True).stdout)
