import subprocess
print(subprocess.run("ls /content/strict/out; tail -c 400 /content/strict/out/run.log | tr '\\r' '\\n' | tail -3; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout)
