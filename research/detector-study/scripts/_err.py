import subprocess
print(subprocess.run("grep -n -B2 -A25 'Traceback' /content/step2/out/run.log | tail -60", shell=True, capture_output=True, text=True).stdout)
