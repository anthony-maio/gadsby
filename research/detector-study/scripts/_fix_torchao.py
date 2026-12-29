import subprocess
print(subprocess.run("pip uninstall -y torchao 2>&1 | tail -2; python -c 'import peft, trl; print(\"peft\", peft.__version__, \"trl\", trl.__version__)'", shell=True, capture_output=True, text=True))
