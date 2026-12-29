import subprocess
code = '''
import trl, dataclasses, inspect
from trl import DPOConfig, DPOTrainer
print("trl", trl.__version__)
names = {f.name for f in dataclasses.fields(DPOConfig)}
for k in ["warmup_ratio","warmup_steps","beta","max_length","max_prompt_length","gradient_checkpointing","bf16","lr_scheduler_type","report_to","save_strategy","logging_steps","precompute_ref_log_probs","loss_type"]:
    print(k, k in names)
print(inspect.signature(DPOTrainer.__init__))
'''
print(subprocess.run(["python", "-c", code], capture_output=True, text=True).stdout[-2500:])
