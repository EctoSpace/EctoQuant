#!/bin/zsh
# Sequential overnight queue (one heavy job at a time). Waits for the full-split reference first.
cd "$(dirname "$0")/../.."
PY="envs/qwen4/bin/python -B experiments/qwen4/quant_eval.py"
LOG=experiments/qwen4/work/night_queue.log
while pgrep -f "ref_stream.py run" >/dev/null; do sleep 30; done
echo "$(date) reference done" >> $LOG
run() { echo "$(date) start $*" >> $LOG; eval "$PY $*" 2>&1 | grep -v falling > experiments/qwen4/work/q_${@[-1]}.log; echo "$(date) end ${@[-1]} exit ${pipestatus[1]}" >> $LOG; }
run --method mlx  --bits 4 --group 64  --name mlx4_g64
run --method rtn  --bits 4 --group 64  --name rtn4_g64
run --method mlx  --bits 4 --group 64  --ngram-bits 4 --ngram-group 128 --name mlx4_g64_ngram4
run --method mlx  --bits 4 --group 64  --ngram-bits 2 --ngram-group 128 --name mlx4_g64_ngram2
run --method rtn  --bits 3 --group 128 --name rtn3_g128
run --method gptq --bits 4 --group 64  --calib 32 --name gptq4_g64
run --method gptq --bits 3 --group 128 --calib 32 --name gptq3_g128
echo "$(date) queue done" >> $LOG
