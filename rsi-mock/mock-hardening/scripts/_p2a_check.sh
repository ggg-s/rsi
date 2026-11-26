#!/bin/bash
set -u
echo "--- mini 数据 ---"
for b in gsm8k mmlu_pro arc_c hellaswag humaneval; do
  f="/home/mock_910b/tb/golden/$b/mini.jsonl"
  if [ -f "$f" ]; then
    echo "$b: $(wc -l < "$f") 行"
  else
    echo "$b: 缺"
  fi
done
echo "--- runner/客户端 ---"
ls -la /home/mock_910b/_bench_run_mixed.sh /home/mock_910b/_bench_run_one.sh /home/mock_910b/_bench_run_longcode.sh 2>&1
ls -la /home/mock_910b/mock_packages/bench/ 2>&1
echo "--- mixed manifest ---"
head -5 /home/mock_910b/_c48smg_artifacts/risk/bench_manifest.tsv 2>&1
echo DONE
