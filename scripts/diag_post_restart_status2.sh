#!/usr/bin/env bash
set -u
LOG=/mnt/c/Users/Daniel/740_Test_Piece/scale-splat/outputs/run_2c_and_1xonly_overnight.log
grep -nE 'Pilot 2c|Evaluating Pilot|Wrote |Error|Traceback|COMPLETE|1x-only|Save|ckpt|Starting p3' "$LOG" | tail -n 50
echo ---CKPTS---
ls -lh /mnt/c/Users/Daniel/740_Test_Piece/checkpoints/
echo ---2C_OUTPUTS---
ls -la /mnt/c/Users/Daniel/740_Test_Piece/scale-splat/outputs/p3_pilot_native_032/
echo ---FIND_NATIVE---
find /mnt/c/Users/Daniel/740_Test_Piece/scale-splat -name '*native_032*' 2>/dev/null
echo ---TRAIN_LOG_LINES---
wc -l /mnt/c/Users/Daniel/740_Test_Piece/scale-splat/outputs/p3_pilot_native_032/train_log.jsonl
echo ---1XONLY_LAST---
tail -n 1 /mnt/c/Users/Daniel/740_Test_Piece/scale-splat/outputs/p3_5_ctrl_flat_in_1xonly/train_log.jsonl
echo ---GREP_EVAL_2C---
grep -n 're10k50.*native_032\|pilot_native_032\|Phase 3 Eval' "$LOG" | tail -n 20
