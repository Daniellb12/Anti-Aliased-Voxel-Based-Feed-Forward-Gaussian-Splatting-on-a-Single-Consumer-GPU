#!/usr/bin/env bash
set -u
date
echo "=== PROCS ==="
ps aux | grep -E 'train_phase3|eval_phase3|run_2c|wget' | grep -v grep || echo none
echo "=== 2C LOG TAIL ==="
tail -n 12 /mnt/c/Users/Daniel/740_Test_Piece/scale-splat/outputs/run_2c_and_1xonly_overnight.log 2>/dev/null || echo missing
echo "=== 2C DIR ==="
ls -la --time-style=+%Y-%m-%d_%H:%M /mnt/c/Users/Daniel/740_Test_Piece/scale-splat/outputs/p3_pilot_native_032 2>/dev/null || echo missing
echo "=== 1XONLY DIR ==="
ls -la --time-style=+%Y-%m-%d_%H:%M /mnt/c/Users/Daniel/740_Test_Piece/scale-splat/outputs/p3_5_ctrl_flat_in_1xonly 2>/dev/null || echo missing
echo "=== CKPTS ==="
ls -lh /mnt/c/Users/Daniel/740_Test_Piece/checkpoints/
echo "=== PHASE3 REPORTS (relevant) ==="
ls /mnt/c/Users/Daniel/740_Test_Piece/scale-splat/reports/phase3 | grep -E 'native_032|1xonly|pilot_single|flat_in' || true
echo "=== LAST TRAIN LOG LINE 2C ==="
tail -n 1 /mnt/c/Users/Daniel/740_Test_Piece/scale-splat/outputs/p3_pilot_native_032/train_log.jsonl 2>/dev/null || echo no train_log
echo "=== LAST TRAIN LOG LINE 1XONLY ==="
tail -n 1 /mnt/c/Users/Daniel/740_Test_Piece/scale-splat/outputs/p3_5_ctrl_flat_in_1xonly/train_log.jsonl 2>/dev/null || echo no train_log
