#!/bin/bash
# Runs the hybrid pilot, picks the best beta, then runs the main hybrid sweep.
cd "$(dirname "$0")/../.."
mkdir -p report/logs
./run_hybrid.sh pilot > report/logs/hybrid_pilot.log 2>&1
beta=$(report/.venv/bin/python report/analysis/pick_beta.py 2>> report/logs/hybrid_pilot.log)
echo "chosen beta: $beta" >> report/logs/hybrid_pilot.log
./run_hybrid.sh main "$beta" > report/logs/hybrid_main.log 2>&1
echo done > report/logs/hybrid_done
