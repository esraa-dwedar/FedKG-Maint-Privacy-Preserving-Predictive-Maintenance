#!/usr/bin/env bash
# Full pipeline. Usage:
#   bash run_all.sh quick      # ~5 min smoke test of EVERYTHING (tiny configs, meaningless numbers)
#   bash run_all.sh full       # the real experiments (~1.5-2 h on one CPU core; see README to parallelise)
#   ANTHROPIC_API_KEY=sk-... bash run_all.sh full      # also runs the real LLM explanation comparison
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-quick}"
if [ "$MODE" = "quick" ]; then SUF="_quick"; Q="--quick"; else SUF=""; Q=""; fi

python scripts/run_experiments.py $Q                          # FL / privacy / heterogeneity / ablation runs -> results/runs$SUF.jsonl
python scripts/run_explain.py --llm mock --suffix "$SUF"      # offline pipeline test of the explanation stage (mock LLM)
if [ -n "${ANTHROPIC_API_KEY:-}" ]; then
  python scripts/run_explain.py --llm anthropic --suffix "$SUF" --model "${CLAUDE_MODEL:-claude-sonnet-5-5}"
else
  echo "NOTE: ANTHROPIC_API_KEY not set -> real LLM comparison skipped (only the mock pipeline test ran)."
fi
python scripts/make_report.py --suffix "$SUF"                 # -> results/report$SUF.md, figures$SUF/
echo "Done. See results/report$SUF.md"
