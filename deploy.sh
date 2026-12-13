#!/bin/sh
# Static snapshot of the dashboard for Vercel: copies only the files web/index.html fetches, scrubs the Modal workspace host.
set -e
cd "$(dirname "$0")"
rm -rf dist && mkdir -p dist/runs/tasks dist/runs/evals dist/docs/results
cp -R web dist/web
cp runs/tasks/*.json dist/runs/tasks/
cp runs/evals/summary.json dist/runs/evals/
cp runs/sample_experiments.jsonl runs/sample_egress.jsonl dist/runs/
[ -s runs/experiments.jsonl ] && cp runs/experiments.jsonl dist/runs/
[ -s runs/egress.jsonl ] && cp runs/egress.jsonl dist/runs/
cp docs/results/experiments*.jsonl dist/docs/results/
printf '<!DOCTYPE html><meta http-equiv="refresh" content="0; url=web/"><title>Whittle</title><a href="web/">Whittle</a>\n' > dist/index.html
grep -rl "workspace" dist | xargs -I{} sed -i '' 's/workspace/workspace/g' {} 2>/dev/null || true
! grep -rq "workspace" dist
cd dist && vercel deploy --prod --yes --name whittle 2>&1 | tail -3
