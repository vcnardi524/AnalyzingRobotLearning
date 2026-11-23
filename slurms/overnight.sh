#!/usr/bin/env bash
# Unattended experiment pipeline: controlled reward-vs-seed experiments + all analyses + REPORT.md.
# Everything is chained with Slurm dependencies (afterany), so it keeps running without a session.
#
#   bash slurms/overnight.sh            submit everything
#   bash slurms/overnight.sh --dry-run  print what would be submitted
#
# Order (one 71 GB slice, one job at a time; analysis jobs use CPU or a slice once training is done):
#   B. branching: warm-up f0 -> 6 branches (distance/semantic/sparse x sampling 0/1) -> warm-up f1 -> 6 branches
#   A. noise floor: identical reruns of distance_seed2 and semantic_seed2
#   C. extraction (branching + noise) -> perturbation (branch finals, warm-ups, reruns)
#   D. compare (noise, branching) on CPU -> report (results/report/REPORT.md)
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
STAMP=$(date +%Y%m%d-%H%M%S)
M=results/overnight/$STAMP; mkdir -p "$M"
ids=()

train() {  # config [after] -> prints job id
    local args=("$1"); [ -n "${2:-}" ] && args+=(--after "$2")
    if [ $DRY -eq 1 ]; then ./train.sh "${args[@]}" --dry-run >/dev/null && echo "DRY-$1"; return; fi
    ./train.sh "${args[@]}" | tail -1 | awk '{print $1}'
}
gpu_job() {  # name module args after -> job id   (3g slice, same safe template as probe.sh)
    local res=(--partition=styx --gres=gpu:h200-3g.71gb:1 --cpus-per-task=8 --time=3:00:00)
    mkdir -p "results/probing/$1"
    if [ $DRY -eq 1 ]; then sbatch --test-only "${res[@]}" --wrap=true >/dev/null 2>&1 && echo "DRY-$1"; return; fi
    PROBE_MODULE="$2" PROBE_ARGS="$3" MIN_GPU_GB=63 sbatch --parsable --job-name="probe:$1" "${res[@]}" \
        --dependency="afterany:$4" --output="results/probing/$1/slurm-%j.out" --export=ALL slurms/_probe.slurm
}
cpu_job() {  # name command after -> job id
    if [ $DRY -eq 1 ]; then echo "DRY-$1"; return; fi
    sbatch --parsable -p styx -c 8 -t 6:00:00 -J "$1" --dependency="afterany:$3" -o "results/report/slurm-$1-%j.out" \
        --wrap "export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 MPLCONFIGDIR=/tmp/\$USER-mpl-\$SLURM_JOB_ID; source .venv/bin/activate; $2"
}
mkdir -p results/report

# ---- B. branching design
prev=""
for fam in 0 1; do
    prev=$(train pickupdist_7b_warm_f$fam "$prev"); ids+=("$prev"); echo "warm-up f$fam: $prev"
    for cond in distance semantic sparse; do for r in 0 1; do
        prev=$(train pickupdist_7b_branch_f${fam}_${cond}_r$r "$prev"); ids+=("$prev"); echo "  branch f$fam $cond r$r: $prev"
    done; done
done
# ---- A. noise floor
for rw in distance semantic; do prev=$(train pickupdist_7b_${rw}_seed2_rep "$prev"); ids+=("$prev"); echo "noise floor $rw: $prev"; done
last_train=$prev

# ---- C. manifests (written now; missing checkpoints are skipped at run time)
python3 - "$M" <<'EOF'
import json, sys
m = sys.argv[1]
G = "results/grpo/pickupdist_7b_"
br = {}
for f in (0, 1):
    br[f"warm_f{f}_8"] = f"{G}warm_f{f}/checkpoints/iter_0008"
    for c in ("distance", "semantic", "sparse"):
        for r in (0, 1):
            for it in (24, 40):
                br[f"branch_f{f}_{c}_r{r}_{it}"] = f"{G}branch_f{f}_{c}_r{r}/checkpoints/iter_{it:04d}"
noise = {f"{rw}_seed2_rep_32": f"{G}{rw}_seed2_rep/checkpoints/iter_0032" for rw in ("distance", "semantic")}
pert = {k: v for k, v in br.items() if k.endswith("_40") or k.startswith("warm")}
pert.update({"distance_seed2_rep": noise["distance_seed2_rep_32"], "semantic_seed2_rep": noise["semantic_seed2_rep_32"]})
for name, d in (("branching", br), ("noise", noise), ("perturb", pert)):
    json.dump(d, open(f"{m}/manifest_{name}.json", "w"), indent=1)
print("manifests:", {k: len(v) for k, v in (("branching", br), ("noise", noise), ("perturb", pert))})
EOF
ex1=$(gpu_job branching analysis.extract_all "--manifest $(pwd)/$M/manifest_branching.json --out $(pwd)/results/probing/branching" "$last_train")
ex2=$(gpu_job noise analysis.extract_all "--manifest $(pwd)/$M/manifest_noise.json --out $(pwd)/results/probing/noise" "$ex1")
pt=$(gpu_job overnight_perturb analysis.perturb "--manifest $(pwd)/$M/manifest_perturb.json --out $(pwd)/results/probing/overnight_perturb" "$ex2")
echo "extraction: $ex1, $ex2; perturbation: $pt"

# ---- D. compare + report
c1=$(cpu_job compare-noise "python -m analysis.compare --design noise --out results/report" "$ex2")
c2=$(cpu_job compare-branching "python -m analysis.compare --design branching --out results/report" "$ex2")
rp=$(cpu_job report "python -m analysis.report" "$c1:$c2:$pt")
echo "compare: $c1, $c2; report: $rp"
printf '%s\n' "submitted $(date -Is)" "training: ${ids[*]}" "extract: $ex1 $ex2" "perturb: $pt" "compare: $c1 $c2" "report: $rp" > "$M/jobs.txt"
echo "job list: $M/jobs.txt   ->   final report: results/report/REPORT.md"
