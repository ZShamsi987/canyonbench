#!/bin/bash
#SBATCH --job-name=cb-build
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
# Measured at roughly 3.4 minutes per site on 16 cores, so 120 sites is about
# seven hours, too close to an eight-hour ceiling. The build is not resumable:
# every view is written unconditionally, so hitting the wall at site 115 loses
# the whole run. Request generous headroom if the partition allows it.
#SBATCH --time=20:00:00
#SBATCH --nice=5000
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Renders the 960 clean views, the 240 singly degraded counterparts, and every
# intervention, then validates the frozen bundles and writes the two instrument
# reports. GDAL, rasterio, and OpenCV parallelize across cores; a GPU instance
# would add cost for no benefit.

# Slurm stages this script under /var/spool, so BASH_SOURCE cannot locate the
# checkout. SLURM_SUBMIT_DIR is the repository root at submission time.
source "${CANYONBENCH_HOME:-${SLURM_SUBMIT_DIR:-$PWD}}/slurm/_common.sh"

PROJECT_CONFIG="${1:-configs/trace.yaml}"
DATASET="${CANYONBENCH_DATASET_DIR:-$CANYONBENCH_DATA/generated}"
REPORTS="$CANYONBENCH_DATA/reports"
mkdir -p "$REPORTS"

canyonbench trace build "$PROJECT_CONFIG"

canyonbench trace validate "$DATASET" \
  --config "$PROJECT_CONFIG" \
  --output "$REPORTS/dataset-validation.json"

# Instrument products of the frozen bundles, both required before the freeze.
canyonbench trace fidelity-report "$DATASET" \
  --output "$REPORTS/relief-displacement.json"
canyonbench trace extinction-figure "$DATASET" "$REPORTS/figures"

echo "BUILD OK -> $DATASET"
