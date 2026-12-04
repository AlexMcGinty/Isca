#! /bin/bash
# 3D test of the v1.7 solvers (H2O_scatter_3d_solvers.py) over a weekend.
# One array task per run, 16 cores each, all running at once; the centred references are
# topped up to the same 90 segments (a quick no-op if they are already there).
# Only the compile is serialised (lock file in $GFDL_DATA); tasks wait for it.
# Resubmitting this script resumes every run from its last complete segment.
#
#   sbatch run_h2o_solvers_3d.sh                 # all 7 tasks
#   sbatch --array=0-3 run_h2o_solvers_3d.sh     # only the v1.7 runs
#SBATCH --job-name=h2o_solvers
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --partition=long
#SBATCH --time=3-00:00:00
#SBATCH --array=0-6
#SBATCH --output=TOI_561b_h2o_solvers_%A_%a.txt
#SBATCH --account=phys-pcdgroup
#SBATCH --mail-user alex.mcginty@physics.ox.ac.uk
#SBATCH --mail-type BEGIN,END,FAIL
#SBATCH --qos=priority

RUNS=(h2o_10bar_AD h2o_10bar_AT h2o_10bar_AD_L60 h2o_1bar_AD \
      h2o_10bar_scatter h2o_10bar_scatter_L60 h2o_1bar_scatter)
RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}

module load Anaconda3
source activate isca_env
cd $GFDL_BASE/exp/test_cases/TOI_561b

echo "task ${SLURM_ARRAY_TASK_ID}: ${RUN} on $(hostname), start $(date)"
python H2O_scatter_3d_solvers.py "${RUN}"
status=$?
echo "task ${SLURM_ARRAY_TASK_ID}: ${RUN} finished with status ${status}, $(date)"
exit ${status}
