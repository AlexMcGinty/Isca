#! /bin/bash
# Top-level sponge test (H2O_sponge_3d.py): eight 1 bar adding/dda runs restarted from the
# spun-up h2o_1bar_AD, one sponge / damping change each, 15 segments (42 days) per run.
# One array task per run, 16 cores each, all running at once. Only the compile is
# serialised (lock file in $GFDL_DATA); tasks wait for it.
# Resubmitting this script resumes every run from its last complete segment.
#
#   sbatch run_h2o_sponge_3d.sh                 # all 8 tasks
#   sbatch --array=0-2 run_h2o_sponge_3d.sh     # control and the two faster sponges only
#   sbatch --array=6-7 run_h2o_sponge_3d.sh     # sp6, sp7 (sponge ending at 520 Pa)
# Then: python Check_sponge_3d.py --plot
#SBATCH --job-name=h2o_sponge
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --partition=long
#SBATCH --time=3-00:00:00
#SBATCH --array=0-7
#SBATCH --output=TOI_561b_h2o_sponge_%A_%a.txt
#SBATCH --account=phys-pcdgroup
#SBATCH --mail-user alex.mcginty@physics.ox.ac.uk
#SBATCH --mail-type BEGIN,END,FAIL
#SBATCH --qos=priority
#SBATCH --exclude=arc-c062

RUNS=(h2o_1bar_AD_sp0 h2o_1bar_AD_sp1 h2o_1bar_AD_sp2 \
      h2o_1bar_AD_sp3 h2o_1bar_AD_sp4 h2o_1bar_AD_sp5 \
      h2o_1bar_AD_sp6 h2o_1bar_AD_sp7)
RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}

module load Anaconda3
source activate isca_env
cd $GFDL_BASE/exp/test_cases/TOI_561b

echo "task ${SLURM_ARRAY_TASK_ID}: ${RUN} on $(hostname), start $(date)"
python H2O_sponge_3d.py "${RUN}"
status=$?
echo "task ${SLURM_ARRAY_TASK_ID}: ${RUN} finished with status ${status}, $(date)"
exit ${status}
