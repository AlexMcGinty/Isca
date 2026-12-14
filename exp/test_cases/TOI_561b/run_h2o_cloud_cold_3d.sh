#! /bin/bash
# Cold-start (hysteresis) test (H2O_cloud_cold_3d.py): the 1 bar cloudy run with the physics of
# h2o_1bar_cld_rr_none (R&R optics, adding/dda, sp2, constant vapour, no cap) started from rest
# at a uniform 1700 K, below Tcond at every level, so the whole planet is cloudy at step 1
# (task 0), and the same cold start with clouds off (task 1). 30 segments (83 days) each.
# Output under TOI_561b/scatter_h2o_3d_SiO2/.
# One array task per run, 16 cores each. Only the compile is serialised (lock file in
# $GFDL_DATA); tasks wait for it.
# Resubmitting this script resumes every run from its last complete segment.
#
#   sbatch run_h2o_cloud_cold_3d.sh                 # both tasks
#   sbatch --array=0 run_h2o_cloud_cold_3d.sh       # cloudy run only
# Then: python Check_cloud_cold_3d.py --outdir figs
#       python Check_cloud_3d.py h2o_1bar_cld_rr_cold1700 h2o_1bar_cld_rr_none h2o_1bar_AD_sp2
#SBATCH --job-name=h2o_cld_cold
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --partition=long
#SBATCH --time=1-00:00:00
#SBATCH --array=0-1
#SBATCH --output=TOI_561b_h2o_cld_cold_%A_%a.txt
#SBATCH --account=phys-pcdgroup
#SBATCH --mail-user alex.mcginty@physics.ox.ac.uk
#SBATCH --mail-type BEGIN,END,FAIL
#SBATCH --qos=priority
#SBATCH --exclude=arc-c062,arc-c212

RUNS=(h2o_1bar_cld_rr_cold1700 h2o_1bar_clr_cold1700)
RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}

module load Anaconda3
source activate isca_env
cd $GFDL_BASE/exp/test_cases/TOI_561b

echo "task ${SLURM_ARRAY_TASK_ID}: ${RUN} on $(hostname), start $(date)"
python H2O_cloud_cold_3d.py "${RUN}"
status=$?
echo "task ${SLURM_ARRAY_TASK_ID}: ${RUN} finished with status ${status}, $(date)"
exit ${status}
