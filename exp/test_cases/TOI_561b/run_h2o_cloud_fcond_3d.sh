#! /bin/bash
# Cloud-mass sweep (H2O_cloud_ptop_3d.py): eight 1 bar cloudy adding/dda runs with the R&R MgSiO3
# optics and uniform mixing, restarted from h2o_1bar_AD res0091; cld_f_cond = 0.001, 0.003, 0.03,
# 0.1 at a fixed cloud top of 1 hPa (tasks 0-3) and 10 hPa (tasks 4-7), 15 segments (42 days) each.
# The f_cond = 0.01 points are h2o_1bar_cld_rr_pt1 / _pt10 (run_h2o_cloud_ptop_3d.sh).
# Output under TOI_561b/scatter_h2o_3d_SiO2/.
# One array task per run, 16 cores each, all running at once. Only the compile is
# serialised (lock file in $GFDL_DATA); tasks wait for it.
# Resubmitting this script resumes every run from its last complete segment.
#
#   sbatch run_h2o_cloud_fcond_3d.sh                # all 8 tasks
#   sbatch --array=4-7 run_h2o_cloud_fcond_3d.sh    # 10 hPa cap only
# Then: python Check_cloud_3d.py h2o_1bar_cld_rr_pt10_f1e-1 h2o_1bar_cld_rr_pt10 h2o_1bar_AD_sp2
#SBATCH --job-name=h2o_cld_fcond
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --partition=long
#SBATCH --time=1-00:00:00
#SBATCH --array=0-7
#SBATCH --output=TOI_561b_h2o_cld_fcond_%A_%a.txt
#SBATCH --account=phys-pcdgroup
#SBATCH --mail-user alex.mcginty@physics.ox.ac.uk
#SBATCH --mail-type BEGIN,END,FAIL
#SBATCH --qos=priority
#SBATCH --exclude=arc-c062,arc-c212

RUNS=(h2o_1bar_cld_rr_pt1_f1e-3  h2o_1bar_cld_rr_pt1_f3e-3  h2o_1bar_cld_rr_pt1_f3e-2  h2o_1bar_cld_rr_pt1_f1e-1 \
      h2o_1bar_cld_rr_pt10_f1e-3 h2o_1bar_cld_rr_pt10_f3e-3 h2o_1bar_cld_rr_pt10_f3e-2 h2o_1bar_cld_rr_pt10_f1e-1)
RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}

module load Anaconda3
source activate isca_env
cd $GFDL_BASE/exp/test_cases/TOI_561b

echo "task ${SLURM_ARRAY_TASK_ID}: ${RUN} on $(hostname), start $(date)"
python H2O_cloud_ptop_3d.py "${RUN}"
status=$?
echo "task ${SLURM_ARRAY_TASK_ID}: ${RUN} finished with status ${status}, $(date)"
exit ${status}
