#! /bin/bash
# Cloud-top sweep (H2O_cloud_ptop_3d.py): six 1 bar cloudy adding/dda runs with the R&R MgSiO3
# optics, restarted from h2o_1bar_AD res0091; cloud top capped at 1, 10, 30, 100, 300 hPa plus an
# uncapped control, 15 segments (42 days) each. Output under TOI_561b/scatter_h2o_3d_SiO2/.
# One array task per run, 16 cores each, all running at once. Only the compile is
# serialised (lock file in $GFDL_DATA); tasks wait for it.
# Resubmitting this script resumes every run from its last complete segment.
#
#   sbatch run_h2o_cloud_ptop_3d.sh                 # all 6 tasks
#   sbatch --array=1,2 run_h2o_cloud_ptop_3d.sh     # 1 and 10 hPa caps only
# Then: python Check_cloud_3d.py h2o_1bar_cld_rr_pt10 h2o_1bar_cld_rr_none h2o_1bar_AD_sp2
#SBATCH --job-name=h2o_cld_ptop
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --partition=long
#SBATCH --time=1-00:00:00
#SBATCH --array=0-5
#SBATCH --output=TOI_561b_h2o_cld_ptop_%A_%a.txt
#SBATCH --account=phys-pcdgroup
#SBATCH --mail-user alex.mcginty@physics.ox.ac.uk
#SBATCH --mail-type BEGIN,END,FAIL
#SBATCH --qos=priority
#SBATCH --exclude=arc-c062

RUNS=(h2o_1bar_cld_rr_none h2o_1bar_cld_rr_pt1 h2o_1bar_cld_rr_pt10 \
      h2o_1bar_cld_rr_pt30 h2o_1bar_cld_rr_pt100 h2o_1bar_cld_rr_pt300)
RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}

module load Anaconda3
source activate isca_env
cd $GFDL_BASE/exp/test_cases/TOI_561b

echo "task ${SLURM_ARRAY_TASK_ID}: ${RUN} on $(hostname), start $(date)"
python H2O_cloud_ptop_3d.py "${RUN}"
status=$?
echo "task ${SLURM_ARRAY_TASK_ID}: ${RUN} finished with status ${status}, $(date)"
exit ${status}
