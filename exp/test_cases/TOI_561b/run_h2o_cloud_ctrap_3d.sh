#! /bin/bash
# Cold-trap runs (H2O_cloud_ptop_3d.py, two_stream_scatter_rad v1.9): six 1 bar cloudy adding/dda
# runs with the R&R MgSiO3 optics, cld_vapour = 'cold_trap' and no cap, restarted from h2o_1bar_AD
# res0091; cld_f_sed = 0.3, 1, 3 at cld_f_cond = 0.01 (tasks 0-2) and 0.1 (tasks 3-5), 15 segments
# (42 days) each. Needs the v1.9 module (commit e489076 or later).
# Output under TOI_561b/scatter_h2o_3d_SiO2/.
# One array task per run, 16 cores each, all running at once. Only the compile is
# serialised (lock file in $GFDL_DATA); tasks wait for it.
# Resubmitting this script resumes every run from its last complete segment.
#
#   sbatch run_h2o_cloud_ctrap_3d.sh                # all 6 tasks
#   sbatch --array=1,4 run_h2o_cloud_ctrap_3d.sh    # f_sed = 1 only
# Then: python Check_cloud_3d.py h2o_1bar_cld_rr_ct_fs1_f1e-2 h2o_1bar_cld_rr_none h2o_1bar_AD_sp2
#SBATCH --job-name=h2o_cld_ctrap
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --partition=long
#SBATCH --time=1-00:00:00
#SBATCH --array=0-5
#SBATCH --output=TOI_561b_h2o_cld_ctrap_%A_%a.txt
#SBATCH --account=phys-pcdgroup
#SBATCH --mail-user alex.mcginty@physics.ox.ac.uk
#SBATCH --mail-type BEGIN,END,FAIL
#SBATCH --qos=priority
#SBATCH --exclude=arc-c062,arc-c212

RUNS=(h2o_1bar_cld_rr_ct_fs03_f1e-2 h2o_1bar_cld_rr_ct_fs1_f1e-2 h2o_1bar_cld_rr_ct_fs3_f1e-2 \
      h2o_1bar_cld_rr_ct_fs03_f1e-1 h2o_1bar_cld_rr_ct_fs1_f1e-1 h2o_1bar_cld_rr_ct_fs3_f1e-1)
RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}

module load Anaconda3
source activate isca_env
cd $GFDL_BASE/exp/test_cases/TOI_561b

echo "task ${SLURM_ARRAY_TASK_ID}: ${RUN} on $(hostname), start $(date)"
python H2O_cloud_ptop_3d.py "${RUN}"
status=$?
echo "task ${SLURM_ARRAY_TASK_ID}: ${RUN} finished with status ${status}, $(date)"
exit ${status}
