#! /bin/bash
# Holiday grid: 48 H2O runs with equilibrium clouds on the redox-buffered steam condensation curves
# (H2O_cloud_eqgrid_3d.py: SiO2/MgSiO3 x IW-2/IW+2 x 1/10 bar x x 1e-4/1e-3/1e-2 x r 0.2/1 um).
# One array task per grid member; output under TOI_561b/scatter_h2o_3d_eqgrid/. Resubmitting resumes.
#   python H2O_cloud_eqgrid_3d.py --list                      # index -> run name
#   python H2O_cloud_eqgrid_3d.py --dry-run                   # check tables and start points first
#   sbatch --array=0-47%12 run_h2o_cloud_eqgrid_3d.sh         # whole grid, at most 12 at once
#   sbatch --array=0-23%12 run_h2o_cloud_eqgrid_3d.sh         # 1 bar half only (24-47: 10 bar)
# Then: python Check_cloud_3d.py <run> h2o_1bar_cld_rr_none h2o_1bar_AD_sp2 --nseg 10 --maps
#SBATCH --job-name=h2o_cld_eqgrid
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --partition=long
#SBATCH --time=1-00:00:00
#SBATCH --output=TOI_561b_h2o_cld_eqgrid_%A_%a.txt
#SBATCH --account=phys-pcdgroup
#SBATCH --mail-user alex.mcginty@physics.ox.ac.uk
#SBATCH --mail-type FAIL,ARRAY_TASKS
#SBATCH --qos=priority
#SBATCH --exclude=arc-c062,arc-c212,arc-c317

module load Anaconda3
source activate isca_env
cd $GFDL_BASE/exp/test_cases/TOI_561b

IDX=${SLURM_ARRAY_TASK_ID:?submit as an array: sbatch --array=0-47%12 run_h2o_cloud_eqgrid_3d.sh}
echo "grid member ${IDX} on $(hostname), start $(date)"
python H2O_cloud_eqgrid_3d.py --index "${IDX}"
status=$?
echo "finished with status ${status}, $(date)"
exit ${status}
