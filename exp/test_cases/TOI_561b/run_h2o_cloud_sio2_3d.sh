#! /bin/bash
# SiO2-tracer cloud runs (H2O_cloud_sio2_3d.py, two_stream_scatter_rad v1.10 cld_vapour = 'tracer'):
# 1 bar, R&R MgSiO3 optics, adding/dda, sp2 sponge, no cap; cloud vapour from the advected SiO2
# tracer (VapoRock bottom boundary). Output under TOI_561b/scatter_h2o_3d_SiO2/.
#   task 0    h2o_1bar_sio2_spin: clear-sky tracer spin-up from h2o_1bar_AD res0091, 20 segments
#   tasks 1-5 h2o_1bar_cld_rr_sio2_f{1e-3,3e-3,1e-2,3e-2,1e-1}: from the spin-up, 15 segments each
# Submit the spin-up, then the sweep with a dependency on it:
#   jid=$(sbatch --parsable --array=0 run_h2o_cloud_sio2_3d.sh)
#   sbatch --array=1-5 --dependency=afterok:${jid} run_h2o_cloud_sio2_3d.sh
# VapoRock table: set SIO2_TABLE (default TOI_561b_sio2/tables/sio2_vaporock.txt), e.g.
#   sbatch --export=ALL,SIO2_TABLE=/path/to/sio2_vaporock.txt ...
# Resubmitting resumes each run from its last complete segment. Only the compile is serialised.
# Then: python Check_cloud_3d.py h2o_1bar_cld_rr_sio2_f1e-2 h2o_1bar_cld_rr_pt1 h2o_1bar_AD_sp2
#SBATCH --job-name=h2o_cld_sio2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --partition=long
#SBATCH --time=2-00:00:00
#SBATCH --array=0
#SBATCH --output=TOI_561b_h2o_cld_sio2_%A_%a.txt
#SBATCH --account=phys-pcdgroup
#SBATCH --mail-user alex.mcginty@physics.ox.ac.uk
#SBATCH --mail-type BEGIN,END,FAIL
#SBATCH --qos=priority
#SBATCH --exclude=arc-c062,arc-c212

RUNS=(h2o_1bar_sio2_spin \
      h2o_1bar_cld_rr_sio2_f1e-3 h2o_1bar_cld_rr_sio2_f3e-3 h2o_1bar_cld_rr_sio2_f1e-2 \
      h2o_1bar_cld_rr_sio2_f3e-2 h2o_1bar_cld_rr_sio2_f1e-1)
RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}

module load Anaconda3
source activate isca_env
cd $GFDL_BASE/exp/test_cases/TOI_561b

TABLE_ARG=()
[ -n "${SIO2_TABLE}" ] && TABLE_ARG=(--table "${SIO2_TABLE}")

echo "task ${SLURM_ARRAY_TASK_ID}: ${RUN} on $(hostname), start $(date)"
python H2O_cloud_sio2_3d.py "${RUN}" "${TABLE_ARG[@]}"
status=$?
echo "task ${SLURM_ARRAY_TASK_ID}: ${RUN} finished with status ${status}, $(date)"
exit ${status}
