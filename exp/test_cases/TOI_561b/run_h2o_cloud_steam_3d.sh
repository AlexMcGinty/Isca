#! /bin/bash
# 1 bar H2O runs with clouds on the steam-atmosphere condensation curves (cloud_species.txt rows
# *_steam_IWm2_3000K, cld_mh = cld_x_gas = 1e-3) and the Mie optics table (r = 0.2 um),
# H2O_cloud_steam_3d.py: 30 segments (83 days) from h2o_1bar_AD res0091; output under
# TOI_561b/scatter_h2o_3d_SiO2/. Needs two_stream_scatter_rad v1.12.1. Resubmitting resumes.
#   sbatch run_h2o_cloud_steam_3d.sh                          # h2o_1bar_cld_mgsio3_steam (default)
#   sbatch run_h2o_cloud_steam_3d.sh h2o_1bar_cld_sio2_steam  # SiO2
# Then: python Check_cloud_3d.py <run> h2o_1bar_cld_rr_none h2o_1bar_AD_sp2 --nseg 10 --maps
#SBATCH --job-name=h2o_cld_steam
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --partition=long
#SBATCH --time=1-00:00:00
#SBATCH --output=TOI_561b_h2o_cld_steam_%j.txt
#SBATCH --account=phys-pcdgroup
#SBATCH --mail-user alex.mcginty@physics.ox.ac.uk
#SBATCH --mail-type BEGIN,END,FAIL
#SBATCH --qos=priority
#SBATCH --exclude=arc-c062,arc-c212,arc-c317

module load Anaconda3
source activate isca_env
cd $GFDL_BASE/exp/test_cases/TOI_561b

RUN=${1:-h2o_1bar_cld_mgsio3_steam}
echo "${RUN} on $(hostname), start $(date)"
python H2O_cloud_steam_3d.py "${RUN}"
status=$?
echo "finished with status ${status}, $(date)"
exit ${status}
