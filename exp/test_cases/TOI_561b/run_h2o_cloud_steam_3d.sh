#! /bin/bash
# 1 bar H2O run with MgSiO3 clouds on the steam-atmosphere condensation curve (cloud_species.txt row
# MgSiO3_steam_IWm2_3000K, cld_mh = cld_x_gas = 1e-3) and the Mie optics table (MgSiO3, r = 0.2 um),
# H2O_cloud_steam_3d.py: 30 segments (83 days) from h2o_1bar_AD res0091; output under
# TOI_561b/scatter_h2o_3d_SiO2/. Needs two_stream_scatter_rad v1.12.1. Resubmitting resumes.
#   sbatch run_h2o_cloud_steam_3d.sh
# Then: python Check_cloud_3d.py h2o_1bar_cld_mgsio3_steam h2o_1bar_cld_rr_none h2o_1bar_AD_sp2 --nseg 10 --maps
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

echo "h2o_1bar_cld_mgsio3_steam on $(hostname), start $(date)"
python H2O_cloud_steam_3d.py h2o_1bar_cld_mgsio3_steam
status=$?
echo "finished with status ${status}, $(date)"
exit ${status}
