if [ ! -n "$CUDA_INSTALL_PATH" ]; then
	echo "ERROR ** Install CUDA Toolkit and set CUDA_INSTALL_PATH.";
	exit 1;
fi

if [ ! -n "$CONFIG" ]; then
	echo "ERROR ** set the CONFIG env variable to one of those found in ./accel-sim-framework/util/job_launching/configs/define-standard-cfgs.yml";
	exit 1;
fi

if [ ! -n "$GPUAPPS_ROOT" ]; then
	echo "ERROR ** GPUAPPS_ROOT to a location where the apps have been compiled";
	exit 1;
fi

git config --system --add safe.directory '*'

export PATH=$CUDA_INSTALL_PATH/bin:$PATH
source ./setup_environment
# This fork's setup_environment no longer prepends GPGPU-Sim's lib directory to
# LD_LIBRARY_PATH, because doing so interferes with trace-driven Accel-Sim runs.
# The PTX regression apps below are dynamically linked against libcudart, so
# without it they load the real CUDA runtime and fail on a GPU-less runner.
# Restore it here, matching what the CMake-generated "setup" script exports.
export LD_LIBRARY_PATH=$GPGPUSIM_ROOT/lib/$GPGPUSIM_CONFIG:$LD_LIBRARY_PATH
make -j

git clone https://github.com/accel-sim/accel-sim-framework.git
./accel-sim-framework/util/job_launching/run_simulations.py -C $CONFIG -B rodinia_2.0-ft -N regress -l local
./accel-sim-framework/util/job_launching/monitor_func_test.py -v -N regress -j procman
