#!/bin/bash
#SBATCH -J joint_eval                 # Job name
#SBATCH -o slurmlogs/joint_eval.%j          # Name of stdout output file (%j corresponds to the job id)
#SBATCH -e slurmlogs/joint_eval.%j          # Name of stderr error file (%j corresponds to the job id)
#SBATCH -p 100                        # Queue (partition) name
#SBATCH -N 1                          # Total number of nodes requested
#SBATCH --ntasks-per-node=4                            # Total # of mpi tasks (should be 1 for serial)
#SBATCH -t 24:00:00                       # Run time (hh:mm:ss)
#SBATCH -A ASC25005                            # Allocation name

# To enable preemption re-loading, set `hydra.run.dir` or 
# `checkpointing.save_dir` explicitly.

source $SCRATCH/miniconda3/bin/activate stamp
module load gcc/13 cuda/12.8 
export HYDRA_FULL_ERROR=1
export TRITON_CACHE_DIR="$SCRATCH/tmp"
export PYTHONFAULTHANDLER=1
export SLURM_NTASKS_PER_NODE=1
export SLURM_NTASKS=1
export HF_ALLOW_CODE_EVAL=1
export HF_HOME="$SCRATCH/.cache"
export TMPDIR="$SCRATCH/tmp"
export TEMP="$SCRATCH/tmp"
export TMP="$SCRATCH/tmp"

# TIMESTEP="09.13.141931" # 3 spec

# CKPT_PATH="/scratch/09883/parikshitb52/diffusion/eagle/runs/kl_randomsampled_True_one_entropy_history_1K_metamath_256_$TIMESTEP"
# CKPT_PATH="$CKPT_PATH/checkpoints/last.ckpt"

# TIMESTEP="09.06.082429" # 3 spec


TIMESTEP="09.20.085404" # 3 spec

CKPT_PATH="/scratch/09883/parikshitb52/diffusion/eagle/runs/kl_randomsampled_True_one_entropy_history_20K_lowtemp_metamath_256_$TIMESTEP"
CKPT_PATH="$CKPT_PATH/checkpoints/last.ckpt"

# TIMESTEP="09.17.090204" # 3 spec

# CKPT_PATH="/scratch/09883/parikshitb52/diffusion/eagle/runs/kl_randomsampled_True_one_entropy_history_100K_metamath_128_$TIMESTEP"
# CKPT_PATH="$CKPT_PATH/checkpoints/last.ckpt"



SEED=0
MARGINAL_SAMPLING=false
SPEC_LEN=3



# GPUID=0
# CUDA_VISIBLE_DEVICES=$GPUID python -u -m main +machine=stampede +setting=kl_random +lm_evals=gsm8k sampling.decoding_strategy=adaptive_small sampling.adaptive_mixture=0.3 lm_eval.gpu_id=$GPUID drafting_params.speculation_len=$SPEC_LEN timestep=$TIMESTEP seed=$SEED lm_eval.ckpt_path=$CKPT_PATH sampling.use_marginals=$MARGINAL_SAMPLING &

# GPUID=1
# CUDA_VISIBLE_DEVICES=$GPUID python -u -m main +machine=stampede +setting=kl_random +lm_evals=gsm8k sampling.decoding_strategy=adaptive_small sampling.adaptive_mixture=0.5 lm_eval.gpu_id=$GPUID drafting_params.speculation_len=$SPEC_LEN timestep=$TIMESTEP seed=$SEED lm_eval.ckpt_path=$CKPT_PATH sampling.use_marginals=$MARGINAL_SAMPLING & 

# GPUID=2
# CUDA_VISIBLE_DEVICES=$GPUID python -u -m main +machine=stampede +setting=kl_random +lm_evals=gsm8k sampling.decoding_strategy=adaptive_small sampling.adaptive_mixture=0.7 lm_eval.gpu_id=$GPUID drafting_params.speculation_len=$SPEC_LEN timestep=$TIMESTEP seed=$SEED lm_eval.ckpt_path=$CKPT_PATH sampling.use_marginals=$MARGINAL_SAMPLING & 

# GPUID=3
# CUDA_VISIBLE_DEVICES=$GPUID python -u -m main +machine=stampede +setting=kl_random +lm_evals=gsm8k sampling.decoding_strategy=adaptive_small sampling.adaptive_mixture=0.9 lm_eval.gpu_id=$GPUID drafting_params.speculation_len=$SPEC_LEN timestep=$TIMESTEP seed=$SEED lm_eval.ckpt_path=$CKPT_PATH sampling.use_marginals=$MARGINAL_SAMPLING & 


# MARGINAL_SAMPLING=true

# GPUID=0
# SPEC_LEN=0
# CUDA_VISIBLE_DEVICES=$GPUID python -u -m main +machine=stampede +setting=kl_random +lm_evals=gsm8k_instruct sampling.decoding_strategy=fixed sampling.adaptive_mixture=0.0 lm_eval.gpu_id=$GPUID drafting_params.speculation_len=$SPEC_LEN timestep=$TIMESTEP seed=$SEED lm_eval.ckpt_path=$CKPT_PATH sampling.use_marginals=$MARGINAL_SAMPLING &

# GPUID=1
# SPEC_LEN=3
# CUDA_VISIBLE_DEVICES=$GPUID python -u -m main +machine=stampede +setting=kl_random +lm_evals=gsm8k_instruct sampling.decoding_strategy=fixed sampling.adaptive_mixture=0.6 lm_eval.gpu_id=$GPUID drafting_params.speculation_len=$SPEC_LEN timestep=$TIMESTEP seed=$SEED lm_eval.ckpt_path=$CKPT_PATH sampling.use_marginals=$MARGINAL_SAMPLING & 

# GPUID=2
# CUDA_VISIBLE_DEVICES=$GPUID python -u -m main +machine=stampede +setting=kl_random +lm_evals=gsm8k_instruct sampling.decoding_strategy=adaptive_small sampling.adaptive_mixture=0.55 lm_eval.gpu_id=$GPUID drafting_params.speculation_len=$SPEC_LEN timestep=$TIMESTEP seed=$SEED lm_eval.ckpt_path=$CKPT_PATH sampling.use_marginals=$MARGINAL_SAMPLING & 

# GPUID=3
# CUDA_VISIBLE_DEVICES=$GPUID python -u -m main +machine=stampede +setting=kl_random +lm_evals=gsm8k_instruct sampling.decoding_strategy=adaptive_small sampling.adaptive_mixture=0.65 lm_eval.gpu_id=$GPUID drafting_params.speculation_len=$SPEC_LEN timestep=$TIMESTEP seed=$SEED lm_eval.ckpt_path=$CKPT_PATH sampling.use_marginals=$MARGINAL_SAMPLING & 
