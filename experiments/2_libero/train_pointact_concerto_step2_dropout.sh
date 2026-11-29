# Step 2 (warm-start): Semantic Point-Dropout (3D-only train augmentation) on top of Step 1
# (Language-Guided Window Pooling + Gated Point-to-VLM CA, stages 3,4).
# Fine-tunes from the Step 1 final checkpoint; Step 1 / baseline checkpoints are never overwritten.
# usage: bash experiments/2_libero/train_pointact_concerto_step2_dropout.sh experiments/2_libero/data_configs/data-libero-spatial-point-frontview.yaml
ulimit -u 2048

export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

export PYTHONPATH=$(pwd):$PYTHONPATH
export SCRATCH=${SCRATCH:-$(pwd)/storage}

GPUS=1
PER_DEVICE_BATCH_SIZE=16

# Build accelerate arguments based on GPU count
if [ $GPUS -eq 1 ]; then
    echo "Single GPU mode"
    ACCELERATE_ARGS="--num_processes 1 --num_machines 1"
elif [ $GPUS -gt 1 ] && [ $NUM_NODES -eq 1 ]; then
    echo "Multi-GPU single node mode"
    ACCELERATE_ARGS="--multi_gpu --num_processes ${GPUS} --num_machines 1 --machine_rank 0"
else
    echo "Multi-GPU multi-node mode"
    ACCELERATE_ARGS="--multi_gpu --num_processes ${GPUS} --num_machines ${NUM_NODES} --machine_rank ${SLURM_NODEID}  --main_process_ip ${MASTER_ADDR} --main_process_port ${MASTER_PORT}"
fi

# datasets
dataset=$1 # experiments/2_libero/data_configs/data-libero-spatial-point-frontview.yaml
dataset_name=$(basename ${dataset%.*})-rot6d-image.frontview

# hparams (warm-start fine-tuning from Step 1: low lr)
lr=1e-5
mlr=1e-5
vlr=1e-5

chunk_size=16
epoch=6
save_steps=2000

# warm-start checkpoint (Step 1: langpool + gated point CA, VLM frozen) -- read only
step1_dir=$SCRATCH/datasets/PointAct_exprs/libero/pointact/VLAEncDec3DWithActionRegressionModel-concerto-${dataset_name}_ck${chunk_size}_lr2e-5_gpu${GPUS}_bs16_epoch10_langpool_pointca-freeze.vlm
model_name_or_path=${step1_dir}/checkpoint-final-17040
if [ ! -d "${model_name_or_path}" ]; then
    echo "Warm-start checkpoint not found: ${model_name_or_path}"; exit 1
fi

run_name=${dataset_name}_ck${chunk_size}_lr${lr}_gpu${GPUS}_bs${PER_DEVICE_BATCH_SIZE}_epoch${epoch}_langpool_pointca_pdrop

# dedicated output dir (never the baseline one)
output_dir=$SCRATCH/datasets/PointAct_exprs/libero/pointact/VLAEncDec3DWithActionRegressionModel-concerto-${run_name}-freeze.vlm

# Determine TF32 support
TF32_SUPPORT="False"
COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)
MAJOR=$(echo $COMPUTE_CAP | cut -d. -f1)
echo "GPU Compute Capability: $COMPUTE_CAP"
# Check if Ampere or newer (compute capability >= 8.0)
if [ "$MAJOR" -ge 8 ]; then
    TF32_SUPPORT="True"
fi
echo "TF32_SUPPORT: $TF32_SUPPORT"


accelerate launch $ACCELERATE_ARGS scripts/train.py \
    --model_class VLAEncDec3DWithActionRegressionModel \
    --output_dir ${output_dir} \
    ${model_name_or_path:+--model-name-or-path $model_name_or_path} \
    --vlm-name-or-path Qwen/Qwen2.5-VL-3B-Instruct \
    --data-path ${dataset} \
    --chunk-size ${chunk_size} \
    --dataloader-num-workers 8 \
    --freeze-vision-tower True \
    --freeze-llm True \
    --freeze-merger True \
    --bf16 True \
    --tf32 ${TF32_SUPPORT} \
    --fp16 False \
    --num-train-epochs ${epoch} \
    --per-device-train-batch-size ${PER_DEVICE_BATCH_SIZE} \
    --gradient-accumulation-steps 2 \
    --learning-rate ${lr} \
    --merger-lr ${mlr} \
    --vision-lr ${vlr} \
    --weight-decay 0.1 \
    --warmup-steps 0.03 \
    --lr-scheduler-type cosine \
    --gradient-checkpointing True \
    --save-strategy steps \
    --logging-steps 10 \
    --save-steps ${save_steps} \
    --save-total-limit 2 \
    --run-name ${run_name} \
    --attn-implementation flash_attention_2 \
    --log_level info \
    --report-to tensorboard \
    --color_aug True \
    --max_grad_norm 3 \
    --use_robot_state True \
    --ctx_embed_size 512 \
    --ptv3_backend concerto \
    --ptv3_patch_size 1024 \
    --ptv3_enc_mode True \
    --ptv3_enc_channels 64 128 256 512 768 \
    --ptv3_enc_depths 3 3 3 12 3 \
    --ptv3_enc_num_head 4 8 16 32 48 \
    --ptv3_input_channels 6 \
    --action_regression_loss l2 \
    --regression_head_heatmap_temp 0.1 \
    --action_head_pos_center zero \
    --ptv3_apply_point_ca True \
    --use_lang_window_pool True \
    --use_gated_point_ca True \
    --point_ca_stages 3 4 \
    --use_semantic_point_dropout True \
    --point_dropout_prob 0.4 \
    --point_dropout_radius_min 0.04 \
    --point_dropout_radius_max 0.10 \
    --point_dropout_num_spheres 2 \
    --point_jitter_std 0.006
# NB: no --ptv3_init_ckpt_file here: it would overwrite the warm-start weights with the pretrained Concerto.
