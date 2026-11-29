# Step 1 v2 — Phase 2 (Joint fine-tuning, backbone unfrozen, VLM frozen, Option B: NO Semantic Point-Dropout).
# Warm-starts from Phase 1 final checkpoint (checkpoint-final-1704) with differential AdamW:
#   backbone: lr=2e-5, wd=0.1  |  new modules (lang_pool + point_ca): lr=3e-4, wd=0.0
# Saves 1 clean checkpoint per epoch (save_steps=1704, save_total_limit=3) for TensorBoard monitoring / early stop.
# usage: bash experiments/2_libero/train_pointact_concerto_step1v2_p2_joint.sh experiments/2_libero/data_configs/data-libero-spatial-point-frontview.yaml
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

# hparams (Phase 2 joint fine-tuning: differential LR & WD)
lr=2e-5
mlr=2e-5
vlr=2e-5
new_lr=3e-4

chunk_size=16
epoch=6
save_steps=1704

# warm-start checkpoint (Phase 1 warm-up final checkpoint) -- read only
p1_dir=$SCRATCH/datasets/PointAct_exprs/libero/pointact/VLAEncDec3DWithActionRegressionModel-concerto-${dataset_name}_ck${chunk_size}_lr1e-3_gpu${GPUS}_bs${PER_DEVICE_BATCH_SIZE}_epoch1_step1v2_p1_warmup-freeze.vlm
model_name_or_path=${p1_dir}/checkpoint-final-1704
if [ ! -d "${model_name_or_path}" ]; then
    echo "Phase 1 checkpoint not found: ${model_name_or_path}"; exit 1
fi

run_name=${dataset_name}_ck${chunk_size}_lr${lr}_new${new_lr}_gpu${GPUS}_bs${PER_DEVICE_BATCH_SIZE}_epoch${epoch}_step1v2_p2_joint

# dedicated output dir (never overwrites Phase 1 or baseline)
output_dir=$SCRATCH/datasets/PointAct_exprs/libero/pointact/VLAEncDec3DWithActionRegressionModel-concerto-${run_name}-freeze.vlm

# Determine TF32 support
TF32_SUPPORT="False"
COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)
MAJOR=$(echo $COMPUTE_CAP | cut -d. -f1)
echo "GPU Compute Capability: $COMPUTE_CAP"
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
    --freeze_backbone_for_new_modules False \
    --bf16 True \
    --tf32 ${TF32_SUPPORT} \
    --fp16 False \
    --num-train-epochs ${epoch} \
    --per-device-train-batch-size ${PER_DEVICE_BATCH_SIZE} \
    --gradient-accumulation-steps 2 \
    --learning-rate ${lr} \
    --merger-lr ${mlr} \
    --vision-lr ${vlr} \
    --new_modules_lr ${new_lr} \
    --new_modules_weight_decay 0.0 \
    --weight-decay 0.1 \
    --warmup-steps 0.03 \
    --lr-scheduler-type cosine \
    --gradient-checkpointing True \
    --save-strategy steps \
    --logging-steps 50 \
    --save-steps ${save_steps} \
    --save-total-limit 3 \
    --run-name ${run_name} \
    --attn-implementation flash_attention_2 \
    --log_level info \
    --report-to tensorboard \
    --color_aug True \
    --use_semantic_point_dropout False \
    --max_grad_norm 3 \
    --use_robot_state True \
    --ctx_embed_size 512 \
    --ptv3_backend concerto \
    --ptv3_patch_size 1024 \
    --ptv3_enc_patch_size 128 64 32 16 32 \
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
    --lang_pool_v2 True \
    --use_gated_point_ca True \
    --point_ca_stages 3 4 \
    --point_ca_gate_init 0.10
