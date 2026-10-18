#!/bin/bash

set -e

echo "=================================================="

MODEL="meta-llama/Llama-2-13b-hf"
MODEL_SHORT="13b"
CACHE_DIR="${HF_CACHE_DIR:-/path/to/huggingface/hub}"
POPULATION_SIZE=100
MAX_GENERATIONS=100
MUTATION_RATE=0.05
CROSSOVER_RATE=1.0
CROSSOVER_TYPE="twopoint"
SELECTION_METHOD="top20"
TOP_PERCENT=0.5
MAX_PARAM_RATIO=1.0
FROM_ELITE_PARAM_RATIO=0.5
USE_ELITE_POOL=true
EVAL_SAMPLES=15
CALIBRATION_SAMPLES=128
CTX_LEN=1024
SEED=42

FROM_ELITE_PCT=$(awk "BEGIN {print int(${FROM_ELITE_PARAM_RATIO} * 100)}")
ELITE_SEED_POOL_PATH="elite_seed_pool_llama_${MODEL_SHORT}_${FROM_ELITE_PCT}.json"

LOOP_COUNTS=2
GPU_DEVICES="cuda:4"

PARAM_RATIO_PCT=$(awk "BEGIN {print int(${MAX_PARAM_RATIO} * 100)}")
LOG_DIR="logs/multi_loop_experiments_${MODEL_SHORT}_${PARAM_RATIO_PCT}_$(date +%Y%m%d_%H%M%S)"
mkdir -p ${LOG_DIR}

echo "  Model: ${MODEL}"
echo "  Target param ratio: ${MAX_PARAM_RATIO} (${PARAM_RATIO_PCT}%)"
echo "  Elite pool source: ${FROM_ELITE_PARAM_RATIO} (${FROM_ELITE_PCT}%)"
echo "  Elite pool file: ${ELITE_SEED_POOL_PATH}"
echo "  Loop counts: ${LOOP_COUNTS[@]}"
echo "  GPU devices: ${GPU_DEVICES[@]}"
echo "  Log directory: ${LOG_DIR}"
echo ""

TOP_PERCENT_INT=$(awk "BEGIN {print int(${TOP_PERCENT} * 100)}")

OUTPUT_DIR="Llama-2-13b-hf-genetic_loop${LOOP_COUNT}_p${POPULATION_SIZE}_g${MAX_GENERATIONS}_${CROSSOVER_TYPE}_${SELECTION_METHOD}${TOP_PERCENT_INT}_ratio${MAX_PARAM_RATIO}"

LOG_FILE="${LOG_DIR}/genetic_Llama-2-13b-hf_loop${LOOP_COUNT}_p${POPULATION_SIZE}_g${MAX_GENERATIONS}_${CROSSOVER_TYPE}_${SELECTION_METHOD}${TOP_PERCENT_INT}_sparse${PARAM_RATIO_PCT}_$(date +%Y%m%d_%H%M%S).log"

echo "$((i+1)): max_loop_count=${LOOP_COUNT}, GPU=${GPU_DEVICE}"
echo "   ${OUTPUT_DIR}"
echo "   ${LOG_FILE}"
echo ""

{
    echo "============================================================================"
    echo "🧬 Genetic Algorithm Pruning - Loop Count ${LOOP_COUNT} (LLaMA 2-13B)"
    echo "   GPU: ${GPU_DEVICE}"
    echo "   Target: ${MAX_PARAM_RATIO} param ratio (${PARAM_RATIO_PCT}%)"
    echo "   Elite from: ${FROM_ELITE_PARAM_RATIO} param ratio (${FROM_ELITE_PCT}%)"
    echo "   Started at: $(date)"
    echo "============================================================================"
    echo ""

    python end-to-end/main_genetic.py \
        --model ${MODEL} \
        --cache_dir ${CACHE_DIR} \
        --population_size ${POPULATION_SIZE} \
        --max_generations ${MAX_GENERATIONS} \
        --mutation_rate ${MUTATION_RATE} \
        --crossover_rate ${CROSSOVER_RATE} \
        --crossover_type ${CROSSOVER_TYPE} \
        --selection_method ${SELECTION_METHOD} \
        --top_percent ${TOP_PERCENT} \
        --max_param_ratio ${MAX_PARAM_RATIO} \
        --max_loop_count ${LOOP_COUNT} \
        --use_elite_pool ${USE_ELITE_POOL} \
        --elite_seed_pool_path ${ELITE_SEED_POOL_PATH} \
        --eval_samples ${EVAL_SAMPLES} \
        --calibration_samples ${CALIBRATION_SAMPLES} \
        --ctx_len ${CTX_LEN} \
        --device ${GPU_DEVICE} \
        --seed ${SEED} \
        --output_dir ${OUTPUT_DIR} \
        --checkpoint_interval 10 \
        2>&1 | tee ${LOG_FILE}

    echo ""
    echo "============================================================================"
    echo "✅ Loop Count ${LOOP_COUNT} Experiment Completed!"
    echo "   Finished at: $(date)"
    echo "   Best model saved to: ${OUTPUT_DIR}"
    echo "   Log saved to: ${LOG_FILE}"
    echo "============================================================================"

} &

echo $! >> ${LOG_DIR}/pids_${LOOP_COUNT}.txt
