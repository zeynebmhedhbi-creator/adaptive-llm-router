#!/bin/bash
# Lance vLLM avec plusieurs modèles (Llama, Qwen, DeepSeek).
#
# vLLM ne sert nativement qu'UN modèle par processus. Pour en avoir 3
# disponibles simultanément (comme sur la slide 25 : GET /v1/models
# renvoie les 3), on lance 3 serveurs sur 3 ports différents.
#
# Sur un GPU unique (ex. Colab T4/A100), utilise plutôt --gpu-memory-utilization
# réduit sur chacun, ou lance-les l'un après l'autre selon tes besoins de test.

set -e

MODEL_LLAMA=${MODEL_LLAMA:-"meta-llama/Meta-Llama-3-8B-Instruct"}
MODEL_QWEN=${MODEL_QWEN:-"Qwen/Qwen2.5-7B-Instruct"}
MODEL_DEEPSEEK=${MODEL_DEEPSEEK:-"deepseek-ai/deepseek-coder-6.7b-instruct"}

# Utilisation mémoire GPU par processus (0.30 = 30% de la VRAM chacun, pour
# faire tenir les 3 modèles sur un seul GPU). Augmente cette valeur une fois
# la quantization activée (VRAM libérée) ou si tu as plus d'un GPU.
GPU_MEMORY_UTIL=${GPU_MEMORY_UTIL:-0.30}

# Quantization (AWQ ou GPTQ) : vide par défaut = comportement inchangé
# (modèles en fp16, comme avant). Pour l'activer, exporte QUANTIZATION=awq
# (ou gptq) ET pointe MODEL_LLAMA/MODEL_QWEN/MODEL_DEEPSEEK vers des
# variantes déjà quantifiées sur HuggingFace (ex. "...-AWQ") — vLLM ne
# quantifie pas un modèle fp16 à la volée avec ce flag, il attend des poids
# déjà quantifiés. Sans ça, --quantization sur un modèle fp16 échoue au
# chargement plutôt que d'économiser de la VRAM.
QUANTIZATION=${QUANTIZATION:-""}
QUANT_ARGS=()
if [ -n "$QUANTIZATION" ]; then
    QUANT_ARGS=(--quantization "$QUANTIZATION")
    echo "=== Quantization activée : $QUANTIZATION (assure-toi que les modèles ci-dessus sont bien des variantes $QUANTIZATION) ==="
fi

echo "=== Lancement du serveur vLLM : Llama sur le port 8001 (gpu-memory-utilization=$GPU_MEMORY_UTIL) ==="
python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_LLAMA" \
    --served-model-name llama-3-8b-instruct \
    --port 8001 \
    --gpu-memory-utilization "$GPU_MEMORY_UTIL" \
    --max-model-len 4096 \
    "${QUANT_ARGS[@]}" &

echo "=== Lancement du serveur vLLM : Qwen sur le port 8002 (gpu-memory-utilization=$GPU_MEMORY_UTIL) ==="
python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_QWEN" \
    --served-model-name qwen-2.5-7b-instruct \
    --port 8002 \
    --gpu-memory-utilization "$GPU_MEMORY_UTIL" \
    --max-model-len 4096 \
    "${QUANT_ARGS[@]}" &

echo "=== Lancement du serveur vLLM : DeepSeek sur le port 8003 (gpu-memory-utilization=$GPU_MEMORY_UTIL) ==="
python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_DEEPSEEK" \
    --served-model-name deepseek-coder-6.7b \
    --port 8003 \
    --gpu-memory-utilization "$GPU_MEMORY_UTIL" \
    --max-model-len 4096 \
    "${QUANT_ARGS[@]}" &

wait

# Preuve pour la slide 25 : vérifier que chaque serveur répond
#   curl http://localhost:8001/v1/models
#   curl http://localhost:8002/v1/models
#   curl http://localhost:8003/v1/models
