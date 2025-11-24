#!/bin/bash

your_ckpt=/opt/tiger/simplevla-rl/starVLA/playground/Checkpoints/Qwen-FAST-Bridge-RT-1/checkpoints/steps_10000_pytorch_model.pt
base_port=10093
# export DEBUG=true

python deployment/model_server/server_policy.py \
    --ckpt_path ${your_ckpt} \
    --port ${base_port} \
    --use_bf16

# pip install tyro matplotlib mediapy websockets msgpack
# pip install numpy==1.24.