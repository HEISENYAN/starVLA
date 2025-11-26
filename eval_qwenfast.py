#!/usr/bin/env python3
"""
Roll out PI0FAST on LIBERO / mimicgen tasks and evaluate success rate.

- 使用 robomimic/mimicgen 环境
- 使用 agentview_image -> 转成 pi0fast 所需的 base_0_rgb 输入
- policy: PI0FASTPolicy(select_action)，输出 [B, T, action_dim]
- 只用前 7 维作为 env.action
- 支持保存视频，统计成功率 / 平均长度
"""

import random
import argparse
import json
import os
import re
from typing import Dict, Any
import numpy as np
import torch

import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.obs_utils as ObsUtils
from robomimic.config import config_factory
import mimicgen.envs.robosuite  # noqa: F401

from PIL import Image
import imageio
import pickle
import xml.etree.ElementTree as ET

# ====== 你原来的 PI0FAST 推理依赖 ======
from pi0 import PI0FASTPolicy
from lerobot.configs.policies import PreTrainedConfig


# -----------------------------
# Env helpers
# -----------------------------

def _create_env(cfg):
    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=cfg.train.data)
    shape_meta = FileUtils.get_shape_metadata_from_dataset(
        dataset_path=cfg.train.data,
        all_obs_keys=cfg.all_obs_keys,
        verbose=False,
    )
    if cfg.experiment.env is not None:
        env_meta["env_name"] = cfg.experiment.env
    env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta,
        env_name=env_meta["env_name"],
        render=False,
        render_offscreen=True,
        use_image_obs=shape_meta["use_images"],
        use_depth_obs=shape_meta["use_depths"],
    )
    return EnvUtils.wrap_env_from_config(env, config=cfg)


def _pick_agent_image(
    obs: Dict[str, Any],
    crop_ratio: float = 0.0  # 中心裁剪比例
) -> np.ndarray:
    if "agentview_image" not in obs:
        raise KeyError("Observation does not contain 'agentview_image'")
    img = obs["agentview_image"]

    # [C,H,W] -> [H,W,C]
    if img.ndim == 3 and img.shape[0] in (1, 3):
        img = np.transpose(img, (1, 2, 0))

    # 归一化到 uint8
    if img.dtype != np.uint8:
        img = (img * 255.0).clip(0, 255).astype(np.uint8)

    # 单通道扩展到三通道
    if img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)

    # 中心裁剪
    if 0 < crop_ratio < 1:
        h, w, _ = img.shape
        new_h = int(h * crop_ratio)
        new_w = int(w * crop_ratio)
        top = (h - new_h) // 2
        left = (w - new_w) // 2
        cropped = img[top:top+new_h, left:left+new_w]
        img = np.array(Image.fromarray(cropped).resize((w, h), Image.BICUBIC))

    return img


# -----------------------------
# Gripper post-processing (保留接口，需要的话可以再打开)
# -----------------------------

def normalize_gripper_action(action: np.ndarray, binarize: bool = True) -> np.ndarray:
    """Normalize gripper action from [0,1] to [-1,+1] on the last dim, optional binarization."""
    normalized_action = action.copy()
    orig_low, orig_high = 0.0, 1.0
    normalized_action[..., -1] = 2 * (normalized_action[..., -1] - orig_low) / (orig_high - orig_low) - 1
    if binarize:
        normalized_action[..., -1] = np.sign(normalized_action[..., -1])
    return normalized_action


def unnormalize_gripper_action(action: np.ndarray, binarize: bool = True) -> np.ndarray:
    """
    Unnormalize gripper action from [-1,+1] back to [0,1] on the last dim, optional binarization.
    """
    unnormalized_action = action.copy()
    orig_low, orig_high = 0.0, 1.0
    unnormalized_action[..., -1] = (unnormalized_action[..., -1] + 1) * (orig_high - orig_low) / 2 + orig_low
    if binarize:
        unnormalized_action[..., -1] = (unnormalized_action[..., -1] >= 0.5).astype(float)
    return unnormalized_action


def invert_gripper_action(action: np.ndarray) -> np.ndarray:
    """Flip the sign of the gripper action (last dimension)."""
    inverted_action = action.copy()
    inverted_action[..., -1] = inverted_action[..., -1] * -1.0
    return inverted_action


# -----------------------------
# 构造 PI0FAST 需要的 observation
# -----------------------------

def build_pi_observation(
    env_obs: Dict[str, Any],
    device: torch.device,
    prompt: str,
    image_key: str = "base_0_rgb",
    image_size: int = 224,
) -> Dict[str, Any]:
    """
    从 robomimic env 的 obs 构造 PI0FASTPolicy.select_action 需要的 obs:
    {
        "image": { "base_0_rgb": (B,3,224,224) uint8 tensor },
        "prompt": [str]
    }
    """
    img = _pick_agent_image(env_obs)  # H,W,C uint8
    pil_img = Image.fromarray(img).convert("RGB")
    pil_img = pil_img.resize((image_size, image_size), Image.BILINEAR)
    arr = np.array(pil_img)  # (H,W,3), uint8

    # (1,3,224,224) uint8 tensor
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.uint8)

    obs = {
        "image": {
            image_key: tensor,
        },
        "prompt": [prompt],
    }
    return obs


# -----------------------------
# 修改材质的 helper（你原来的 add_material_look）
# -----------------------------

def add_material_look(xml_str: str) -> str:
    root = ET.fromstring(xml_str)

    # 改成哑光浅绿色材质
    for m in root.findall('.//asset/material'):
        if m.get('name') in ('base_redwood_mat',):
            m.set('rgba', '0.3 0.8 0.3 1')   # 浅绿色
            m.set('specular', '0.1')        # 哑光
            m.set('shininess', '0.05')
            m.set('texuniform', 'true')
            m.set('texrepeat', '2 2')
            m.set('reflectance', '0.1')

    # 隐藏碰撞 geom，避免盖住可视几何
    for g in root.findall('.//worldbody//geom'):
        n = g.get('name', '')
        if n.startswith('base_') and not n.endswith('_vis'):
            g.set('rgba', '0 0 0 0')

    return ET.tostring(root, encoding='unicode')


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser()
    # coffee stack_three three_piece_assembly square
    parser.add_argument("--task", type=str, default="coffee")  # square stack_three
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--chunk", type=int, default=8)  # pi0fast 通常是 8 步 chunk
    parser.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_video", default=True)
    parser.add_argument("--video_dir", type=str, default="./debug/pi_fast_eval")

    # ====== PI0FAST 相关路径 ======
    parser.add_argument(
        "--pi_base_model_dir",
        type=str,
        default="/home/tiger/.cache/openpi/openpi-assets/checkpoints/pi0_fast_base_pytorch"
    )
    parser.add_argument(
        "--pi_ckpt",
        type=str,
        default="/mnt/hdfs/zhufangqi/checkpoints/SimpleVLA-RL/iclr_rebuttal/pifast/coffee/pi0_fast_epoch=09_step=80000.ckpt"
    )

    args = parser.parse_args()

    # robomimic env config
    args.env_config = f"/mnt/hdfs/zhufangqi/datasets/mimicgen/core_train_configs/bc_rnn_image_ds_{args.task}_D0_seed_101.json"

    args.task_description = f'What action should the robot take to {args.task}?'

    # 每个任务的最大步数
    if args.task == "coffee":
        args.max_steps = 256
    elif args.task == "stack_three":
        args.max_steps = 320
    elif args.task == "three_piece_assembly":
        args.max_steps = 384
    elif args.task == "square":
        args.max_steps = 184
    else:
        args.max_steps = 256  # fallback

    # --- Load env config (robomimic) ---
    ext_cfg = json.load(open(args.env_config, "r"))
    cfg = config_factory(ext_cfg["algo_name"])
    with cfg.values_unlocked():
        cfg.update(ext_cfg)
    cfg.lock()

    ObsUtils.initialize_obs_utils_with_config(cfg)

    # --- Seed & device ---
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)

    # --- 构建 PI0FAST policy ---
    print(f"[INFO] Loading PI0FAST base model from: {args.pi_base_model_dir}")
    config = PreTrainedConfig.from_pretrained(args.pi_base_model_dir)
    config.device = args.device
    config.freeze_vision_encoder = False
    policy = PI0FASTPolicy(config)

    print(f"[INFO] Loading PI0FAST checkpoint: {args.pi_ckpt}")
    ckpt = torch.load(args.pi_ckpt, map_location="cpu")["state_dict"]
    pi_params = {k.replace("policy.", ""): v for k, v in ckpt.items()}
    policy.load_state_dict(pi_params, strict=True)
    policy.to(device)
    policy.eval()

    # --- Reset states（你原本用的 reset_to + xml 修改） ---
    with open(f'/opt/tiger/simplevla-rl/verl/utils/dataset/{args.task}_d0_states.pkl', 'rb') as f:
        reset_states = pickle.load(f)

    dataset_statistics_path = "/mnt/hdfs/zhufangqi/datasets/mimicgen/iclr2025/tensorflow_datasets/coffee_d0_300_demos/1.0.0/dataset_statistics_6303dab9eb5d686d303ac2f4341e5b3b9929337e318abe05b2ae57ba1953d64f.json"
    with open(dataset_statistics_path, 'r') as f:   
        dataset_statistics = json.load(f)
    action_q01 = np.array(dataset_statistics['action']['q01'])
    action_q99 = np.array(dataset_statistics['action']['q99'])

    # --- Rollout episodes ---
    successes = 0
    lengths = []
    os.makedirs(args.video_dir, exist_ok=True)

    first_images = []

    for ep in range(args.runs):
        env = _create_env(cfg)

        # 用采样好的 reset states
        obs = env.reset_to(reset_states[ep])

        # 让机械臂先静止若干步
        for _ in range(10):
            obs, reward, done, info = env.step(np.zeros(7))

        first_image = (obs['agentview_image'] * 255.0).clip(0, 255).astype(np.uint8).transpose(1, 2, 0)
        first_images.append(first_image)

        frames = []
        ep_len = 0
        success = False

        while ep_len < args.max_steps:
            # from openpi_pytorch.pi0.mimicgen_dataset import MimicgenIterDataset
            # iter_dataset = iter(MimicgenIterDataset().get_dataset())
            # mse_list = []
            # for i in range(10):
            #     actions = next(iter_dataset)['action']
            #     actions_norm = torch.from_numpy(actions).to(torch.float32)
            #     batch_tokens = policy.fast_tokenizer_wrapper(actions_norm)
            #     decode_actions = policy.decode_actions_with_fast(batch_tokens['input_ids'], time_horizon=8, action_dim=7)
            #     decode_actions = torch.from_numpy(decode_actions)
            #     mse = torch.mean(torch.abs(decode_actions - actions_norm))
            #     mse_list.append(mse.item())
            # print(np.mean(mse_list))


            # 1) 构造 pi0fast 的 observation
            with torch.no_grad():
                pi_obs = build_pi_observation(
                    env_obs=obs,
                    device=device,
                    prompt=args.task_description,
                    image_key="base_0_rgb",
                    image_size=224,
                )
                # 2) PI0FAST 选 action chunk
                #    返回形状: [B, T, action_dim]，B=1
                action_chunk = policy.select_action(pi_obs)  # torch tensor
                action_chunk = action_chunk[0]  # [T, action_dim]

            actions = action_chunk.detach().cpu().numpy()

            # actions = actions * (action_q99 - action_q01) + action_q01
            actions = ((actions + 1) / 2) * (action_q99 - action_q01) + action_q01

            # 4) （可选）对抓手做 normalize / invert 等处理
            #    目前直接 env.step(actions)，你可以按需要打开下面的代码：
            #
            # actions = normalize_gripper_action(actions, binarize=True)
            # actions = invert_gripper_action(actions)

            # 5) 在环境中用整个 chunk rollout
            for action in actions:
                if args.save_video:
                    frames.append(_pick_agent_image(obs))

                obs, reward, done, info = env.step(action)

                if reward > 0.0:
                    success = True

                ep_len += 1
                if done or ep_len >= args.max_steps:
                    break

            if done or ep_len >= args.max_steps:
                break

        # 保存视频
        if args.save_video and len(frames) > 0:
            frames.append(_pick_agent_image(obs))
            out_path = os.path.join(args.video_dir, f"{args.task}_rollout_{ep+1:02d}_{success}.mp4")
            imageio.mimsave(out_path, frames, fps=20)
            print(f"Saved video -> {out_path}")

        lengths.append(ep_len)
        successes += int(success)
        print(f"[Episode {ep+1:02d}] len={ep_len}, success={success}")

        env.env.close()

    success_rate = successes / max(1, args.runs)
    print("\n=============================")
    print(f"Episodes: {args.runs}")
    print(f"Successes: {successes}")
    print(f"Success Rate: {success_rate*100:.1f}%")
    print(f"Avg Length: {np.mean(lengths):.1f} ± {np.std(lengths):.1f}")

    out_json = os.path.join(args.video_dir, f"pi_fast_{args.task}_eval.json")
    with open(out_json, "w") as f:
        json.dump({
            "episodes": args.runs,
            "successes": successes,
            "success_rate": success_rate,
            "avg_len": float(np.mean(lengths)) if lengths else 0.0,
            "std_len": float(np.std(lengths)) if lengths else 0.0,
            "chunk": args.chunk,
            "max_steps": args.max_steps,
            "pi_ckpt": args.pi_ckpt,
            "pi_base_model_dir": args.pi_base_model_dir,
            "env_config": args.env_config,
            "task": args.task,
        }, f, indent=2)
    print(f"Saved summary -> {out_json}")


if __name__ == "__main__":
    main()
