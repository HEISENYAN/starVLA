import tensorflow_datasets as tfds
from lerobot.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
import numpy as np
#import tensorflow as tf
def get_dataset(in_dir, out_dir):
    import os
    import shutil
    try:
        shutil.rmtree(os.path.join(HF_LEROBOT_HOME, "coffeev2.1"))
    except:
        pass
    lerobot_dataset = LeRobotDataset.create(
        repo_id="coffeev2.1",
        robot_type="franka",  # 你的机器人类型
        fps=20,              # 帧率
        features={
            "observation.images.wrist_image": {
                "dtype": "video",
                "shape": (256,256,3),
                "names": [
                    "height",
                    "width",
                    "rgb"
                ],
                "info": {
                    "video.height": 256,
                    "video.width": 256,
                    "video.codec": "av1",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "video.fps": 20,
                    "video.channels": 3,
                    "has_audio": False
                }
            },
            "observation.images.image": {
                "dtype": "video",
                "shape": (256,256,3),
                "names": [
                    "height",
                    "width",
                    "rgb"
                ],
                "info": {
                    "video.height": 256,
                    "video.width": 256,
                    "video.codec": "av1",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "video.fps": 20,
                    "video.channels": 3,
                    "has_audio": False
                }
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (8,),
                "names": {
                    "motors": [
                        "x",
                        "y",
                        "z",
                        "axis_angle1",
                        "axis_angle2",
                        "axis_angle3",
                        "gripper",
                        "gripper"
                    ]
                }
            },
            "action": {
                "dtype": "float32",
                "shape": (7,),
                "names": {
                    "motors": [
                        "x",
                        "y",
                        "z",
                        "axis_angle1",
                        "axis_angle2",
                        "axis_angle3",
                        "gripper"
                    ]
                }
            }
        }
    )


    dataset = tfds.load(
        split="train",
        name="coffee:1.0.0",
        download=False,
        data_dir = in_dir)
    episodes = dataset.take(300)
    for episode_idx, episode in enumerate(episodes):
        #print(episode["episode_metadata"])
        steps = episode["steps"]
        for step in steps:
            wrist_images = step["observation"]["wrist_image"]
            front_images = step["observation"]["image"]
            states       = np.asarray(step["observation"]["state"])
            states = np.concatenate([states, states[6:7]])      # (8,)
            actions      = step["action"]                  # (7,)
            task = "coffee"
            lerobot_dataset.add_frame(
                {
                    "task":task,
                    "observation.images.wrist_image":np.asarray(wrist_images),
                    "observation.images.image":np.asarray(front_images), 
                    "observation.state":states,
                    "action":np.asarray(actions)
                }
            )
        # 添加一个 episode（自动生成 video + pkl）
        lerobot_dataset.save_episode()
        print(f'已经完成第{episode_idx}个episodes')


if __name__ == '__main__':
    in_dir = "../datasets/tensorflow_datasets"
    out_dir  = "./datasets/lerobot"
    
    get_dataset(in_dir, out_dir)
