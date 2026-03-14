"""
Ingest LightwheelAI/lightwheel_tasks - BeverageOrganization into Deeplake.

Creates 2 tables:
  - lightwheel_bevorg_episodes  (per-episode: metadata + replay video)
  - lightwheel_bevorg_frames    (per-frame: actions, states, ee_pose embeddings)

Data source:
  https://huggingface.co/datasets/LightwheelAI/lightwheel_tasks
  Subset: lightwheel_robocasa_tasks_g1_wbc/BeverageOrganization
"""

import json
import os
import logging
from pathlib import Path
from typing import Iterator, Dict, List, Any

import h5py
import numpy as np
from huggingface_hub import snapshot_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

HF_REPO    = "LightwheelAI/lightwheel_tasks"
SUBSET_DIR = "lightwheel_robocasa_tasks_g1_wbc/BeverageOrganization"
TABLE_EPISODES = "lightwheel_bevorg_episodes"
TABLE_FRAMES   = "lightwheel_bevorg_frames"

# Action dimension names (from env_args action_space_definition)
ACTION_NAMES = [
    "left_hand_state", "right_hand_state",
    "left_wrist_x", "left_wrist_y", "left_wrist_z",
    "left_wrist_qw", "left_wrist_qx", "left_wrist_qy", "left_wrist_qz",
    "right_wrist_x", "right_wrist_y", "right_wrist_z",
    "right_wrist_qw", "right_wrist_qx", "right_wrist_qy", "right_wrist_qz",
    "navigate_vel_x", "navigate_vel_y", "navigate_vel_z",
    "base_height_cmd", "torso_roll", "torso_pitch", "torso_yaw",
]


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_dataset() -> Path:
    cache = f"/tmp/lightwheel_bevorg"
    logger.info(f"Downloading {HF_REPO}/{SUBSET_DIR} ...")
    local_dir = snapshot_download(
        repo_id=HF_REPO,
        repo_type="dataset",
        local_dir=cache,
        allow_patterns=[f"{SUBSET_DIR}/**"],
    )
    return Path(local_dir) / SUBSET_DIR


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_episodes(subset_dir: Path) -> List[Path]:
    """Return sorted list of episode directories."""
    episodes = sorted([p for p in subset_dir.iterdir() if p.is_dir()])
    logger.info(f"Found {len(episodes)} episodes in {subset_dir}")
    return episodes


def load_episode_meta(ep_dir: Path) -> dict:
    """Parse running_args.json for language instruction and metadata."""
    args_path = ep_dir / "running_args.json"
    with open(args_path) as f:
        args = json.load(f)
    return {
        "episode_id": ep_dir.name,
        "task_name": args.get("task_name", "BeverageOrganization"),
        "instance_id": args.get("instance_id", 0),
    }


def load_hdf5_meta(hdf5_path: Path) -> dict:
    """Load episode-level metadata from HDF5."""
    with h5py.File(hdf5_path, "r") as f:
        data = f["data"]
        # env_args contains language instruction
        env_args_str = data.attrs.get("env_args", "{}")
        env_args = json.loads(env_args_str) if isinstance(env_args_str, str) else {}
        lang = env_args.get("lang", "Move the drinks to the dining counter.")
        total_frames = int(data.attrs.get("total", 0))

        # Get success from demo attrs
        demo_keys = list(data.keys())
        success = True
        for dk in demo_keys:
            success = bool(data[dk].attrs.get("success", True))

        return {
            "language": lang,
            "num_frames": total_frames,
            "success": success,
            "num_demos": len(demo_keys),
            "env_args": env_args_str if isinstance(env_args_str, str) else json.dumps(env_args),
        }


# ---------------------------------------------------------------------------
# Format: Episodes table
# ---------------------------------------------------------------------------

class LightwheelEpisodesFormat:
    def __init__(self, episodes: List[Path], batch_size: int = 5):
        self.episodes = episodes
        self.batch_size = batch_size

    def schema(self):
        return {"replay_video": "BINARY"}

    def pg_schema(self):
        return {"replay_video": "VIDEO"}

    def normalize(self) -> Iterator[Dict[str, List[Any]]]:
        batch: List[dict] = []

        for ep_dir in self.episodes:
            hdf5_path  = ep_dir / "trajectories.hdf5"
            video_path = ep_dir / "isaac_replay_state_product.mp4"

            if not hdf5_path.exists():
                logger.warning(f"Missing HDF5: {hdf5_path}")
                continue

            meta  = load_episode_meta(ep_dir)
            hmeta = load_hdf5_meta(hdf5_path)

            record = {
                "episode_id":  meta["episode_id"],
                "task_name":   meta["task_name"],
                "instance_id": meta["instance_id"],
                "language":    hmeta["language"],
                "num_frames":  hmeta["num_frames"],
                "success":     hmeta["success"],
                "replay_video": video_path.read_bytes() if video_path.exists() else b"",
            }
            batch.append(record)

            if len(batch) >= self.batch_size:
                logger.info(f"  Episodes batch: {batch[0]['episode_id']} .. {batch[-1]['episode_id']}")
                yield {k: [d[k] for d in batch] for k in batch[0]}
                batch = []

        if batch:
            yield {k: [d[k] for d in batch] for k in batch[0]}


# ---------------------------------------------------------------------------
# Format: Frames table
# ---------------------------------------------------------------------------

class LightwheelFramesFormat:
    def __init__(self, episodes: List[Path], batch_size: int = 1000):
        self.episodes = episodes
        self.batch_size = batch_size

    def schema(self):
        # All list[float] cols auto-infer as EMBEDDING
        return {}

    def pg_schema(self):
        return {}

    def normalize(self) -> Iterator[Dict[str, List[Any]]]:
        batch: List[dict] = []
        total_frames = 0

        for ep_dir in self.episodes:
            hdf5_path = ep_dir / "trajectories.hdf5"
            if not hdf5_path.exists():
                continue

            episode_id = ep_dir.name

            with h5py.File(hdf5_path, "r") as f:
                for demo_key in f["data"].keys():
                    demo = f["data"][demo_key]
                    actions = demo["actions"][()]                  # (T, 23)
                    obs     = demo["obs"]
                    ee_pose = obs["ee_pose"][()]                   # (T, 2, 7)
                    joint_pos = obs["joint_pos"][()]               # (T, 43)
                    joint_vel = obs["joint_vel"][()]               # (T, 43)
                    joint_pos_rel = obs["joint_pos_rel"][()]       # (T, 43)
                    T = actions.shape[0]

                    for t in range(T):
                        record = {
                            "episode_id":    episode_id,
                            "demo_key":      demo_key,
                            "frame_idx":     t,
                            # Actions (23-dim)
                            "action":        actions[t].tolist(),
                            # Named scalar actions for easy querying
                            **{f"act_{n}": float(actions[t, i])
                               for i, n in enumerate(ACTION_NAMES) if i < actions.shape[1]},
                            # End-effector poses
                            "ee_pose_left":  ee_pose[t, 0].tolist(),   # (7,)
                            "ee_pose_right": ee_pose[t, 1].tolist(),   # (7,)
                            # Joint state
                            "joint_pos":     joint_pos[t].tolist(),    # (43,)
                            "joint_vel":     joint_vel[t].tolist(),    # (43,)
                            "joint_pos_rel": joint_pos_rel[t].tolist(), # (43,)
                        }
                        batch.append(record)

                        if len(batch) >= self.batch_size:
                            total_frames += len(batch)
                            logger.info(f"  Frames committed: {total_frames}")
                            yield {k: [d[k] for d in batch] for k in batch[0]}
                            batch = []

        if batch:
            total_frames += len(batch)
            yield {k: [d[k] for d in batch] for k in batch[0]}

        logger.info(f"Total frames ingested: {total_frames}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    from deeplake import Client

    api_key = os.environ.get("DEEPLAKE_API_KEY")
    if not api_key:
        raise ValueError("DEEPLAKE_API_KEY not set")

    subset_dir = download_dataset()
    episodes   = get_episodes(subset_dir)

    client = Client(token=api_key)
    logger.info(f"Existing tables: {client.list_tables()}")

    # 1. Episodes table
    logger.info(f"Ingesting {TABLE_EPISODES} ({len(episodes)} episodes) ...")
    client.ingest(TABLE_EPISODES, format=LightwheelEpisodesFormat(episodes, batch_size=5))
    logger.info("Episodes table done.")

    # 2. Frames table
    logger.info(f"Ingesting {TABLE_FRAMES} ...")
    client.ingest(TABLE_FRAMES, format=LightwheelFramesFormat(episodes, batch_size=1000))
    logger.info("Frames table done.")

    # Verification
    logger.info("=== Verification ===")
    tables = client.list_tables()
    logger.info(f"All tables: {tables}")

    ep_count = client.query(f"SELECT COUNT(*) FROM {TABLE_EPISODES}")
    fr_count = client.query(f"SELECT COUNT(*) FROM {TABLE_FRAMES}")
    logger.info(f"Episodes: {ep_count[0]['count']}")
    logger.info(f"Frames:   {fr_count[0]['count']}")

    sample = client.query(
        f"SELECT episode_id, language, num_frames, success FROM {TABLE_EPISODES} LIMIT 3"
    )
    logger.info(f"Episode sample:\n{json.dumps(sample, indent=2)}")


if __name__ == "__main__":
    main()
