"""Select scene names for training and annotated local offline evaluation."""


def select_nuscenes_scene_names(version, stage, split_scenes):
    # Local mode=test on trainval reports the annotated official val scenes.
    # Official v1.0-test remains distinct and does not provide dynamic labels.
    mapping = {
        "v1.0-mini": {"train": "mini_train", "val": "mini_val", "test": "mini_val"},
        "v1.0-trainval": {"train": "train", "val": "val", "test": "val"},
        "v1.0-test": {"test": "test"},
    }
    if version not in mapping:
        raise ValueError(f"Unsupported nuScenes version: {version}")
    if stage not in mapping[version]:
        raise ValueError(f"Unsupported nuScenes stage {stage!r} for {version}")
    return set(split_scenes[mapping[version][stage]])
