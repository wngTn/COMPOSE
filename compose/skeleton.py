"""Joint conventions, skeleton topology, camera presets, and bone-length priors."""


JOINT_CONVENTIONS: dict[str, list[tuple[int, int]]] = {
    "panoptic": [
        (0, 1),
        (0, 2),
        (0, 3),
        (3, 4),
        (4, 5),
        (0, 9),
        (9, 10),
        (10, 11),
        (2, 6),
        (2, 12),
        (6, 7),
        (7, 8),
        (12, 13),
        (13, 14),
    ],
    "coco": [
        (0, 1),
        (0, 2),
        (1, 2),
        (1, 3),
        (2, 4),
        (3, 5),
        (4, 6),
        (5, 7),
        (7, 9),
        (6, 8),
        (8, 10),
        (5, 11),
        (11, 13),
        (13, 15),
        (6, 12),
        (12, 14),
        (14, 16),
        (5, 6),
        (11, 12),
    ],
}

# Shelf and Campus share a 14-joint limb topology; MM-OR reuses the 15-joint
# panoptic skeleton. Registered so visualization / evaluation can look up limbs
# by dataset name without a silent empty-limb fallback.
_SHELF_CAMPUS_LIMBS: list[tuple[int, int]] = [
    (1, 0), (2, 1), (3, 4), (4, 5), (3, 2), (7, 6), (8, 7),
    (9, 10), (10, 11), (8, 2), (9, 3), (12, 8), (12, 9), (13, 12),
]
JOINT_CONVENTIONS["shelf"] = _SHELF_CAMPUS_LIMBS
JOINT_CONVENTIONS["campus"] = _SHELF_CAMPUS_LIMBS
JOINT_CONVENTIONS["mm_or"] = JOINT_CONVENTIONS["panoptic"]

KEYPOINT_INFO = {
    "panoptic": {
        0: dict(name="neck", id=0, color=[51, 153, 255], type="upper", swap=""),
        1: dict(name="nose", id=1, color=[51, 153, 255], type="upper", swap=""),
        2: dict(name="mid_hip", id=2, color=[0, 255, 0], type="lower", swap=""),
        3: dict(name="left_shoulder", id=3, color=[0, 255, 0], type="upper", swap="right_shoulder"),
        4: dict(name="left_elbow", id=4, color=[0, 255, 0], type="upper", swap="right_elbow"),
        5: dict(name="left_wrist", id=5, color=[0, 255, 0], type="upper", swap="right_wrist"),
        6: dict(name="left_hip", id=6, color=[0, 255, 0], type="lower", swap="right_hip"),
        7: dict(name="left_knee", id=7, color=[0, 255, 0], type="lower", swap="right_knee"),
        8: dict(name="left_ankle", id=8, color=[0, 255, 0], type="lower", swap="right_ankle"),
        9: dict(name="right_shoulder", id=9, color=[255, 128, 0], type="upper", swap="left_shoulder"),
        10: dict(name="right_elbow", id=10, color=[255, 128, 0], type="upper", swap="left_elbow"),
        11: dict(name="right_wrist", id=11, color=[255, 128, 0], type="upper", swap="left_wrist"),
        12: dict(name="right_hip", id=12, color=[255, 128, 0], type="lower", swap="left_hip"),
        13: dict(name="right_knee", id=13, color=[255, 128, 0], type="lower", swap="left_knee"),
        14: dict(name="right_ankle", id=14, color=[255, 128, 0], type="lower", swap="left_ankle"),
    },
    "coco": {
        0: dict(name="nose", id=0, color=[51, 153, 255], type="upper", swap=""),
        1: dict(name="left_eye", id=1, color=[51, 153, 255], type="upper", swap="right_eye"),
        2: dict(name="right_eye", id=2, color=[51, 153, 255], type="upper", swap="left_eye"),
        3: dict(name="left_ear", id=3, color=[51, 153, 255], type="upper", swap="right_ear"),
        4: dict(name="right_ear", id=4, color=[51, 153, 255], type="upper", swap="left_ear"),
        5: dict(name="left_shoulder", id=5, color=[0, 255, 0], type="upper", swap="right_shoulder"),
        6: dict(name="right_shoulder", id=6, color=[255, 128, 0], type="upper", swap="left_shoulder"),
        7: dict(name="left_elbow", id=7, color=[0, 255, 0], type="upper", swap="right_elbow"),
        8: dict(name="right_elbow", id=8, color=[255, 128, 0], type="upper", swap="left_elbow"),
        9: dict(name="left_wrist", id=9, color=[0, 255, 0], type="upper", swap="right_wrist"),
        10: dict(name="right_wrist", id=10, color=[255, 128, 0], type="upper", swap="left_wrist"),
        11: dict(name="left_hip", id=11, color=[0, 255, 0], type="lower", swap="right_hip"),
        12: dict(name="right_hip", id=12, color=[255, 128, 0], type="lower", swap="left_hip"),
        13: dict(name="left_knee", id=13, color=[0, 255, 0], type="lower", swap="right_knee"),
        14: dict(name="right_knee", id=14, color=[255, 128, 0], type="lower", swap="left_knee"),
        15: dict(name="left_ankle", id=15, color=[0, 255, 0], type="lower", swap="right_ankle"),
        16: dict(name="right_ankle", id=16, color=[255, 128, 0], type="lower", swap="left_ankle"),
    },
    "campus": {
        0: dict(name="right_ankle", id=0, color=[255, 128, 0], type="lower", swap="left_ankle"),
        1: dict(name="right_knee", id=1, color=[255, 128, 0], type="lower", swap="left_knee"),
        2: dict(name="right_hip", id=2, color=[255, 128, 0], type="lower", swap="left_hip"),
        3: dict(name="left_hip", id=3, color=[0, 255, 0], type="lower", swap="right_hip"),
        4: dict(name="left_knee", id=4, color=[0, 255, 0], type="lower", swap="right_knee"),
        5: dict(name="left_ankle", id=5, color=[0, 255, 0], type="lower", swap="right_ankle"),
        6: dict(name="right_wrist", id=6, color=[255, 128, 0], type="upper", swap="left_wrist"),
        7: dict(name="right_elbow", id=7, color=[255, 128, 0], type="upper", swap="left_elbow"),
        8: dict(name="right_shoulder", id=8, color=[255, 128, 0], type="upper", swap="left_shoulder"),
        9: dict(name="left_shoulder", id=9, color=[0, 255, 0], type="upper", swap="right_shoulder"),
        10: dict(name="left_elbow", id=10, color=[0, 255, 0], type="upper", swap="right_elbow"),
        11: dict(name="left_wrist", id=11, color=[0, 255, 0], type="upper", swap="right_wrist"),
        12: dict(name="bottom_head", id=12, color=[51, 153, 255], type="upper", swap=""),
        13: dict(name="top_head", id=13, color=[51, 153, 255], type="upper", swap=""),
    },
    "shelf": {
        0: dict(name="right_ankle", id=0, color=[255, 128, 0], type="lower", swap="left_ankle"),
        1: dict(name="right_knee", id=1, color=[255, 128, 0], type="lower", swap="left_knee"),
        2: dict(name="right_hip", id=2, color=[255, 128, 0], type="lower", swap="left_hip"),
        3: dict(name="left_hip", id=3, color=[0, 255, 0], type="lower", swap="right_hip"),
        4: dict(name="left_knee", id=4, color=[0, 255, 0], type="lower", swap="right_knee"),
        5: dict(name="left_ankle", id=5, color=[0, 255, 0], type="lower", swap="right_ankle"),
        6: dict(name="right_wrist", id=6, color=[255, 128, 0], type="upper", swap="left_wrist"),
        7: dict(name="right_elbow", id=7, color=[255, 128, 0], type="upper", swap="left_elbow"),
        8: dict(name="right_shoulder", id=8, color=[255, 128, 0], type="upper", swap="left_shoulder"),
        9: dict(name="left_shoulder", id=9, color=[0, 255, 0], type="upper", swap="right_shoulder"),
        10: dict(name="left_elbow", id=10, color=[0, 255, 0], type="upper", swap="right_elbow"),
        11: dict(name="left_wrist", id=11, color=[0, 255, 0], type="upper", swap="right_wrist"),
        12: dict(name="bottom_head", id=12, color=[51, 153, 255], type="upper", swap=""),
        13: dict(name="top_head", id=13, color=[51, 153, 255], type="upper", swap=""),
    },
    "mm_or": { # same as panoptic
        0: dict(name="neck", id=0, color=[51, 153, 255], type="upper", swap=""),
        1: dict(name="nose", id=1, color=[51, 153, 255], type="upper", swap=""),
        2: dict(name="mid_hip", id=2, color=[0, 255, 0], type="lower", swap=""),
        3: dict(name="left_shoulder", id=3, color=[0, 255, 0], type="upper", swap="right_shoulder"),
        4: dict(name="left_elbow", id=4, color=[0, 255, 0], type="upper", swap="right_elbow"),
        5: dict(name="left_wrist", id=5, color=[0, 255, 0], type="upper", swap="right_wrist"),
        6: dict(name="left_hip", id=6, color=[0, 255, 0], type="lower", swap="right_hip"),
        7: dict(name="left_knee", id=7, color=[0, 255, 0], type="lower", swap="right_knee"),
        8: dict(name="left_ankle", id=8, color=[0, 255, 0], type="lower", swap="right_ankle"),
        9: dict(name="right_shoulder", id=9, color=[255, 128, 0], type="upper", swap="left_shoulder"),
        10: dict(name="right_elbow", id=10, color=[255, 128, 0], type="upper", swap="left_elbow"),
        11: dict(name="right_wrist", id=11, color=[255, 128, 0], type="upper", swap="left_wrist"),
        12: dict(name="right_hip", id=12, color=[255, 128, 0], type="lower", swap="left_hip"),
        13: dict(name="right_knee", id=13, color=[255, 128, 0], type="lower", swap="left_knee"),
        14: dict(name="right_ankle", id=14, color=[255, 128, 0], type="lower", swap="left_ankle"),
    },
}

SKELETON_INFO = {
    "panoptic": {
        # --- Head & Neck ---
        # (0, 1) | 239.0994 | 21.4246
        0: dict(link=("nose", "neck"), id=0, color=[51, 153, 255], mean=239.0994, std=21.4246),
        # --- Shoulders (Clavicles) ---
        # High Z-scores detected (systematic offset in keypoint definition).
        # Relaxing STD from ~14mm to 45mm to accommodate prediction variance.
        1: dict(link=("neck", "left_shoulder"), id=1, color=[0, 255, 0], mean=163.7494, std=45.0000),
        2: dict(link=("neck", "right_shoulder"), id=2, color=[255, 128, 0], mean=163.6601, std=45.0000),
        # --- Arms ---
        # (3, 4) | 270.2705 | 22.1400
        3: dict(link=("left_shoulder", "left_elbow"), id=3, color=[0, 255, 0], mean=270.2705, std=22.1400),
        # (9, 10) | 275.8651 | 23.2205
        4: dict(link=("right_shoulder", "right_elbow"), id=4, color=[255, 128, 0], mean=275.8651, std=23.2205),
        # (4, 5) | 234.7036 | 28.8417
        5: dict(link=("left_elbow", "left_wrist"), id=5, color=[0, 255, 0], mean=234.7036, std=28.8417),
        # (10, 11) | 236.2475 | 24.5372
        6: dict(link=("right_elbow", "right_wrist"), id=6, color=[255, 128, 0], mean=236.2475, std=24.5372),
        # --- Legs ---
        # (7, 8) | 381.2065 | 36.0775
        7: dict(link=("left_ankle", "left_knee"), id=7, color=[0, 255, 0], mean=381.2065, std=36.0775),
        # (6, 7) | 383.4786 | 25.0108
        8: dict(link=("left_knee", "left_hip"), id=8, color=[0, 255, 0], mean=383.4786, std=25.0108),
        # (13, 14) | 381.6285 | 33.2953
        9: dict(link=("right_ankle", "right_knee"), id=9, color=[255, 128, 0], mean=381.6285, std=33.2953),
        # (12, 13) | 388.6202 | 30.0957
        10: dict(link=("right_knee", "right_hip"), id=10, color=[255, 128, 0], mean=388.6202, std=30.0957),
        # --- Hips & Torso ---
        # (2, 6) | 104.0389 | 8.6003
        11: dict(link=("mid_hip", "left_hip"), id=11, color=[0, 255, 0], mean=104.0389, std=8.6003),
        # (2, 12) | 104.1686 | 17.0171
        12: dict(link=("mid_hip", "right_hip"), id=12, color=[255, 128, 0], mean=104.1686, std=17.0171),
        # --- Spine ---
        # Relaxing Torso (Index 13) slightly as Z-scores were ~5.0.
        # (0, 2) | 507.4331 | 48.8318 -> Relaxed std to 80.0
        13: dict(link=("mid_hip", "neck"), id=13, color=[51, 153, 255], mean=507.4331, std=80.0000),
    },
    "campus": {
        # 0: right_ankle -> right_knee | Table Index (1, 0)
        0: dict(link=("right_ankle", "right_knee"), id=0, color=[255, 128, 0], mean=455.7302, std=29.7887),
        # 1: right_knee -> right_hip | Table Index (2, 1)
        1: dict(link=("right_knee", "right_hip"), id=1, color=[255, 128, 0], mean=448.6274, std=43.7518),
        # 2: left_hip -> left_knee | Table Index (3, 4)
        2: dict(link=("left_hip", "left_knee"), id=2, color=[0, 255, 0], mean=439.2921, std=42.3366),
        # 3: left_knee -> left_ankle | Table Index (4, 5)
        3: dict(link=("left_knee", "left_ankle"), id=3, color=[0, 255, 0], mean=468.9776, std=36.0622),
        # 4: right_hip -> left_hip | Table Index (3, 2)
        4: dict(link=("right_hip", "left_hip"), id=4, color=[51, 153, 255], mean=213.1888, std=28.7003),
        # 5: right_wrist -> right_elbow | Table Index (7, 6)
        5: dict(link=("right_wrist", "right_elbow"), id=5, color=[255, 128, 0], mean=299.0551, std=64.7242),
        # 6: right_elbow -> right_shoulder | Table Index (8, 7)
        6: dict(link=("right_elbow", "right_shoulder"), id=6, color=[255, 128, 0], mean=334.2639, std=39.1762),
        # 7: left_shoulder -> left_elbow | Table Index (9, 10)
        7: dict(link=("left_shoulder", "left_elbow"), id=7, color=[0, 255, 0], mean=328.2070, std=47.0259),
        # 8: left_elbow -> left_wrist | Table Index (10, 11)
        8: dict(link=("left_elbow", "left_wrist"), id=8, color=[0, 255, 0], mean=288.8403, std=56.9613),
        # 9: right_hip -> right_shoulder | Table Index (8, 2)
        9: dict(link=("right_hip", "right_shoulder"), id=9, color=[255, 128, 0], mean=652.3549, std=69.0225),
        # 10: left_hip -> left_shoulder | Table Index (9, 3)
        10: dict(link=("left_hip", "left_shoulder"), id=10, color=[0, 255, 0], mean=657.7887, std=70.4995),
        # 11: right_shoulder -> bottom_head | Table Index (12, 8)
        11: dict(link=("right_shoulder", "bottom_head"), id=11, color=[255, 128, 0], mean=189.6254, std=24.2607),
        # 12: left_shoulder -> bottom_head | Table Index (12, 9)
        12: dict(link=("left_shoulder", "bottom_head"), id=12, color=[0, 255, 0], mean=197.3906, std=17.4256),
        # 13: bottom_head -> top_head | Table Index (13, 12)
        13: dict(link=("bottom_head", "top_head"), id=13, color=[51, 153, 255], mean=265.5409, std=26.8756),
    },
    "shelf": {
        # 0: right_ankle -> right_knee | Table Index (1, 0)
        0: dict(link=("right_ankle", "right_knee"), id=0, color=[255, 128, 0], mean=389.6704, std=28.8285),
        # 1: right_knee -> right_hip | Table Index (2, 1)
        1: dict(link=("right_knee", "right_hip"), id=1, color=[255, 128, 0], mean=381.0596, std=29.2054),
        # 2: left_hip -> left_knee | Table Index (3, 4)
        2: dict(link=("left_hip", "left_knee"), id=2, color=[0, 255, 0], mean=387.7613, std=27.1697),
        # 3: left_knee -> left_ankle | Table Index (4, 5)
        3: dict(link=("left_knee", "left_ankle"), id=3, color=[0, 255, 0], mean=396.0153, std=23.1979),
        # 4: right_hip -> left_hip | Table Index (3, 2)
        4: dict(link=("right_hip", "left_hip"), id=4, color=[51, 153, 255], mean=229.9629, std=24.1900),
        # 5: right_wrist -> right_elbow | Table Index (7, 6)
        5: dict(link=("right_wrist", "right_elbow"), id=5, color=[255, 128, 0], mean=263.5240, std=44.5687),
        # 6: right_elbow -> right_shoulder | Table Index (8, 7)
        6: dict(link=("right_elbow", "right_shoulder"), id=6, color=[255, 128, 0], mean=284.6032, std=27.8729),
        # 7: left_shoulder -> left_elbow | Table Index (9, 10)
        7: dict(link=("left_shoulder", "left_elbow"), id=7, color=[0, 255, 0], mean=280.4649, std=18.9359),
        # 8: left_elbow -> left_wrist | Table Index (10, 11)
        8: dict(link=("left_elbow", "left_wrist"), id=8, color=[0, 255, 0], mean=259.1860, std=34.4045),
        # 9: right_hip -> right_shoulder | Table Index (8, 2)
        9: dict(link=("right_hip", "right_shoulder"), id=9, color=[255, 128, 0], mean=577.1766, std=24.3045),
        # 10: left_hip -> left_shoulder | Table Index (9, 3)
        10: dict(link=("left_hip", "left_shoulder"), id=10, color=[0, 255, 0], mean=574.5221, std=22.2362),
        # 11: right_shoulder -> bottom_head | Table Index (12, 8)
        11: dict(link=("right_shoulder", "bottom_head"), id=11, color=[255, 128, 0], mean=223.5728, std=20.4179),
        # 12: left_shoulder -> bottom_head | Table Index (12, 9)
        12: dict(link=("left_shoulder", "bottom_head"), id=12, color=[0, 255, 0], mean=223.0306, std=16.3414),
        # 13: bottom_head -> top_head | Table Index (13, 12)
        13: dict(link=("bottom_head", "top_head"), id=13, color=[51, 153, 255], mean=192.5282, std=33.3035),
    },
    "mm_or": {
        # --- Head & Neck ---
        # (0, 1) | 239.0994 | 21.4246
        0: dict(link=("nose", "neck"), id=0, color=[51, 153, 255], mean=239.0994, std=21.4246),
        # --- Shoulders (Clavicles) ---
        # High Z-scores detected (systematic offset in keypoint definition).
        # Relaxing STD from ~14mm to 45mm to accommodate prediction variance.
        1: dict(link=("neck", "left_shoulder"), id=1, color=[0, 255, 0], mean=163.7494, std=45.0000),
        2: dict(link=("neck", "right_shoulder"), id=2, color=[255, 128, 0], mean=163.6601, std=45.0000),
        # --- Arms ---
        # (3, 4) | 270.2705 | 22.1400
        3: dict(link=("left_shoulder", "left_elbow"), id=3, color=[0, 255, 0], mean=270.2705, std=22.1400),
        # (9, 10) | 275.8651 | 23.2205
        4: dict(link=("right_shoulder", "right_elbow"), id=4, color=[255, 128, 0], mean=275.8651, std=23.2205),
        # (4, 5) | 234.7036 | 28.8417
        5: dict(link=("left_elbow", "left_wrist"), id=5, color=[0, 255, 0], mean=234.7036, std=28.8417),
        # (10, 11) | 236.2475 | 24.5372
        6: dict(link=("right_elbow", "right_wrist"), id=6, color=[255, 128, 0], mean=236.2475, std=24.5372),
        # --- Legs ---
        # (7, 8) | 381.2065 | 36.0775
        7: dict(link=("left_ankle", "left_knee"), id=7, color=[0, 255, 0], mean=381.2065, std=36.0775),
        # (6, 7) | 383.4786 | 25.0108
        8: dict(link=("left_knee", "left_hip"), id=8, color=[0, 255, 0], mean=383.4786, std=25.0108),
        # (13, 14) | 381.6285 | 33.2953
        9: dict(link=("right_ankle", "right_knee"), id=9, color=[255, 128, 0], mean=381.6285, std=33.2953),
        # (12, 13) | 388.6202 | 30.0957
        10: dict(link=("right_knee", "right_hip"), id=10, color=[255, 128, 0], mean=388.6202, std=30.0957),
        # --- Hips & Torso ---
        # (2, 6) | 104.0389 | 8.6003
        11: dict(link=("mid_hip", "left_hip"), id=11, color=[0, 255, 0], mean=104.0389, std=8.6003),
        # (2, 12) | 104.1686 | 17.0171
        12: dict(link=("mid_hip", "right_hip"), id=12, color=[255, 128, 0], mean=104.1686, std=17.0171),
        # --- Spine ---
        # Relaxing Torso (Index 13) slightly as Z-scores were ~5.0.
        # (0, 2) | 507.4331 | 48.8318 -> Relaxed std to 80.0
        13: dict(link=("mid_hip", "neck"), id=13, color=[51, 153, 255], mean=507.4331, std=80.0000),
    },
}

# Camera configurations per dataset
PANOPTIC_CAM_CONFIGURATIONS = {
    "CMU0": [(0, 3), (0, 6), (0, 12), (0, 13), (0, 23)],
    "CMU0(3)": [(0, 3), (0, 6), (0, 12)],
    "CMU0(4)": [(0, 3), (0, 6), (0, 12), (0, 13)],
    "CMU0(6)": [(0, 3), (0, 6), (0, 12), (0, 13), (0, 23), (0, 10)],
    "CMU0(7)": [(0, 3), (0, 6), (0, 12), (0, 13), (0, 23), (0, 10), (0, 16)],
    "CMU0(8)": [(0, 3), (0, 6), (0, 12), (0, 13), (0, 23), (0, 10), (0, 16), (0, 18)],
    "CMU0(9)": [(0, 3), (0, 6), (0, 12), (0, 13), (0, 23), (0, 10), (0, 16), (0, 18), (0, 19)],
    "CMU0(10)": [(0, 3), (0, 6), (0, 12), (0, 13), (0, 23), (0, 10), (0, 16), (0, 18), (0, 19), (0, 22)],
    "CMU1": [(0, 1), (0, 2), (0, 3), (0, 4), (0, 6), (0, 7), (0, 10)],
    "CMU2": [(0, 12), (0, 16), (0, 18), (0, 19), (0, 22), (0, 23), (0, 30)],
    "CMU3": [(0, 10), (0, 12), (0, 16), (0, 18)],
    "CMU4": [(0, 6), (0, 7), (0, 10), (0, 12)],
}

SHELF_CAM_CONFIGURATIONS = {"Shelf5": [0, 1, 2, 3, 4]}

CAMPUS_CAM_CONFIGURATIONS = {"Campus3": [0, 1, 2]}

MM_OR_CAM_CONFIGURATIONS = {"MMOR5": [1, 2, 3, 4, 5]}

# Unified lookup: dataset name -> {config name -> camera list}
CAMERA_CONFIGURATIONS: dict[str, dict[str, list]] = {
    "panoptic": PANOPTIC_CAM_CONFIGURATIONS,
    "shelf": SHELF_CAM_CONFIGURATIONS,
    "campus": CAMPUS_CAM_CONFIGURATIONS,
    "mm_or": MM_OR_CAM_CONFIGURATIONS,
}

# Flat lookup: config name -> camera list (all names must be unique across datasets)
_FLAT_CAMERA_CONFIGURATIONS: dict[str, list] = {
    name: cams
    for dataset_configs in CAMERA_CONFIGURATIONS.values()
    for name, cams in dataset_configs.items()
}


def resolve_camera_config(camera_config: str, dataset: str | None = None) -> list:
    """Resolve a camera configuration name to a list of cameras.

    Args:
        camera_config: Name of a camera configuration (e.g., "CMU0", "Shelf5").
        dataset: Optional dataset name to restrict lookup (e.g., "panoptic").

    Returns:
        List of camera identifiers (tuples for Panoptic, ints for others).

    Raises:
        ValueError: If the configuration name is not found.
    """
    if dataset and dataset in CAMERA_CONFIGURATIONS:
        dataset_configs = CAMERA_CONFIGURATIONS[dataset]
        if camera_config in dataset_configs:
            return list(dataset_configs[camera_config])

    if camera_config in _FLAT_CAMERA_CONFIGURATIONS:
        return list(_FLAT_CAMERA_CONFIGURATIONS[camera_config])

    available = list(_FLAT_CAMERA_CONFIGURATIONS.keys())
    raise ValueError(
        f"Unknown camera configuration '{camera_config}'. "
        f"Available configurations: {available}"
    )


# Per-skeleton bone-length-gate parameters, tuned from each dataset's
# training-set bone-length distribution. A negative sigma_threshold bypasses
# the gate (used for Shelf/Campus, whose bone-length stats are too loose to gate on).
FILTER_DEFAULTS: dict[str, dict[str, float]] = {
    "panoptic": {"k": 8, "sigma_threshold": 3.5, "min_checkable_limbs": 4, "min_conf": 0.3},
    "mm_or":    {"k": 10, "sigma_threshold": 4.5, "min_checkable_limbs": 8, "min_conf": 0.3},
    "shelf":    {"k": 3, "sigma_threshold": -1.0, "min_checkable_limbs": 3, "min_conf": 0.1},
    "campus":   {"k": 3, "sigma_threshold": -1.0, "min_checkable_limbs": 3, "min_conf": 0.1},
}

# Tolerance band (in standard deviations) around each bone's mean length when
# clamping limbs along the kinematic tree, plus a small std floor.
RECTIFY_Z_THRESHOLD = 2.5
STD_EPS = 1e-6

# Kinematic trees for limb-length rectification: ordered (parent, child, link_id)
# edges rooted at the hip. link_id indexes the per-skeleton SKELETON_INFO stats
# (or the synthetic-head dict, for the COCO-input tree).

# 15-keypoint Panoptic skeleton, rooted at mid-hip (also reused for MM-OR).
_PANOPTIC_TREE = [
    ("mid_hip", "neck", 13),
    ("neck", "nose", 0),
    ("neck", "left_shoulder", 1),
    ("neck", "right_shoulder", 2),
    ("left_shoulder", "left_elbow", 3),
    ("left_elbow", "left_wrist", 5),
    ("right_shoulder", "right_elbow", 4),
    ("right_elbow", "right_wrist", 6),
    ("mid_hip", "left_hip", 11),
    ("mid_hip", "right_hip", 12),
    ("left_hip", "left_knee", 8),
    ("left_knee", "left_ankle", 7),
    ("right_hip", "right_knee", 10),
    ("right_knee", "right_ankle", 9),
]

# Panoptic-format poses scored against Shelf/Campus stats, rooted at right-hip.
# 'neck' maps to Shelf's bottom-head, 'nose' to Shelf's top-head; 'mid_hip' is
# excluded (Shelf/Campus use a box torso with no mid-hip link).
_SHELF_CAMPUS_PANOPTIC_TREE = [
    ("right_hip", "right_knee", 1),
    ("right_knee", "right_ankle", 0),
    ("right_hip", "left_hip", 4),
    ("left_hip", "left_knee", 2),
    ("left_knee", "left_ankle", 3),
    ("right_hip", "right_shoulder", 9),
    ("left_hip", "left_shoulder", 10),
    ("right_shoulder", "right_elbow", 6),
    ("right_elbow", "right_wrist", 5),
    ("left_shoulder", "left_elbow", 7),
    ("left_elbow", "left_wrist", 8),
    ("right_shoulder", "neck", 11),
    ("neck", "nose", 13),
]

# 17-keypoint COCO-input poses scored against Shelf/Campus stats, rooted at
# right-hip. Head links use synthetic priors (no Shelf/Campus stats exist).
_COCO_NAME_TO_IDX = {
    "nose": 0, "l_eye": 1, "r_eye": 2, "l_ear": 3, "r_ear": 4,
    "l_sho": 5, "r_sho": 6, "l_elb": 7, "r_elb": 8, "l_wri": 9, "r_wri": 10,
    "l_hip": 11, "r_hip": 12, "l_knee": 13, "r_knee": 14, "l_ank": 15, "r_ank": 16,
}
_SYNTHETIC_HEAD_STATS = {
    "sho_to_nose": {"mean": 250.0, "std": 50.0},
    "nose_to_eye": {"mean": 35.0, "std": 15.0},
    "eye_to_ear": {"mean": 75.0, "std": 20.0},
}
_COCO_SHELF_TREE = [
    ("r_hip", "l_hip", 4),
    ("r_hip", "r_knee", 1),
    ("r_hip", "r_sho", 9),
    ("l_hip", "l_knee", 2),
    ("l_knee", "l_ank", 3),
    ("r_knee", "r_ank", 0),
    ("l_hip", "l_sho", 10),
    ("r_sho", "r_elb", 6),
    ("r_elb", "r_wri", 5),
    ("l_sho", "l_elb", 7),
    ("l_elb", "l_wri", 8),
    ("r_sho", "nose", "sho_to_nose"),
    ("nose", "r_eye", "nose_to_eye"),
    ("nose", "l_eye", "nose_to_eye"),
    ("r_eye", "r_ear", "eye_to_ear"),
    ("l_eye", "l_ear", "eye_to_ear"),
]


def _panoptic_name_to_idx() -> dict[str, int]:
    kp_info = KEYPOINT_INFO["panoptic"]
    return {kp_info[i]["name"]: i for i in range(len(kp_info))}


def build_gate_links(skeleton_type: str):
    """Per-bone ``(idx_a, idx_b, means, stds)`` lists for the bone-length gate."""
    kp_info = KEYPOINT_INFO[skeleton_type]
    name_to_idx = {kp_info[i]["name"]: i for i in range(len(kp_info))}
    idx_a, idx_b, means, stds = [], [], [], []
    for info in SKELETON_INFO[skeleton_type].values():
        a_name, b_name = info["link"]
        idx_a.append(name_to_idx[a_name])
        idx_b.append(name_to_idx[b_name])
        means.append(info["mean"])
        stds.append(info["std"])
    return idx_a, idx_b, means, stds


def _compile_tree(tree_def, name_to_idx, link_stats):
    """Compile (parent, child, link_id) edges into per-BFS-level slices.

    Limbs at the same kinematic-tree depth are independent (their parents are
    finalised by the previous level), so they are grouped to allow one
    vectorised clamp per level. Returns ``(parents, children, means, stds,
    level_slices)`` where the first four are flat lists ordered by ascending
    level and ``level_slices`` is a list of ``(start, end)`` index ranges.
    """
    edges: list[tuple[int, int, float, float]] = []
    for p_name, c_name, link_id in tree_def:
        p_idx = name_to_idx[p_name]
        c_idx = name_to_idx[c_name]
        if link_id in link_stats:
            m, s = link_stats[link_id]["mean"], link_stats[link_id]["std"]
        else:
            m, s = 0.0, 1e6  # High variance = no rectification
        edges.append((p_idx, c_idx, m, s))

    # BFS-assign each edge to a tree level by parent depth.
    parents = {p for p, _, _, _ in edges}
    children = {c for _, c, _, _ in edges}
    roots = parents - children
    depth: dict[int, int] = {r: 0 for r in roots}
    remaining = list(edges)
    edge_level: list[int] = [-1] * len(edges)
    while remaining:
        still: list[tuple[int, int, float, float]] = []
        for idx, (p, c, m, s) in enumerate(edges):
            if edge_level[idx] >= 0:
                continue
            if p in depth:
                edge_level[idx] = depth[p]
                depth[c] = depth[p] + 1
            else:
                still.append((p, c, m, s))
        if len(still) == len(remaining):
            raise RuntimeError("Tree definition has a cycle or disconnected limb")
        remaining = still

    # Reorder edges by ascending level so each level is a contiguous slice.
    order = sorted(range(len(edges)), key=lambda i: edge_level[i])
    edges_sorted = [edges[i] for i in order]
    levels_sorted = [edge_level[i] for i in order]

    t_p = [e[0] for e in edges_sorted]
    t_c = [e[1] for e in edges_sorted]
    t_m = [e[2] for e in edges_sorted]
    t_s = [e[3] for e in edges_sorted]

    # CSR-style offsets: limbs[level_offsets[L]:level_offsets[L+1]] are at level L.
    num_levels = (max(levels_sorted) + 1) if levels_sorted else 0
    level_offsets = [0] * (num_levels + 1)
    for level in levels_sorted:
        level_offsets[level + 1] += 1
    for i in range(1, len(level_offsets)):
        level_offsets[i] += level_offsets[i - 1]
    level_slices = [(level_offsets[level], level_offsets[level + 1]) for level in range(num_levels)]

    return t_p, t_c, t_m, t_s, level_slices


def build_rectifier_tree(skeleton_type_source: str, skeleton_type_target: str):
    """Compiled rectifier tree ``(parents, children, means, stds, level_slices)``.

    ``skeleton_type_target`` selects the dataset's bone-length stats and tree;
    ``skeleton_type_source`` selects the keypoint layout the poses arrive in.
    """
    link_stats = dict(SKELETON_INFO[skeleton_type_target])

    if skeleton_type_target in ("panoptic", "mm_or"):
        # The panoptic/mm_or gate and rectifier index poses with panoptic joint
        # ids and do not convert the input layout, so the poses must already be
        # in the 15-joint panoptic order. Refuse a mismatched source convention
        # loudly rather than silently scoring the wrong joints.
        if skeleton_type_source not in ("panoptic", "mm_or"):
            raise ValueError(
                f"AnatomicalFilter target '{skeleton_type_target}' requires poses in the "
                f"15-joint panoptic layout, but the 2D-detection convention is "
                f"'{skeleton_type_source}'. Supply panoptic-convention detections, or add a "
                f"'{skeleton_type_source}'-input rectifier tree."
            )
        return _compile_tree(_PANOPTIC_TREE, _panoptic_name_to_idx(), link_stats)

    if skeleton_type_target in ("shelf", "campus"):
        if skeleton_type_source == "panoptic":
            return _compile_tree(_SHELF_CAMPUS_PANOPTIC_TREE, _panoptic_name_to_idx(), link_stats)
        if skeleton_type_source == "coco":
            return _compile_tree(_COCO_SHELF_TREE, _COCO_NAME_TO_IDX, {**link_stats, **_SYNTHETIC_HEAD_STATS})
        raise ValueError(f"Unsupported 2D convention '{skeleton_type_source}' for target '{skeleton_type_target}'")

    raise ValueError(f"Unknown skeleton type: {skeleton_type_target}")