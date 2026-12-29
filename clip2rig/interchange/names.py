"""The words of motion.json for the tracker's joints. A leaf module: the writers
of drawings and of the job's own .moho use it too."""

# Tracker joint -> (neutral joint name, bone that ends there). The tracker's
# names come from its first animal rig; no tool should have to know them.
HUMANOID = {
    "pelvis": ("hips", "hip"), "neck": ("neck", "spine"), "nose": ("head", "head"),
    **{f"{side}_{ours}": (f"{name}_{side[0].upper()}", f"{bone}_{side[0].upper()}")
       for side in ("left", "right") for ours, name, bone in (
           ("shoulder", "shoulder", "shoulder"), ("elbow", "elbow", "upper_arm"),
           ("front_paw", "wrist", "forearm"), ("hip", "hip", "hip"),
           ("knee", "knee", "thigh"), ("hind_paw", "ankle", "shin"))}}


def joint_name(joint):
    """The word motion.json and every file a person receives use for a tracker joint."""
    return HUMANOID.get(joint, (joint, None))[0]


def bone_name(joint):
    """The same for the bone ending there; a joint motion.json has no bone word for keeps its name."""
    name, bone = HUMANOID.get(joint, (joint, None))
    return bone or name


def moho_bone_name(joint, joints):
    """bone_name in a .moho, which also has the bone to the middle of the head: with
    no bone to the face it is the head."""
    return "head" if joint == "head_center" and "nose" not in joints else bone_name(joint)
