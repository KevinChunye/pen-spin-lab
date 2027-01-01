"""The 365-byte pen-spinning policy, written so that a person can read it.

Same behaviour as 365b.py in github.com/Trinkle23897/beating-neural-nets.
Think of a flip-book with 8 pages. Each page is one hand pose. The program
looks at the falling pen once, picks the page to open first, and then keeps
flipping at a fixed speed. It never looks at the pen again.
"""

import math

TICKS_PER_POSE = 6  # one tick is 20 ms, so each pose is held for 120 ms
POSES = 8
LOOP = POSES * TICKS_PER_POSE  # 48 ticks, just under one second

# Target angle of each joint in radians, one column per pose.
JOINT_ANGLES = {
    # joint               pose 0  pose 1  pose 2  pose 3  pose 4  pose 5  pose 6  pose 7
    "index roll1":   [ 1.358,  0.980,  0.266,  0.882,  0.196, -0.224,  0.784,  0.616],
    "index yaw":     [ 0.322,  0.434,  1.022,  0.084, -0.042, -0.350, -0.168,  0.182],
    "index roll2":   [-0.154, -0.714, -0.252, -0.574, -1.064, -0.252, -0.546, -0.616],
    "index roll3":   [-0.602, -0.770, -0.560, -0.098, -0.280, -0.224, -0.644, -0.630],
    "little pitch":  [ 0.126,  0.518,  0.126,  0.028, -0.896, -0.224, -0.378, -0.168],
    "little roll1":  [-0.476, -0.574, -0.644, -0.756, -0.630, -0.714, -0.644, -0.588],
    "little yaw":    [-0.686, -0.364,  0.210,  0.406, -0.070, -0.084, -0.014, -0.448],
    "little roll2":  [ 0.392, -0.686, -0.840, -0.588, -0.182, -0.784, -0.728, -0.434],
    "little roll3":  [-0.700, -0.812, -0.392, -0.294, -0.476, -0.210, -0.504, -0.518],
    "middle roll1":  [ 1.372,  0.742,  0.798,  0.728,  0.322,  0.028,  0.252,  0.616],
    "middle yaw":    [ 0.322,  0.364, -0.042,  0.070,  0.252, -0.140, -0.042, -0.350],
    "middle roll2":  [-0.098, -0.966, -0.672, -0.672, -0.294, -0.420, -0.644, -0.210],
    "middle roll3":  [-0.798, -0.938, -0.462, -0.532, -0.560, -0.070, -0.406, -0.042],
    "ring roll1":    [ 0.602,  0.350, -0.070,  0.574,  0.868,  0.812,  0.686, -0.042],
    "ring yaw":      [ 0.014, -0.434,  0.028,  0.000,  0.168,  0.336,  0.448,  0.154],
    "ring roll2":    [-0.308, -0.560, -1.512, -0.448, -0.532, -0.140, -0.532, -0.630],
    "ring roll3":    [-0.364, -0.770, -0.672, -0.392, -0.350, -0.518, -0.364, -0.574],
    "thumb pitch":   [-0.896, -0.686, -0.910, -1.036, -0.896, -0.448, -1.610, -1.428],
    "thumb roll":    [-0.756, -0.028, -0.112, -0.938, -0.588, -0.504, -0.392, -0.630],
    "thumb yaw1":    [ 0.784,  0.518,  0.168,  0.700,  0.224,  0.168,  0.854,  0.574],
    "thumb yaw2":    [-0.266, -0.742,  0.238,  0.056, -0.182, -0.532, -0.952, -0.140],
    "thumb yaw3":    [-1.274,  0.014,  0.140,  0.042,  0.168, -0.924, -1.778, -1.386],
}


def first_tick(eye):
    """Choose where in the loop to start, from one look at the falling pen."""
    height = eye[2]  # how far the pen is above the palm (squashed by a tanh)
    angle = math.atan2(eye[4], eye[3])  # which way the pen points, seen from the palm

    # A higher pen lands later, so start earlier in the loop.
    # Half a turn of the pen equals one full loop, because both ends look the same.
    return 18.299 - 139.94 * height - 15.278875 * angle


def play(eye):
    start = first_tick(eye)
    loop = []
    for tick in range(LOOP):
        pose = int((start + tick) % LOOP / TICKS_PER_POSE)
        loop.append([angles[pose] for angles in JOINT_ANGLES.values()])
    return [], loop
