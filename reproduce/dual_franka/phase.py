"""Instruction text and gripper-event segmentation for per-block imitation."""
ROW_X = (-.085, 0., .085)
ROW_Y = -.15
RGB = ('red', 'green', 'blue')
RECIPE = 'sequential_rgb_short_horizon'


def instruction(phase, arm):
    color = RGB[phase]
    return f'Use the {arm} arm to pick up the {color} block and place it in its slot in the red, green, blue row.'


def demo_segments(qpos, arms, np):
    thresholds = qpos[:, [7, 15]] < .3
    closing = np.argwhere(thresholds[1:] & ~thresholds[:-1]) + [1, 0]
    opening = np.argwhere((qpos[1:, [7, 15]] > .8) & (qpos[:-1, [7, 15]] <= .8)) + [1, 0]
    if len(closing) != 3 or len(opening) != 3 or list(closing[:, 1]) != list(arms):
        raise ValueError('Expected three expert grasp and release events in color order')
    if not np.array_equal(closing[:, 1], opening[:, 1]) or np.any(closing[:, 0] >= opening[:, 0]):
        raise ValueError('A release precedes its grasp or uses another arm')
    # The demonstration raises the wrist and then begins the next approach.
    stops = [int(frame)+13 for frame in opening[:2, 0]] + [len(qpos)-1]
    return list(zip([0, *stops[:2]], stops, closing[:, 0], opening[:, 0]))
