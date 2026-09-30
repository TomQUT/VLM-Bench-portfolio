"""The two hazard-reasoning prompts sent for every frame window: a free-text
one and a strict-JSON one. Both take the window size so the model knows how
many frames it's looking at.
"""


def open_prompt(frame_count):
    return (
        "You are a safety monitoring system for an open-pit mine site. "
        f"You are shown {frame_count} consecutive video frames in chronological order "
        f"(frame 1 = earliest, frame {frame_count} = most recent), taken a fraction of a "
        "second apart from a fixed camera. Treat them as a short motion sequence, not "
        "independent images.\n"
        "1. Is there a safety hazard present or developing across this sequence? Yes or no.\n"
        "2. If yes, what specific hazard, who is at risk, and how is it changing across the "
        "frames (e.g. closing distance, worsening, about to make contact)?\n"
        "3. How urgent is it?\n"
        "Be concise and cite what changes between frames, not just what's visible in one frame."
    )


def json_prompt(frame_count):
    return (
        "You are a safety monitoring system for an open-pit mine site. Analyse this sequence "
        f"of {frame_count} consecutive video frames (frame 1 = earliest, frame {frame_count} = "
        "most recent) and reply with ONLY a JSON object, no other text, matching exactly this "
        "schema:\n"
        '{"hazard_present": true|false, '
        '"hazard_type": "<one of: struck_by, caught_in_between, proximity_to_plant, '
        'fall_from_height, ppe_violation, vehicle_collision, none>", '
        '"persons_at_risk": <integer>, '
        '"equipment_involved": "<short description>", '
        '"trend": "<escalating|stable|de-escalating|unclear>", '
        '"severity": "<low|medium|high|critical>", '
        '"rationale": "<one sentence citing what changes across the frames>"}'
    )


# (name, builder) pairs the benchmark runner iterates over, in order.
PROMPT_BUILDERS = [
    ("open", open_prompt),
    ("json", json_prompt),
]
