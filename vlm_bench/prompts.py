"""The two hazard-reasoning prompts sent for every frame window."""


def open_prompt(frame_count):
    return (
        "<role>You are a safety monitoring system for an open-pit mine site.</role>\n"
        f"<context>You are shown {frame_count} consecutive video frames in chronological "
        f"order (frame 1 = earliest, frame {frame_count} = most recent), taken a fraction "
        "of a second apart from a fixed camera. Treat them as a short motion sequence, "
        "not independent images.</context>\n"
        "<task>\n"
        "1. Is there a safety hazard present or developing across this sequence? Yes or no.\n"
        "2. If yes, what specific hazard, who is at risk, and how is it changing across the "
        "frames (e.g. closing distance, worsening, about to make contact)?\n"
        "3. How urgent is it?\n"
        "</task>\n"
        "<instructions>Be concise and cite what changes between frames, not just what's "
        "visible in one frame.</instructions>"
    )


def json_prompt(frame_count):
    return (
        "<role>You are a safety monitoring system for an open-pit mine site.</role>\n"
        f"<context>Analyse this sequence of {frame_count} consecutive video frames "
        f"(frame 1 = earliest, frame {frame_count} = most recent).</context>\n"
        "<output_format>\n"
        "Reply with ONLY a JSON object, no other text, matching exactly this schema:\n"
        '{"hazard_present": true|false, '
        '"hazard_probability": <float 0.0-1.0>, '
        '"hazard_type": "<one of: struck_by, caught_in_between, proximity_to_plant, '
        'fall_from_height, ppe_violation, vehicle_collision, none>", '
        '"persons_at_risk": <integer>, '
        '"equipment_involved": "<short description>", '
        '"trend": "<escalating|stable|de-escalating|unclear>", '
        '"severity": "<low|medium|high|critical>", '
        '"rationale": "<one sentence citing what changes across the frames>"}\n'
        "</output_format>\n"
        "<severity_guide>\n"
        "high: a worker is within reach of moving or rotating machinery and the distance is closing.\n"
        "critical: a worker is between machinery and a fixed structure, or is being struck or pinned, "
        "or contact is imminent.\n"
        "medium: a worker is near active machinery with no closing motion.\n"
        "low: no hazard.\n"
        "</severity_guide>\n"
        "<confidence_guide>\n"
        "hazard_probability is YOUR OWN calibrated estimate that hazard_present is true, not a "
        "restatement of hazard_present as 0.0 or 1.0. 0.5 means genuinely unsure; use the full "
        "range. It should agree with hazard_present (>=0.5 when true, <0.5 when false) but reflect "
        "how confident you actually are: a clear-cut case should be near 0.0 or 1.0, an ambiguous "
        "one nearer 0.5.\n"
        "</confidence_guide>"
    )


# (name, builder) pairs the benchmark runner iterates over, in order.
PROMPT_BUILDERS = [
    ("open", open_prompt),
    ("json", json_prompt),
]
