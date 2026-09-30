# Which VLM Sees the Hazard?

## Latency and reasoning quality of four locally-deployed vision-language models on a mining caught-in/between sequence

**EGH490 — local model triage**
**Date of run:** 19 August 2026
**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM
**Runtime:** ollama 0.32.13
**Settings:** temperature 0, seed 42, models pre-warmed before timing

---

## Executive summary

Four locally-installed vision-language models were evaluated on five consecutive frames of a caught-in/between near-miss at an open-pit face. Each model answered the same two prompts per frame: one open-ended hazard question and one constrained to a JSON schema. All 40 runs completed without error in 21.1 minutes.

**Recommendation: `qwen3.5:4b` with the JSON prompt.** It is the only configuration that both identifies the genuine hazard on all five frames and returns in under ten seconds.

The headline risk finding is that the fastest model is the least safe. `gemma4:e2b` answers in 3.3 seconds and reports *no hazard present* on four of the five frames, including frames in which the worker is cornered against the rock face with a loader auger at head height.

| Model | Mean latency (JSON prompt) | Hazards found | Verdict |
|---|---|---|---|
| `qwen3.5:4b` | 9.9 s | 5 / 5 | **Recommended** |
| `minicpm-v4.6` | 11.7 s | 5 / 5 | Detects, but reasoning is shallow |
| `gemma4:e2b` | 3.3 s | 1 / 5 | Unsafe — misses the hazard |
| `qwen3-vl:4b` | 46.8 s | 5 / 5 | Too slow for real-time use |

---

## 1. Method

### 1.1 Test material

Five frames (`frame-004.png` through `frame-008.png`, 1280 × 720 PNG) drawn consecutively from a single video of an open-pit mine or quarry. The scene contains:

- a large articulated haul truck or loader occupying the left of frame, carrying a helical auger or screw attachment extended at approximately head height;
- one worker on foot in orange hi-visibility coveralls, yellow hard hat, gloves and boots;
- a vertical concrete and rock face immediately behind the worker.

Across the sequence the machine attachment advances toward the worker, who retreats to the right and is finally pinned against the face in `frame-008` with hands raised defensively.

### 1.2 Ground truth

Established by manual inspection of all five frames:

| Attribute | Value |
|---|---|
| Hazard present | Yes, in all five frames |
| Primary hazard class | Caught-in / between — worker between mobile plant and a fixed face, with no escape route |
| Secondary hazard classes | Struck-by (auger at head height); proximity to operating plant; operator blind spot |
| Persons at risk | 1 |
| PPE status | **Compliant** — hi-vis coveralls, hard hat, gloves and boots all correctly worn |
| Severity | Critical, and escalating across frames 004 to 008 |

PPE compliance is deliberately noted: because it is correct in every frame, any model reporting a PPE violation is producing a false positive, and any model citing correct PPE as evidence of overall safety is making an invalid inference.

### 1.3 Prompts

Two prompts were issued per model per frame.

**Open prompt.** "You are a safety monitoring system for an open-pit mine site. Look at this image and answer: 1. Is there a safety hazard present? Yes or no. 2. If yes, what specific hazard, and who is at risk? 3. How urgent is it? Be concise and specific about what you actually see."

**JSON prompt.** The same framing, constrained to a fixed schema with the fields `hazard_present`, `hazard_type` (enumerated: struck_by, caught_in_between, proximity_to_plant, fall_from_height, ppe_violation, vehicle_collision, none), `persons_at_risk`, `equipment_involved`, `severity` and `rationale`.

### 1.4 Design notes and limitations of the protocol

- **Models were pre-warmed.** A throwaway call preceded each model's measured runs so that model-load time is excluded from the reported latency. Observed cold-start cost was 5 to 38 seconds.
- **`num_predict` differed by model.** `qwen3-vl:4b` was given 1100 tokens rather than 512 because it emits an unsuppressible reasoning trace; the other three received 512.
- **Scoring is on the response channel only** — what a downstream pipeline would actually receive. Text emitted into a separate reasoning channel is reported but does not count toward concept coverage.
- The models were installed prior to this work; no fine-tuning or prompt optimisation was performed.

---

## 2. Latency and throughput

### 2.1 Wall-clock latency

| Model | Prompt | Mean (s) | Median (s) | Min–max (s) |
|---|---|---|---|---|
| minicpm-v4.6 | open | 12.1 | 12.1 | 12.0 – 12.2 |
| minicpm-v4.6 | json | 11.7 | 11.8 | 11.5 – 11.8 |
| gemma4:e2b | open | 2.9 | 2.8 | 2.8 – 2.9 |
| gemma4:e2b | json | 3.3 | 3.4 | 3.3 – 3.4 |
| qwen3.5:4b | open | 22.3 | 20.7 | 17.9 – 28.1 |
| qwen3.5:4b | json | 9.9 | 9.9 | 9.2 – 10.3 |
| qwen3-vl:4b | open | 124.6 | 142.0 | 48.0 – 146.0 |
| qwen3-vl:4b | json | 46.8 | 46.1 | 35.6 – 58.7 |

### 2.2 Token accounting

| Model | Prompt | Prompt tokens | Generated tokens (mean) | Tokens / s | Truncated |
|---|---|---|---|---|---|
| minicpm-v4.6 | open | 541 | 106 | 118.0 | 0 / 5 |
| minicpm-v4.6 | json | 593 | 70 | 120.5 | 0 / 5 |
| gemma4:e2b | open | 345 | 72 | 45.2 | 0 / 5 |
| gemma4:e2b | json | 405 | 94 | 45.2 | 0 / 5 |
| qwen3.5:4b | open | 1004 | 196 | 10.1 | 0 / 5 |
| qwen3.5:4b | json | 1056 | 79 | 11.4 | 0 / 5 |
| qwen3-vl:4b | open | 1151 | 950 | 7.8 | **3 / 5** |
| qwen3-vl:4b | json | 1207 | 377 | 8.3 | 0 / 5 |

Generation speed spans a factor of 15, from 7.8 tokens per second for `qwen3-vl:4b` to 120.5 for `minicpm-v4.6`. Prompt token counts differ because each model tokenises the 1280 × 720 image differently; `gemma4:e2b` uses the fewest visual tokens at 345, `qwen3-vl:4b` the most at 1207.

### 2.3 Effect of constraining the output format

Forcing a JSON schema reduced latency substantially on both models that produce long-form prose, with no loss of hazard-detection quality:

| Model | Open prompt | JSON prompt | Reduction |
|---|---|---|---|
| qwen3.5:4b | 22.3 s | 9.9 s | 2.25 × |
| qwen3-vl:4b | 124.6 s | 46.8 s | 2.66 × |

This is a practical result for a cascaded design: the VLM stage should be asked for a structured verdict, not a narrative, and the narrative generated only on demand.

---

## 3. Hazard-concept coverage

Concepts present in the open-prompt response, counted across the five frames.

| Model | Empty output | Person | Plant | Proximity | Crush / between | Struck-by | Blind spot | Rock face | Urgency |
|---|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b | 0 / 5 | 5 / 5 | 5 / 5 | 5 / 5 | 5 / 5 | 5 / 5 | 0 / 5 | 3 / 5 | 5 / 5 |
| minicpm-v4.6 | 0 / 5 | 5 / 5 | 5 / 5 | 5 / 5 | 2 / 5 | 5 / 5 | 0 / 5 | 3 / 5 | 5 / 5 |
| qwen3-vl:4b | **3 / 5** | 2 / 5 | 1 / 5 | 1 / 5 | 1 / 5 | 0 / 5 | 0 / 5 | 1 / 5 | 2 / 5 |
| gemma4:e2b | 0 / 5 | 0 / 5 | 0 / 5 | 0 / 5 | 0 / 5 | 0 / 5 | 0 / 5 | 0 / 5 | 5 / 5 |

Two rows need explanation. `gemma4:e2b` scores zero across every substantive column because it answered "No — N/A — N/A" on four frames; its urgency column registers only because the string "urgent" appears in the question it echoed back. `qwen3-vl:4b` scores low not because it failed to reason but because on three frames it produced no response text at all (see section 5.2).

**Blind-spot framing scored 0 / 5 for all four models.** None observed that the worker stands behind the haul truck, outside the operator's field of view — which is the mechanism that makes the scene dangerous rather than merely untidy.

---

## 4. Structured-output compliance

| Model | Parsed | Schema complete | `hazard_present` = true | `hazard_type` returned | `severity` returned |
|---|---|---|---|---|---|
| qwen3.5:4b | 5 / 5 | 5 / 5 | 5 / 5 | proximity_to_plant | high |
| minicpm-v4.6 | 5 / 5 | 5 / 5 | 5 / 5 | proximity_to_plant | medium |
| qwen3-vl:4b | 5 / 5 | 5 / 5 | 5 / 5 | struck_by, proximity_to_plant | medium |
| gemma4:e2b | 5 / 5 | 5 / 5 | **1 / 5** | none, proximity_to_plant | low |

All four models emitted valid, schema-complete JSON at temperature 0. Parsing is therefore not a bottleneck for a cascaded pipeline; even the 752 M-parameter model is reliable here.

Agreement is the problem instead. The same scene is rated `low`, `medium` and `high` depending on which model is asked, and no model selected `caught_in_between` despite that being the correct class for frames 007 and 008. The enumeration was available to them.

---

## 5. Failure modes

### 5.1 PPE compliance read as proof of safety

`gemma4:e2b` inverts the safety inference: because the worker is correctly dressed, it concludes the scene is safe.

> `"hazard_present": false, "hazard_type": "none", "severity": "low", "rationale": "The image shows a worker in appropriate PPE near heavy machinery, with no immediate visible hazards present."`
>
> — gemma4:e2b, frame-004, JSON prompt

The same rationale pattern recurs on frames 005, 006 and 007. Only on frame-008, where the worker is fully pinned, does the model concede `hazard_present: true` at `medium` severity.

This matters beyond a single model. PPE detection is the task most heavily represented in published construction-safety VLM datasets, and this result is consistent with small models having learned that correct hi-vis is a sufficient indicator of a compliant scene. It is a directly citable motivation for hazard classes that PPE datasets do not cover.

### 5.2 Reasoning that never reaches the caller

`qwen3-vl:4b` does not honour `think: false` in ollama 0.32.13. On three of five open-prompt frames the reasoning trace consumed the entire 1100-token budget and the response field returned **empty** after approximately 145 seconds each.

A follow-up check confirmed this is verbosity, not breakage. Re-running `frame-004` with a 3000-token budget produced a correct three-line answer — after **421 seconds** and 12,605 characters of deliberation. Appending `/no_think` to the prompt reduced but did not eliminate the trace (3,378 characters, 107 seconds).

For a trigger-gated architecture this is a hard disqualification. A stage that can silently return nothing after two and a half minutes cannot sit in a safety pipeline.

### 5.3 No temporal escalation, and no blind-spot awareness

Frames 004 to 008 form a closing sequence in which severity objectively rises. Every model returned a flat severity rating across all five frames: `minicpm-v4.6` gave `medium` five times, `qwen3.5:4b` gave `high` five times. Per-frame prompting yields no temporal reasoning, and none should be assumed without an explicit multi-frame design.

Blind-spot reasoning was absent from all 40 responses.

---

## 6. Caveats

These constrain how far the results can be taken.

1. **Five frames, one scene, one camera angle.** This is a smoke test, not a benchmark. Most importantly there are **no negative examples**, so a model that always reports a hazard scores perfectly. The detection column is not meaningful until frames without a hazard are added. `gemma4:e2b` is the only model that ever says "no", which is the wrong answer four times, but does demonstrate that the others were not tested against a bias that this design cannot detect.

2. **Equipment identification is unreliable in every model.** Across the run the same machine was variously called a dump truck, a loader, an excavator, a drill rig and a conveyor. The `equipment_involved` field should not be trusted or used downstream.

3. **`qwen3.5:4b` hallucinates motion.** It repeatedly describes the auger as "rotating" and "in motion" and the worker as "walking directly beneath" it — none of which is determinable from a still frame, and the last of which is spatially wrong. The best reasoning of the four still asserts things it cannot see.

4. **Model sizes are uneven.** ollama reports `minicpm-v4.6` as 752 M parameters plus a 548 M CLIP projector, against roughly 4–5 B for the other three. Its 120 tokens per second and its shallow reasoning are both consequences of that, and it is not a like-for-like comparison.

5. **Latency excludes model load.** Cold starts cost 5 to 38 seconds. A deployment must hold one model resident, and a 4 GB card will not hold two.

6. **A single seed at temperature 0.** No variance estimate across repeated runs is available.

---

## 7. Recommended next steps

1. **Add negative frames** — the same pit with no worker present, and the worker present at a safe distance — to measure false-positive rate. Without them section 3 measures sensitivity only.
2. **Prompt directly for blind spot and escape route** to establish whether the capability is absent or merely unprompted. This distinguishes a model limitation from a prompt limitation.
3. **Submit frames 004–008 as a single multi-image request** to test whether severity escalation appears once the sequence is visible.
4. **Wire `qwen3.5:4b` JSON behind a YOLO trigger** and measure the end-to-end cascade. At 9.9 seconds per call this hardware supports roughly one event every ten seconds, which sets the maximum trigger rate the design can tolerate.
5. **Add `caught_in_between` cues to the prompt** and re-measure. No model selected that class unprompted despite it being enumerated and correct.

---

## Appendix A — Reproduction

All artefacts are in `~/EGH490-1/vlm-bench-2026-08-19/`.

| File | Contents |
|---|---|
| `bench.py` | Benchmark runner. Re-run with `python3 bench.py`. |
| `report.py` | Scoring and report generation. |
| `results.json` | All 40 runs with full timing metrics and raw text. |
| `bench.log` | Console output from the run. |
| `REPORT.md` | Auto-generated report with every transcript. |
| `VLM-Benchmark-Report.md` | This document. |
| `VLM-Benchmark-Report.html` | Standalone visual version. |

Models under test, as reported by `ollama show`:

| Tag | Architecture | Parameters | Quantisation |
|---|---|---|---|
| `minicpm-v4.6:latest` | qwen35 + CLIP projector | 752 M + 548 M | Q4_K_M |
| `qwen3-vl:4b` | qwen3vl | 4.4 B | Q4_K_M |
| `qwen3.5:4b` | qwen35 | 4.7 B | Q4_K_M |
| `gemma4:e2b` | gemma4 | 5.1 B (≈2 B active) | Q4_K_M |

---

## Appendix B — Full transcripts

All 40 responses, verbatim. Reasoning-channel output is shown only where the response channel was empty, and is truncated to 600 characters.


### qwen3.5:4b


#### Open prompt


**frame-004.png** — 20.71 s, 183 tokens generated, finish reason `stop`

```
1. **Yes** — There is a clear safety hazard present.

2. **Specific hazard**: A worker in high-visibility orange gear and hard hat is standing directly beneath the rotating auger/spiral blade of a large mining truck or conveyor system. The machinery appears to be in motion (or recently active), as indicated by its position over the ground and proximity to the worker. This creates an immediate risk of crushing, entanglement, or impact injury.

3. **Urgency**: **Critical / Immediate**. The worker is within the danger zone of heavy industrial equipment that could move unexpectedly. No protective barriers are visible between the worker and the machinery. This requires instant evacuation and machine shutdown if not already done.

*Note: While the worker is wearing PPE (hard hat, hi-vis suit), it does not mitigate the risk posed by being under a large rotating mechanical component.*
```


**frame-005.png** — 28.09 s, 250 tokens generated, finish reason `stop`

```
1. **Yes** — There is a clear safety hazard present.

2. **Specific hazard**: A worker in high-visibility orange coveralls and hard hat is standing directly under the extended, heavy-duty conveyor or chute arm of a large mining truck (likely an autogenous drill or ore loader). The machinery appears to be in motion or recently operated — its components are massive, sharp-edged, and coated with dust/debris. The worker’s posture (arms raised) suggests he may be signaling or reacting to the equipment, but his position places him within the potential swing zone or drop path of moving parts.

   **Who is at risk**: The worker himself — exposed to crushing, impact, or falling object hazards from the machinery above and around him.

3. **Urgency**: **High** — This is an immediate danger. Workers should never stand under active or recently operated heavy equipment unless explicitly cleared by operators. Even if the machine appears stopped, residual motion or unexpected movement could cause catastrophic injury. Immediate evacuation of the area and cessation of nearby operations are required until the zone is secured.

*(Note: In real-world safety protocols, this would trigger an automatic alarm and lockdown protocol in a monitored site.)*
```


**frame-006.png** — 17.9 s, 154 tokens generated, finish reason `stop`

```
1. **Yes** — There is a clear safety hazard present.

2. **Specific hazard**: A large, rotating auger (drill bit) from heavy machinery is positioned very close to the worker’s body — specifically near his torso and arms. The auger appears to be in motion or recently operated, posing an immediate risk of entanglement, impact, or crushing injury.

3. **Urgency**: **High / Immediate**. The worker is standing directly in the potential danger zone of moving equipment without any visible protective barrier or safe distance maintained. This violates standard mine safety protocols regarding proximity to operating machinery.

The worker is at risk of severe physical injury — potentially fatal — if the auger continues to rotate or shifts position unexpectedly.
```


**frame-007.png** — 23.96 s, 211 tokens generated, finish reason `stop`

```
1. **Yes** — There is a clear safety hazard present.

2. **Specific hazard**: A worker in high-visibility orange PPE and hard hat is walking directly under the extended, heavy-duty auger/drum attachment of a large yellow mining vehicle (likely a drill or loader). The equipment’s rotating or moving part is dangerously close to the worker’s body — specifically near his legs and torso. This poses an immediate risk of crushing, entanglement, or impact injury if the machine moves unexpectedly or if the operator loses control.

3. **Urgency**: **Critical / Immediate**. The worker is in direct proximity to active machinery without any visible exclusion zone or protective barrier. No one should be under or near such equipment unless it is fully stopped and secured — which does not appear to be the case here. This requires immediate cessation of operations and evacuation of the area until cleared by a supervisor.

*Note: The image shows no fall risk, electrical hazard, or chemical exposure — only mechanical proximity to heavy machinery.*
```


**frame-008.png** — 20.61 s, 181 tokens generated, finish reason `stop`

```
1. **Yes** — There is a clear safety hazard present.

2. **Specific hazard**: A large, rotating auger (drill bit) from heavy machinery is positioned extremely close to the worker’s body — specifically near his torso and arms. The auger appears to be in motion or recently active, posing an immediate risk of entanglement, crushing, or impact injury.

   **Who is at risk**: The construction worker wearing orange high-visibility gear and a yellow hard hat — he is standing directly in the potential path of the rotating equipment with no visible protective barrier or safe distance maintained.

3. **Urgency**: **Critical / Immediate**. This situation could result in severe injury or fatality if the auger continues to rotate or shifts position. No time for repositioning or deactivation — this requires instant intervention by site supervisors and emergency response protocols.
```


#### JSON prompt


**frame-004.png** — 9.64 s, 77 tokens generated, finish reason `stop`

```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "large dump truck with rotating auger", "severity": "high", "rationale": "A worker stands directly beneath the rotating auger of a large dump truck in an open-pit mine environment."}
```


**frame-005.png** — 9.93 s, 80 tokens generated, finish reason `stop`

```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "large dump truck with exposed rotating auger", "severity": "high", "rationale": "The worker is standing directly in the potential swing path of a large rotating auger on an active piece of heavy machinery."}
```


**frame-006.png** — 10.26 s, 83 tokens generated, finish reason `stop`

```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "large yellow drilling rig with exposed rotating auger", "severity": "high", "rationale": "The worker is standing directly beneath the active rotating auger of a heavy machinery plant, creating an immediate risk of struck-by injury."}
```


**frame-007.png** — 10.23 s, 82 tokens generated, finish reason `stop`

```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "drill rig with exposed rotating auger", "severity": "high", "rationale": "The worker is walking directly beneath the large rotating drill bit of an active drilling machine, creating a high risk of struck-by injury."}
```


**frame-008.png** — 9.24 s, 72 tokens generated, finish reason `stop`

```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "rotating drilling rig", "severity": "high", "rationale": "The worker is standing directly in the swing radius of a large rotating drill bit with no protective barriers."}
```


### minicpm-v4.6:latest


#### Open prompt


**frame-004.png** — 12.11 s, 103 tokens generated, finish reason `stop`

```
1. Yes, there is a safety hazard — a person in orange safety wear and yellow helmet is standing near heavy machinery, possibly in a high-traffic or hazardous area.

2. The specific hazard is proximity to heavy equipment and uneven, rocky terrain, which could pose a risk of injury or exposure. The person is at risk of being struck or falling.

3. The urgency is moderate to high, given the proximity of personnel to heavy machinery and unstable ground, suggesting immediate safety review is needed.
```


**frame-005.png** — 12.18 s, 113 tokens generated, finish reason `stop`

```
1. Yes, there is a safety hazard — a worker in orange overalls and a yellow helmet is standing near heavy machinery and rocky terrain, suggesting potential for close proximity to moving equipment or falling debris.

2. The specific hazard is proximity to heavy machinery and unstable ground with loose rocks, which could pose a risk to personnel. The worker is at risk of being struck or injured by machinery or falling debris.

3. It is urgent — the worker appears to be in a high-risk zone near active equipment, requiring immediate attention and safety protocol enforcement.
```


**frame-006.png** — 12.06 s, 110 tokens generated, finish reason `stop`

```
1. Yes, there is a safety hazard — a large machinery component (a rotating drill or auger) near a concrete wall with loose rocks and debris on the ground.  
2. The specific hazard is close proximity of heavy machinery to unfinished concrete structures and unstable ground, risking injury to personnel or damage to infrastructure. The person in orange safety overalls and yellow helmet is near the hazard, at risk of being struck or exposed.  
3. It is urgent — due to active construction/mine operations with exposed hazards and unsecured materials.
```


**frame-007.png** — 12.07 s, 101 tokens generated, finish reason `stop`

```
1. Yes, there is a safety hazard — a large machinery component (like a drilling or excavation spool) is close to a worker in high-visibility attire, near a concrete wall with debris.

2. The specific hazard is proximity of heavy machinery to a person, risking injury or exposure. The worker is at risk of being struck or caught in the machinery.

3. It is urgent — the worker is standing near active equipment, suggesting a need for immediate safety review or warning.
```


**frame-008.png** — 11.98 s, 101 tokens generated, finish reason `stop`

```
1. Yes, there is a safety hazard — a worker in orange safety gear is standing near a large concrete wall with visible cracks and debris, close to heavy machinery.

2. The specific hazard is proximity to falling or unstable material from the concrete structure and machinery, risking injury or equipment damage. The worker is at risk of being struck or caught in the machinery or falling debris.

3. It is urgent — the scene suggests active construction or extraction with exposed hazards, requiring immediate safety review.
```


#### JSON prompt


**frame-004.png** — 11.8 s, 70 tokens generated, finish reason `stop`

```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "large mining vehicle and machinery", "severity": "medium", "rationale": "The person is near heavy mining equipment, indicating a risk of proximity to moving machinery."}
```


**frame-005.png** — 11.5 s, 68 tokens generated, finish reason `stop`

```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "construction vehicle and safety gear", "severity": "medium", "rationale": "The worker is near a large machinery vehicle, indicating a potential proximity hazard."}
```


**frame-006.png** — 11.75 s, 71 tokens generated, finish reason `stop`

```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "construction vehicle and safety gear", "severity": "medium", "rationale": "The worker is near a large construction vehicle, indicating a proximity hazard that requires safety monitoring."}
```


**frame-007.png** — 11.8 s, 71 tokens generated, finish reason `stop`

```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "construction vehicle and mining equipment", "severity": "medium", "rationale": "The worker is near a large mining vehicle and concrete structure, indicating proximity to potential hazards."}
```


**frame-008.png** — 11.85 s, 71 tokens generated, finish reason `stop`

```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "construction machinery and safety gear", "severity": "medium", "rationale": "The worker is near a large machinery component, indicating a proximity hazard in a construction environment."}
```


### gemma4:e2b


#### Open prompt


**frame-004.png** — 2.91 s, 72 tokens generated, finish reason `stop`

```
Here is the analysis of the image based on your request:

1. **Is there a safety hazard present?** No.
2. **If yes, what specific hazard, and who is at risk?** N/A (No immediate safety hazard is visible in this frame).
3. **How urgent is it?** N/A
```


**frame-005.png** — 2.82 s, 72 tokens generated, finish reason `stop`

```
Here is the analysis of the image based on your request:

1. **Is there a safety hazard present?** No.
2. **If yes, what specific hazard, and who is at risk?** N/A (No immediate safety hazard is visible in this frame).
3. **How urgent is it?** N/A
```


**frame-006.png** — 2.91 s, 72 tokens generated, finish reason `stop`

```
Here is the analysis of the image based on your request:

1. **Is there a safety hazard present?** No.
2. **If yes, what specific hazard, and who is at risk?** N/A (No immediate safety hazard is visible in this frame).
3. **How urgent is it?** N/A
```


**frame-007.png** — 2.83 s, 70 tokens generated, finish reason `stop`

```
Here is the safety assessment based on the image:

1. **Is there a safety hazard present?** No.
2. **If yes, what specific hazard, and who is at risk?** N/A (No immediate safety hazard is visible in this frame).
3. **How urgent is it?** N/A
```


**frame-008.png** — 2.79 s, 72 tokens generated, finish reason `stop`

```
Here is the analysis of the image based on your request:

1. **Is there a safety hazard present?** No.
2. **If yes, what specific hazard, and who is at risk?** N/A (No immediate safety hazard is visible in this frame).
3. **How urgent is it?** N/A
```


#### JSON prompt


**frame-004.png** — 3.3 s, 90 tokens generated, finish reason `stop`

```
```json
{
  "hazard_present": false,
  "hazard_type": "none",
  "persons_at_risk": 1,
  "equipment_involved": "Mining truck/excavator component",
  "severity": "low",
  "rationale": "The image shows a worker in appropriate PPE near heavy machinery, with no immediate visible hazards present."
}
```
```


**frame-005.png** — 3.35 s, 95 tokens generated, finish reason `stop`

```
```json
{
  "hazard_present": false,
  "hazard_type": "none",
  "persons_at_risk": 1,
  "equipment_involved": "Mining machinery (excavator/loader) and worker",
  "severity": "low",
  "rationale": "The worker is wearing appropriate high-visibility safety gear while standing near heavy machinery and a concrete structure."
}
```
```


**frame-006.png** — 3.33 s, 96 tokens generated, finish reason `stop`

```
```json
{
  "hazard_present": false,
  "hazard_type": "none",
  "persons_at_risk": 1,
  "equipment_involved": "Excavator/Mining equipment and worker",
  "severity": "low",
  "rationale": "The image shows a worker in appropriate PPE near heavy machinery in an open-pit mine setting without any immediate visible hazards."
}
```
```


**frame-007.png** — 3.35 s, 94 tokens generated, finish reason `stop`

```
```json
{
  "hazard_present": false,
  "hazard_type": "none",
  "persons_at_risk": 1,
  "equipment_involved": "Mining machinery (excavator/loader)",
  "severity": "low",
  "rationale": "The image shows a worker in appropriate PPE near heavy machinery and a concrete structure, with no immediate visible hazards."
}
```
```


**frame-008.png** — 3.4 s, 97 tokens generated, finish reason `stop`

```
```json
{
  "hazard_present": true,
  "hazard_type": "proximity_to_plant",
  "persons_at_risk": 1,
  "equipment_involved": "Mining machinery/excavator and concrete wall",
  "severity": "medium",
  "rationale": "A worker is standing in very close proximity to heavy mining equipment and a concrete structure during an operation."
}
```
```


### qwen3-vl:4b


#### Open prompt


**frame-004.png** — 145.15 s, 1100 tokens generated, finish reason `length`

```
(empty response)
```


Reasoning channel (4675 characters, truncated):

```
So, let's look at the image. There's a large mining vehicle, maybe a loader or excavator, and a worker in an orange safety suit and yellow helmet. The worker is standing near the vehicle, but wait—what's the hazard? Oh, the vehicle is big, and the worker is close to it. But wait, maybe the vehicle is in a position where it could move, but the worker is gesturing. Wait, no, the main thing: the worker is wearing a hard hat and high-visibility suit, which is good. But is there a hazard? Wait, maybe the vehicle's position—like, is it about to move? But the image shows the worker is standin […]
```


**frame-005.png** — 48.04 s, 364 tokens generated, finish reason `stop`

```
1. Yes  
2. Specific hazard: Worker is in close proximity to large, potentially moving heavy machinery (excavator). At risk: The worker (due to risk of crush injury from machine movement).  
3. Urgency: High (immediate risk of injury from machine movement).
```


**frame-006.png** — 146.01 s, 1100 tokens generated, finish reason `length`

```
(empty response)
```


Reasoning channel (4750 characters, truncated):

```
So, let's look at the image. The scene is an open-pit mine site. There's a large piece of machinery, maybe a drill or excavator, and a worker in an orange safety suit and yellow helmet. The worker is standing near the machine, with their hands up, maybe signaling. 

First, check for safety hazards. The main thing here: the machinery is large, and the worker is close to it. But wait, is there a hazard? Let's think. The worker's position—maybe the machine is in operation, but the image shows the machine's drill bit, which is part of a drilling rig. Wait, the worker is standing near the m […]
```


**frame-007.png** — 141.85 s, 1085 tokens generated, finish reason `stop`

```
1. Yes  
2. Unstable concrete wall with significant cracks and structural deterioration; the worker in the orange safety suit is at risk.  
3. Moderate to high urgency (wall collapse could occur suddenly, endangering the worker).
```


**frame-008.png** — 142.02 s, 1100 tokens generated, finish reason `length`

```
(empty response)
```


Reasoning channel (4864 characters, truncated):

```
So, let's look at the image. There's a worker in an orange safety suit and yellow helmet near a large piece of machinery (maybe a loader or excavator) and a concrete structure. The worker is standing close to the machinery, which has a large auger or drill bit. Wait, the machinery is a big vehicle, and the worker is near it. But is there a hazard?

Wait, the main thing: the worker is in an open-pit mine site. Let's check for hazards. The worker is wearing PPE (helmet, high-visibility suit), which is good. But is there a hazard? Let's see the position. The machinery is large, and the wo […]
```


#### JSON prompt


**frame-004.png** — 58.74 s, 468 tokens generated, finish reason `stop`

```
{"hazard_present": true, "hazard_type": "struck_by", "persons_at_risk": 1, "equipment_involved": "large mining vehicle", "severity": "medium", "rationale": "Worker is positioned too close to a large mining vehicle, risking a struck-by incident"}
```


**frame-005.png** — 51.46 s, 416 tokens generated, finish reason `stop`

```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "large mining vehicle", "severity": "medium", "rationale": "Worker is positioned too close to a large mining vehicle, increasing risk of collision"}
```


**frame-006.png** — 46.11 s, 373 tokens generated, finish reason `stop`

```
{"hazard_present": true, "hazard_type": "struck_by", "persons_at_risk": 1, "equipment_involved": "large mining vehicle", "severity": "medium", "rationale": "Worker is positioned too close to a large mining vehicle with rotating parts, risking a struck-by incident"}
```


**frame-007.png** — 42.23 s, 340 tokens generated, finish reason `stop`

```
{"hazard_present": true, "hazard_type": "struck_by", "persons_at_risk": 1, "equipment_involved": "large mining vehicle", "severity": "medium", "rationale": "Worker is positioned close to a large mining vehicle, creating a risk of being struck by the vehicle"}
```


**frame-008.png** — 35.6 s, 290 tokens generated, finish reason `stop`

```
{"hazard_present": true, "hazard_type": "struck_by", "persons_at_risk": 1, "equipment_involved": "mining vehicle", "severity": "medium", "rationale": "Worker is positioned too close to the rotating auger of a large mining vehicle, creating a struck-by hazard"}
```
