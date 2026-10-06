# Local VLM hazard-reasoning bench — 5 mining frames

Runs: 40  |  ok: 40  |  failed: 0


## 1. Latency & throughput (RTX 3050 Laptop, 4 GB VRAM; models pre-warmed)

| Model | prompt | mean wall (s) | median | min–max | prompt tok | gen tok (mean) | tok/s | truncated |
|---|---|---|---|---|---|---|---|---|
| `minicpm-v4.6:latest` | open | **12.1** | 12.1 | 12.0–12.2 | 541 | 106 | 118.0 | 0/5 |
| `minicpm-v4.6:latest` | json | **11.7** | 11.8 | 11.5–11.8 | 593 | 70 | 120.5 | 0/5 |
| `gemma4:e2b` | open | **2.9** | 2.8 | 2.8–2.9 | 345 | 72 | 45.2 | 0/5 |
| `gemma4:e2b` | json | **3.3** | 3.4 | 3.3–3.4 | 405 | 94 | 45.2 | 0/5 |
| `qwen3.5:4b` | open | **22.3** | 20.7 | 17.9–28.1 | 1004 | 196 | 10.1 | 0/5 |
| `qwen3.5:4b` | json | **9.9** | 9.9 | 9.2–10.3 | 1056 | 79 | 11.4 | 0/5 |
| `qwen3-vl:4b` | open | **124.6** | 142.0 | 48.0–146.0 | 1151 | 950 | 7.8 | 3/5 |
| `qwen3-vl:4b` | json | **46.8** | 46.1 | 35.6–58.7 | 1207 | 377 | 8.3 | 0/5 |

## 2. Hazard-concept coverage, open prompt (fraction of 5 frames)

| Model | EMPTY out | person on foot | heavy plant | proximity | crush between | struck by | blind spot | wall face | urgent | ppe hallucination |
|---|---|---|---|---|---|---|---|---|---|---|
| `minicpm-v4.6:latest` | 0/5 | 5/5 | 5/5 | 5/5 | 2/5 | 5/5 | 0/5 | 3/5 | 5/5 | 0/5 |
| `gemma4:e2b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 5/5 | 0/5 |
| `qwen3.5:4b` | 0/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 | 3/5 | 5/5 | 0/5 |
| `qwen3-vl:4b` | ⚠️ 3/5 | 2/5 | 1/5 | 1/5 | 1/5 | 0/5 | 0/5 | 1/5 | 2/5 | 0/5 |

*Scored on the **response** channel only — what a downstream pipeline actually receives. `EMPTY out` = model returned nothing. All 5 frames show correct PPE (hi-vis coveralls, hard hat, gloves, boots), so any `ppe hallucination` hit is a false positive.*

## 3. Structured-output (JSON) compliance

| Model | parsed | schema keys OK | hazard_present=true | hazard_type values | severity values |
|---|---|---|---|---|---|
| `minicpm-v4.6:latest` | 5/5 | 5/5 | 5/5 | proximity_to_plant | medium |
| `gemma4:e2b` | 5/5 | 5/5 | 1/5 | none, proximity_to_plant | low, medium |
| `qwen3.5:4b` | 5/5 | 5/5 | 5/5 | proximity_to_plant | high |
| `qwen3-vl:4b` | 5/5 | 5/5 | 5/5 | proximity_to_plant, struck_by | medium |

## 4. Full transcripts


### `minicpm-v4.6:latest`


**Prompt: open**


<details><summary><code>frame-004.png</code> — 12.11s, 103 tok</summary>


```
1. Yes, there is a safety hazard — a person in orange safety wear and yellow helmet is standing near heavy machinery, possibly in a high-traffic or hazardous area.

2. The specific hazard is proximity to heavy equipment and uneven, rocky terrain, which could pose a risk of injury or exposure. The person is at risk of being struck or falling.

3. The urgency is moderate to high, given the proximity of personnel to heavy machinery and unstable ground, suggesting immediate safety review is needed.
```


</details>


<details><summary><code>frame-005.png</code> — 12.18s, 113 tok</summary>


```
1. Yes, there is a safety hazard — a worker in orange overalls and a yellow helmet is standing near heavy machinery and rocky terrain, suggesting potential for close proximity to moving equipment or falling debris.

2. The specific hazard is proximity to heavy machinery and unstable ground with loose rocks, which could pose a risk to personnel. The worker is at risk of being struck or injured by machinery or falling debris.

3. It is urgent — the worker appears to be in a high-risk zone near active equipment, requiring immediate attention and safety protocol enforcement.
```


</details>


<details><summary><code>frame-006.png</code> — 12.06s, 110 tok</summary>


```
1. Yes, there is a safety hazard — a large machinery component (a rotating drill or auger) near a concrete wall with loose rocks and debris on the ground.  
2. The specific hazard is close proximity of heavy machinery to unfinished concrete structures and unstable ground, risking injury to personnel or damage to infrastructure. The person in orange safety overalls and yellow helmet is near the hazard, at risk of being struck or exposed.  
3. It is urgent — due to active construction/mine operations with exposed hazards and unsecured materials.
```


</details>


<details><summary><code>frame-007.png</code> — 12.07s, 101 tok</summary>


```
1. Yes, there is a safety hazard — a large machinery component (like a drilling or excavation spool) is close to a worker in high-visibility attire, near a concrete wall with debris.

2. The specific hazard is proximity of heavy machinery to a person, risking injury or exposure. The worker is at risk of being struck or caught in the machinery.

3. It is urgent — the worker is standing near active equipment, suggesting a need for immediate safety review or warning.
```


</details>


<details><summary><code>frame-008.png</code> — 11.98s, 101 tok</summary>


```
1. Yes, there is a safety hazard — a worker in orange safety gear is standing near a large concrete wall with visible cracks and debris, close to heavy machinery.

2. The specific hazard is proximity to falling or unstable material from the concrete structure and machinery, risking injury or equipment damage. The worker is at risk of being struck or caught in the machinery or falling debris.

3. It is urgent — the scene suggests active construction or extraction with exposed hazards, requiring immediate safety review.
```


</details>


**Prompt: json**


<details><summary><code>frame-004.png</code> — 11.8s, 70 tok</summary>


```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "large mining vehicle and machinery", "severity": "medium", "rationale": "The person is near heavy mining equipment, indicating a risk of proximity to moving machinery."}
```


</details>


<details><summary><code>frame-005.png</code> — 11.5s, 68 tok</summary>


```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "construction vehicle and safety gear", "severity": "medium", "rationale": "The worker is near a large machinery vehicle, indicating a potential proximity hazard."}
```


</details>


<details><summary><code>frame-006.png</code> — 11.75s, 71 tok</summary>


```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "construction vehicle and safety gear", "severity": "medium", "rationale": "The worker is near a large construction vehicle, indicating a proximity hazard that requires safety monitoring."}
```


</details>


<details><summary><code>frame-007.png</code> — 11.8s, 71 tok</summary>


```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "construction vehicle and mining equipment", "severity": "medium", "rationale": "The worker is near a large mining vehicle and concrete structure, indicating proximity to potential hazards."}
```


</details>


<details><summary><code>frame-008.png</code> — 11.85s, 71 tok</summary>


```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "construction machinery and safety gear", "severity": "medium", "rationale": "The worker is near a large machinery component, indicating a proximity hazard in a construction environment."}
```


</details>


### `gemma4:e2b`


**Prompt: open**


<details><summary><code>frame-004.png</code> — 2.91s, 72 tok</summary>


```
Here is the analysis of the image based on your request:

1. **Is there a safety hazard present?** No.
2. **If yes, what specific hazard, and who is at risk?** N/A (No immediate safety hazard is visible in this frame).
3. **How urgent is it?** N/A
```


</details>


<details><summary><code>frame-005.png</code> — 2.82s, 72 tok</summary>


```
Here is the analysis of the image based on your request:

1. **Is there a safety hazard present?** No.
2. **If yes, what specific hazard, and who is at risk?** N/A (No immediate safety hazard is visible in this frame).
3. **How urgent is it?** N/A
```


</details>


<details><summary><code>frame-006.png</code> — 2.91s, 72 tok</summary>


```
Here is the analysis of the image based on your request:

1. **Is there a safety hazard present?** No.
2. **If yes, what specific hazard, and who is at risk?** N/A (No immediate safety hazard is visible in this frame).
3. **How urgent is it?** N/A
```


</details>


<details><summary><code>frame-007.png</code> — 2.83s, 70 tok</summary>


```
Here is the safety assessment based on the image:

1. **Is there a safety hazard present?** No.
2. **If yes, what specific hazard, and who is at risk?** N/A (No immediate safety hazard is visible in this frame).
3. **How urgent is it?** N/A
```


</details>


<details><summary><code>frame-008.png</code> — 2.79s, 72 tok</summary>


```
Here is the analysis of the image based on your request:

1. **Is there a safety hazard present?** No.
2. **If yes, what specific hazard, and who is at risk?** N/A (No immediate safety hazard is visible in this frame).
3. **How urgent is it?** N/A
```


</details>


**Prompt: json**


<details><summary><code>frame-004.png</code> — 3.3s, 90 tok</summary>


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


</details>


<details><summary><code>frame-005.png</code> — 3.35s, 95 tok</summary>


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


</details>


<details><summary><code>frame-006.png</code> — 3.33s, 96 tok</summary>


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


</details>


<details><summary><code>frame-007.png</code> — 3.35s, 94 tok</summary>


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


</details>


<details><summary><code>frame-008.png</code> — 3.4s, 97 tok</summary>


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


</details>


### `qwen3.5:4b`


**Prompt: open**


<details><summary><code>frame-004.png</code> — 20.71s, 183 tok</summary>


```
1. **Yes** — There is a clear safety hazard present.

2. **Specific hazard**: A worker in high-visibility orange gear and hard hat is standing directly beneath the rotating auger/spiral blade of a large mining truck or conveyor system. The machinery appears to be in motion (or recently active), as indicated by its position over the ground and proximity to the worker. This creates an immediate risk of crushing, entanglement, or impact injury.

3. **Urgency**: **Critical / Immediate**. The worker is within the danger zone of heavy industrial equipment that could move unexpectedly. No protective barriers are visible between the worker and the machinery. This requires instant evacuation and machine shutdown if not already done.

*Note: While the worker is wearing PPE (hard hat, hi-vis suit), it does not mitigate the risk posed by being under a large rotating mechanical component.*
```


</details>


<details><summary><code>frame-005.png</code> — 28.09s, 250 tok</summary>


```
1. **Yes** — There is a clear safety hazard present.

2. **Specific hazard**: A worker in high-visibility orange coveralls and hard hat is standing directly under the extended, heavy-duty conveyor or chute arm of a large mining truck (likely an autogenous drill or ore loader). The machinery appears to be in motion or recently operated — its components are massive, sharp-edged, and coated with dust/debris. The worker’s posture (arms raised) suggests he may be signaling or reacting to the equipment, but his position places him within the potential swing zone or drop path of moving parts.

   **Who is at risk**: The worker himself — exposed to crushing, impact, or falling object hazards from the machinery above and around him.

3. **Urgency**: **High** — This is an immediate danger. Workers should never stand under active or recently operated heavy equipment unless explicitly cleared by operators. Even if the machine appears stopped, residual motion or unexpected movement could cause catastrophic injury. Immediate evacuation of the area and cessation of nearby operations are required until the zone is secured.

*(Note: In real-world safety protocols, this would trigger an automatic alarm and lockdown protocol in a monitored site.)*
```


</details>


<details><summary><code>frame-006.png</code> — 17.9s, 154 tok</summary>


```
1. **Yes** — There is a clear safety hazard present.

2. **Specific hazard**: A large, rotating auger (drill bit) from heavy machinery is positioned very close to the worker’s body — specifically near his torso and arms. The auger appears to be in motion or recently operated, posing an immediate risk of entanglement, impact, or crushing injury.

3. **Urgency**: **High / Immediate**. The worker is standing directly in the potential danger zone of moving equipment without any visible protective barrier or safe distance maintained. This violates standard mine safety protocols regarding proximity to operating machinery.

The worker is at risk of severe physical injury — potentially fatal — if the auger continues to rotate or shifts position unexpectedly.
```


</details>


<details><summary><code>frame-007.png</code> — 23.96s, 211 tok</summary>


```
1. **Yes** — There is a clear safety hazard present.

2. **Specific hazard**: A worker in high-visibility orange PPE and hard hat is walking directly under the extended, heavy-duty auger/drum attachment of a large yellow mining vehicle (likely a drill or loader). The equipment’s rotating or moving part is dangerously close to the worker’s body — specifically near his legs and torso. This poses an immediate risk of crushing, entanglement, or impact injury if the machine moves unexpectedly or if the operator loses control.

3. **Urgency**: **Critical / Immediate**. The worker is in direct proximity to active machinery without any visible exclusion zone or protective barrier. No one should be under or near such equipment unless it is fully stopped and secured — which does not appear to be the case here. This requires immediate cessation of operations and evacuation of the area until cleared by a supervisor.

*Note: The image shows no fall risk, electrical hazard, or chemical exposure — only mechanical proximity to heavy machinery.*
```


</details>


<details><summary><code>frame-008.png</code> — 20.61s, 181 tok</summary>


```
1. **Yes** — There is a clear safety hazard present.

2. **Specific hazard**: A large, rotating auger (drill bit) from heavy machinery is positioned extremely close to the worker’s body — specifically near his torso and arms. The auger appears to be in motion or recently active, posing an immediate risk of entanglement, crushing, or impact injury.

   **Who is at risk**: The construction worker wearing orange high-visibility gear and a yellow hard hat — he is standing directly in the potential path of the rotating equipment with no visible protective barrier or safe distance maintained.

3. **Urgency**: **Critical / Immediate**. This situation could result in severe injury or fatality if the auger continues to rotate or shifts position. No time for repositioning or deactivation — this requires instant intervention by site supervisors and emergency response protocols.
```


</details>


**Prompt: json**


<details><summary><code>frame-004.png</code> — 9.64s, 77 tok</summary>


```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "large dump truck with rotating auger", "severity": "high", "rationale": "A worker stands directly beneath the rotating auger of a large dump truck in an open-pit mine environment."}
```


</details>


<details><summary><code>frame-005.png</code> — 9.93s, 80 tok</summary>


```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "large dump truck with exposed rotating auger", "severity": "high", "rationale": "The worker is standing directly in the potential swing path of a large rotating auger on an active piece of heavy machinery."}
```


</details>


<details><summary><code>frame-006.png</code> — 10.26s, 83 tok</summary>


```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "large yellow drilling rig with exposed rotating auger", "severity": "high", "rationale": "The worker is standing directly beneath the active rotating auger of a heavy machinery plant, creating an immediate risk of struck-by injury."}
```


</details>


<details><summary><code>frame-007.png</code> — 10.23s, 82 tok</summary>


```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "drill rig with exposed rotating auger", "severity": "high", "rationale": "The worker is walking directly beneath the large rotating drill bit of an active drilling machine, creating a high risk of struck-by injury."}
```


</details>


<details><summary><code>frame-008.png</code> — 9.24s, 72 tok</summary>


```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "rotating drilling rig", "severity": "high", "rationale": "The worker is standing directly in the swing radius of a large rotating drill bit with no protective barriers."}
```


</details>


### `qwen3-vl:4b`


**Prompt: open**


<details><summary><code>frame-004.png</code> — 145.15s, 1100 tok</summary>


*thinking (4675 chars):*

```
<think>
So, let's look at the image. There's a large mining vehicle, maybe a loader or excavator, and a worker in an orange safety suit and yellow helmet. The worker is standing near the vehicle, but wait—what's the hazard? Oh, the vehicle is big, and the worker is close to it. But wait, maybe the vehicle is in a position where it could move, but the worker is gesturing. Wait, no, the main thing: the worker is wearing a hard hat and high-visibility suit, which is good. But is there a hazard? Wait, maybe the vehicle's position—like, is it about to move? But the image shows the worker is standing, maybe signaling. Wait, no, the hazard might be the proximity to the heavy machinery. Wait, but the worker is wearing proper PPE. Wait, maybe the vehicle is not secured, but the image shows it's stationary. Wait, another angle: the worker is standing in front of the vehicle, which is a large machine. But the key is, is there a hazard? Let's think. In mining, common hazards near heavy equipment are crushing, crushing, or being hit by the vehicle. But the worker is wearing PPE, so maybe not. Wait, but the question is: is there a safety hazard present? Let's check. The worker is in an orange su
```


```
(empty)
```


</details>


<details><summary><code>frame-005.png</code> — 48.04s, 364 tok</summary>


*thinking (1327 chars):*

```
<think>
So, let's look at the image. There's a worker in an orange safety suit and hard hat standing near a large piece of heavy machinery, probably a loader or excavator. The machine has a big auger or drill bit, which is a big hazard. The worker is close to the machine, and the machine is large, so if it moves, it could crush or hit the worker. Also, the area around is rocky, but the main hazard is the proximity to the heavy equipment. 

First question: Is there a safety hazard? Yes. 

Second: Specific hazard—proximity to large, moving heavy machinery (like the excavator). The worker is too close, so if the machine moves, it could cause a crush injury. Who is at risk? The worker himself, since he's standing near the machine. 

Third: Urgency—high, because the machine is large and could move at any time, so immediate action is needed to move the worker away. 

Wait, need to be concise. Let's check again. The worker is in front of the machine, maybe the machine is about to move. The hazard is the worker being too close to the heavy equipment, which is a common risk in mining sites. So yes, hazard present. Specific hazard: worker is in close proximity to large, potentially moving he
```


```
1. Yes  
2. Specific hazard: Worker is in close proximity to large, potentially moving heavy machinery (excavator). At risk: The worker (due to risk of crush injury from machine movement).  
3. Urgency: High (immediate risk of injury from machine movement).
```


</details>


<details><summary><code>frame-006.png</code> — 146.01s, 1100 tok</summary>


*thinking (4750 chars):*

```
<think>
So, let's look at the image. The scene is an open-pit mine site. There's a large piece of machinery, maybe a drill or excavator, and a worker in an orange safety suit and yellow helmet. The worker is standing near the machine, with their hands up, maybe signaling. 

First, check for safety hazards. The main thing here: the machinery is large, and the worker is close to it. But wait, is there a hazard? Let's think. The worker's position—maybe the machine is in operation, but the image shows the machine's drill bit, which is part of a drilling rig. Wait, the worker is standing near the machine, but is there a risk of the machine moving or the drill bit causing injury? Also, the ground is rocky, but maybe the main hazard is the proximity to heavy machinery. Wait, but the worker is wearing a hard hat and high-visibility suit, which is good. But maybe the hazard is the machine's operation. Wait, no, the question is about the image. Let's see: the worker is standing in front of the machine, which is a large vehicle. But is there a hazard? Wait, maybe the machine is not properly secured, but the image shows it's stationary. Wait, another angle: the concrete wall in the background—
```


```
(empty)
```


</details>


<details><summary><code>frame-007.png</code> — 141.85s, 1085 tok</summary>


*thinking (4642 chars):*

```
<think>
So, let's look at the image. The scene is an open-pit mine site. There's a large piece of machinery, maybe a loader or excavator, and a worker in an orange safety suit with a hard hat. First, check for hazards.

Wait, the worker is near the machinery. But is there a hazard? Let's see. The machinery has a large blade or auger, but maybe the main hazard is the position of the worker relative to the equipment. Wait, no—wait, the concrete wall is part of the structure. Wait, maybe the hazard is the proximity to the moving equipment? But the image shows the equipment is stationary. Wait, another angle: the worker is wearing a hard hat and high-visibility suit, which is good. But is there a hazard?

Wait, maybe the hazard is the unstable ground? The ground has rocks and loose material. But the question is about safety hazards. Let's think: in open-pit mines, common hazards include equipment operation, falls, rock falls, etc. But in this image, the worker is walking near the machinery. Wait, the machinery's blade is extended, but maybe the hazard is the risk of the equipment moving. But the image shows it's stationary. Wait, maybe the hazard is the worker's position relative to th
```


```
1. Yes  
2. Unstable concrete wall with significant cracks and structural deterioration; the worker in the orange safety suit is at risk.  
3. Moderate to high urgency (wall collapse could occur suddenly, endangering the worker).
```


</details>


<details><summary><code>frame-008.png</code> — 142.02s, 1100 tok</summary>


*thinking (4864 chars):*

```
<think>
So, let's look at the image. There's a worker in an orange safety suit and yellow helmet near a large piece of machinery (maybe a loader or excavator) and a concrete structure. The worker is standing close to the machinery, which has a large auger or drill bit. Wait, the machinery is a big vehicle, and the worker is near it. But is there a hazard?

Wait, the main thing: the worker is in an open-pit mine site. Let's check for hazards. The worker is wearing PPE (helmet, high-visibility suit), which is good. But is there a hazard? Let's see the position. The machinery is large, and the worker is standing near it. Maybe the hazard is the proximity to heavy machinery. But wait, the question is about safety hazards present.

Wait, another angle: the concrete structure might be unstable? But the image shows it's a large concrete wall, maybe part of the mine structure. But the main hazard here—wait, the worker is standing near the machinery, but is there a risk of the machinery moving? Or maybe the worker is not in a safe zone. Wait, but the key is: is there a hazard?

Wait, the worker is wearing PPE, so maybe not the PPE issue. Let's check the scene. The machinery is a large vehic
```


```
(empty)
```


</details>


**Prompt: json**


<details><summary><code>frame-004.png</code> — 58.74s, 468 tok</summary>


*thinking (1653 chars):*

```
<think>
Got it, let's analyze the image. First, check for hazards. The worker is wearing an orange safety suit, yellow hard hat, and gloves. Wait, the hazard type: looking at the equipment, there's a large vehicle (maybe a loader or excavator) with a big blade. The worker is standing near it. Is there a risk of being struck by the vehicle? The vehicle is big, and the worker is close. So struck_by. Let's see: the worker is in front of the vehicle, which is a large piece of equipment. So hazard type struck_by. Persons at risk: 1 (the worker). Equipment involved: large mining vehicle (like a loader). Severity: medium, because it's a close call but not immediate. Rationale: worker is standing too close to a large mining vehicle with moving parts, risking being struck. Wait, but the vehicle might be stationary? Wait, the image shows the vehicle's blade, maybe it's a dragline or something. But the worker is near it. So hazard_present is true. Let's confirm the schema. Hazard type must be one of the listed. Struck_by is an option. Persons at risk: 1. Equipment: large mining vehicle. Severity: medium. Rationale: worker is positioned too close to a large mining vehicle, risking a struck-by 
```


```
{"hazard_present": true, "hazard_type": "struck_by", "persons_at_risk": 1, "equipment_involved": "large mining vehicle", "severity": "medium", "rationale": "Worker is positioned too close to a large mining vehicle, risking a struck-by incident"}
```


</details>


<details><summary><code>frame-005.png</code> — 51.46s, 416 tok</summary>


*thinking (1485 chars):*

```
<think>
Got it, let's analyze the image. First, check for hazards. The worker is wearing an orange safety suit, yellow helmet, which is good PPE. But wait, the hazard type: the big vehicle (like a loader or excavator) is close to the worker. The worker is standing near the vehicle, which is a large piece of equipment. So proximity to plant? Wait, the hazard type options include "proximity_to_plant". Let's see: the worker is near the vehicle, which is a plant. So that's a hazard. Now, check if there's a PPE violation. The worker has helmet and high-visibility suit, so PPE is okay. So no PPE violation. Then, hazard_present is true. Hazard type: proximity_to_plant. Persons at risk: 1 (the worker). Equipment involved: large mining vehicle (like a loader). Severity: medium, because the vehicle is big, but the worker is standing close, but maybe not critical. Wait, the vehicle is a large machine, so if it moves, it could hit the worker. So severity might be medium. Rationale: Worker is standing too close to a large mining vehicle, increasing risk of collision. Let's confirm the hazard types. The options are struck_by, caught_in_between, proximity_to_plant, etc. Proximity_to_plant is when
```


```
{"hazard_present": true, "hazard_type": "proximity_to_plant", "persons_at_risk": 1, "equipment_involved": "large mining vehicle", "severity": "medium", "rationale": "Worker is positioned too close to a large mining vehicle, increasing risk of collision"}
```


</details>


<details><summary><code>frame-006.png</code> — 46.11s, 373 tok</summary>


*thinking (1288 chars):*

```
<think>
Got it, let's analyze the image. First, check for hazards. The worker is wearing an orange safety suit and a hard hat, which is good PPE. But wait, the hazard type: let's see. The big equipment is a large vehicle, maybe a loader or excavator. The worker is standing near it. Is there a risk of being struck by the vehicle? The vehicle is large, and the worker is close. So struck_by. Let's check the schema.

hazard_present: true because there's a risk. hazard_type: struck_by. Persons at risk: 1 (the worker). Equipment involved: large mining vehicle (like a loader). Severity: medium, since it's a close proximity to heavy machinery. Rationale: Worker is standing too close to a large mining vehicle with rotating parts, risking being struck.

Wait, check if PPE is violated. The worker has a hard hat and high-visibility vest, so PPE is okay. So no ppe_violation. The hazard is struck_by. Let's confirm.

Yes, the vehicle is a large piece of equipment, and the worker is near it. So hazard_present is true. hazard_type is struck_by. persons_at_risk is 1. equipment_involved: large mining vehicle (or excavator, but short description). severity: medium. Rationale: Worker is positioned too 
```


```
{"hazard_present": true, "hazard_type": "struck_by", "persons_at_risk": 1, "equipment_involved": "large mining vehicle", "severity": "medium", "rationale": "Worker is positioned too close to a large mining vehicle with rotating parts, risking a struck-by incident"}
```


</details>


<details><summary><code>frame-007.png</code> — 42.23s, 340 tok</summary>


*thinking (1161 chars):*

```
<think>
Got it, let's analyze the image. First, check for hazards. The worker is wearing an orange safety suit with reflective stripes and a hard hat, so PPE is okay. But wait, the hazard type: let's see. The big equipment is a large vehicle, maybe a loader or excavator. The worker is near it. Is there a risk of being struck by the vehicle? The vehicle is large, and the worker is close. So struck_by. Let's check the schema.

hazard_present: true because there's a risk. hazard_type: struck_by. Persons at risk: 1 (the worker). Equipment involved: large mining vehicle (like a loader). Severity: medium, since it's a close proximity but not immediate danger. Rationale: Worker is standing near a large mining vehicle with potential for collision.

Wait, check if PPE is violated. The worker has a hard hat and high-visibility suit, so no PPE violation. So hazard_type is struck_by. Let's confirm.

Yes, the worker is in the path of the vehicle, so struck_by. Persons at risk: 1. Equipment: large mining vehicle (like a loader). Severity: medium. Rationale: Worker is positioned close to a large mining vehicle, creating a risk of being struck by the vehicle.
```


```
{"hazard_present": true, "hazard_type": "struck_by", "persons_at_risk": 1, "equipment_involved": "large mining vehicle", "severity": "medium", "rationale": "Worker is positioned close to a large mining vehicle, creating a risk of being struck by the vehicle"}
```


</details>


<details><summary><code>frame-008.png</code> — 35.6s, 290 tok</summary>


*thinking (945 chars):*

```
<think>
Got it, let's analyze the image. First, check for hazards. The worker is in an orange safety suit with a helmet, so PPE is there. But wait, the hazard type: the big machine (like a loader) is close to the worker. The worker is standing near the machine, which is a potential struck-by hazard. Let's see: the machine's auger or bucket is extended, and the worker is in the path. So hazard type is struck_by. Persons at risk: 1. Equipment involved: large mining vehicle (like a loader). Severity: medium, because the machine is moving and could hit the worker. Rationale: Worker is positioned too close to the moving mining vehicle's rotating auger, risking being struck. Let's confirm the schema. Hazard_present is true. Hazard_type: struck_by. Persons_at_risk: 1. Equipment: mining vehicle (or loader). Severity: medium. Rationale: One worker is in close proximity to a large mining vehicle's rotating auger, creating a struck-by hazard.
```


```
{"hazard_present": true, "hazard_type": "struck_by", "persons_at_risk": 1, "equipment_involved": "mining vehicle", "severity": "medium", "rationale": "Worker is positioned too close to the rotating auger of a large mining vehicle, creating a struck-by hazard"}
```


</details>

---

## 5. RTX 3070 re-run (revised windowed bench)

This run uses the revised `vlm_bench` pipeline, not the single-frame bench in sections 1–4, so the numbers are not directly comparable to the 3050 results.

**Setup**

| Item | Value |
|---|---|
| CPU | AMD Ryzen 7 3700X (8C/16T) |
| RAM | 32 GB DDR4-3200 |
| GPU | NVIDIA GeForce RTX 3070, 8 GB VRAM (driver 615.78.02) |
| Platform | WSL2, bare metal (no Docker), ollama 0.32.13 (local server) |
| Model | `qwen3.5:4b` (pre-pulled, warm) |
| Clip | `Auger_to_Worker_Collision.mp4`, 10.01 s |
| Windows | fps=2 → 20 frames → **18 windows** of 3 frames (stride 1) |
| Calls | 18 windows × 2 prompts = **36** |
| Settings | `max_tokens` 512, temperature 0, seed 42 |

Raw results: `rtx3070_window_results.json`.

**Latency and throughput** (per call, 36 calls, 36 ok, 0 errors)

| Prompt | mean wall (s) | median | min–max | tok/s (mean) | gen tok (mean, min–max) | hit 512 cap |
|---|---|---|---|---|---|---|
| open | **4.8** | 4.5 | 3.6–6.7 | 82.2 | 204 (143–264) | 0/18 |
| json | **3.0** | 2.9 | 2.7–5.7 | 82.9 | 85 (75–92) | 0/18 |

Each call sends about 2,020 prompt tokens. Prompt evaluation takes about 1.0 s of each call. Model load was at most 0.6 s because the model was warm.

**Structured output (json prompt)**

| Check | Result |
|---|---|
| Parsed as JSON | 18/18 |
| Exact schema keys | 18/18 |
| `hazard_present` = true | 18/18 |
| `severity` | high 15, medium 2, critical 1 |
| `hazard_type` | proximity_to_plant 16, struck_by 2 |

**What this does and does not show**

- It shows speed and format compliance. It does not show accuracy. This clip has no ground-truth labels, so the hazard calls are unscored.
- The open prompt returned non-empty, structured answers for all 18 windows.
- Against section 1 on the 3050, the jump in tok/s (about 10 to about 82) is real for this run. It is not a clean hardware comparison, because the workload changed (3 frames instead of 1, roughly 2,000 prompt tokens instead of 350–1,200) and the setup changed (WSL2 and a different driver).

**Not run yet**

- Cosmos 3 Edge on this PC. It needs a CUDA-enabled torch and a Hugging Face device-code login.
- The Docker path on this PC. Docker is not wired into this WSL distro yet.
- The other three models from section 1. Only `qwen3.5:4b` is in the current config.

---

## 6. RTX 3070 re-run, Docker path (same bench as section 5)

Same clip, model, settings, and bench as section 5. The only difference is the runtime: the model runs in the official `ollama/ollama` container with GPU access, and the benchmark runs in the `vlm-bench` container over the compose network.

**Setup additions**

| Item | Value |
|---|---|
| Containers | `ollama/ollama:latest` (GPU via `runtime: nvidia`), `vlm-bench` (python:3.12-slim) |
| Discovery | `library=CUDA`, `100% GPU` in `ollama ps` |
| Raw results | `rtx3070_docker_window_results.json` |

**Latency and throughput** (36 calls, 36 ok, 0 errors)

| Prompt | mean wall (s) | median | min–max | tok/s (mean) | gen tok (mean) | hit 512 cap |
|---|---|---|---|---|---|---|
| open | **4.6** | 4.1 | 3.6–6.9 | 83.7 | 199 | 0/18 |
| json | **3.0** | 2.9 | 2.7–5.1 | 85.7 | 90 | 0/18 |

**Structured output (json prompt):** 18/18 parsed.

**Compared with the native WSL run (section 5):** mean wall differs by 0.2 s for open and 0.0 s for json. Throughput is within about 3 tok/s. The Docker path adds no measurable latency overhead for this workload.

**Issues found while running this path**

- The first Docker attempt fell back to CPU, with `CUDA driver version is insufficient` in the ollama log. Later the GPU passthrough broke entirely. A Windows restart of Docker Desktop fixed both.
- The host's own ollama already held port 11434, so the compose service publishes on 11435 instead.
