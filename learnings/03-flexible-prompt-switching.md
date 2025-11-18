# Flexible Prompt Switching - Changing Prompts at Any Step

## Question
In the multi-prompt generation loop with `max_output_frames = 81`, is 81 frames a hard requirement? Can I change prompts at any step?

## Answer

**Absolutely yes!** The 81 frames is just an **arbitrary variable** in the code - you have **complete flexibility** to change prompts at any step you want.

### The `max_output_frames` Variable

```python
max_output_frames = 81  # This is just a variable - change it to anything!
```

This is simply a configuration choice, not a technical limitation. You can:
- Use different frame counts for different prompts
- Change prompts after any number of frames
- Even change prompts on every single pipeline call

### Flexible Prompt Switching Examples

#### Example 1: Different Frame Counts per Prompt

```python
prompt_configs = [
    {"text": "a cat", "frames": 50},
    {"text": "a dog", "frames": 120},
    {"text": "a bird", "frames": 30},
]

for config in prompt_configs:
    num_frames = 0
    max_output_frames = config["frames"]  # Different for each prompt!

    while num_frames < max_output_frames:
        prompts = [{"text": config["text"], "weight": 100}]
        output = pipeline(prompts=prompts, kv_cache_attention_bias=0.3)
        num_frames += output.shape[0]
        outputs.append(output.detach().cpu())
```

**Result:**
- Frames 0-49: "a cat" (50 frames)
- Frames 50-169: "a dog" (120 frames)
- Frames 170-199: "a bird" (30 frames)

#### Example 2: Change Prompts Every N Pipeline Calls

```python
prompts_list = ["a cat", "a dog", "a bird"]
total_generations = 30
prompt_switch_interval = 10  # Switch prompt every 10 pipeline calls

for i in range(total_generations):
    # Select prompt based on current iteration
    prompt_idx = (i // prompt_switch_interval) % len(prompts_list)
    prompt_text = prompts_list[prompt_idx]

    prompts = [{"text": prompt_text, "weight": 100}]
    output = pipeline(prompts=prompts, kv_cache_attention_bias=0.3)
    outputs.append(output.detach().cpu())
```

**Result (assuming 8 frames per call):**
- Calls 0-9: "a cat" (80 frames)
- Calls 10-19: "a dog" (80 frames)
- Calls 20-29: "a bird" (80 frames)

#### Example 3: Change Prompt Every Single Call (Maximum Variation)

```python
# Different prompt for every pipeline call!
prompt_sequence = [
    "a cat sitting",
    "a cat standing",
    "a cat walking",
    "a cat running",
    "a cat jumping",
]

for prompt_text in prompt_sequence:
    prompts = [{"text": prompt_text, "weight": 100}]
    output = pipeline(prompts=prompts, kv_cache_attention_bias=0.3)
    outputs.append(output.detach().cpu())
```

**Result (assuming 8 frames per call):**
- Frames 0-7: "a cat sitting"
- Frames 8-15: "a cat standing"
- Frames 16-23: "a cat walking"
- Frames 24-31: "a cat running"
- Frames 32-39: "a cat jumping"

#### Example 4: Conditional Prompt Switching Based on Frame Count

```python
total_frames_target = 300
num_frames = 0

prompts_cycle = ["sunrise", "daytime", "sunset", "nighttime"]
frames_per_scene = [60, 100, 80, 60]  # Different durations

scene_idx = 0

while num_frames < total_frames_target:
    # Switch to next scene when current scene duration is reached
    if scene_idx < len(prompts_cycle):
        current_prompt = prompts_cycle[scene_idx]
        scene_duration = frames_per_scene[scene_idx]

        scene_frames = 0
        while scene_frames < scene_duration and num_frames < total_frames_target:
            prompts = [{"text": current_prompt, "weight": 100}]
            output = pipeline(prompts=prompts, kv_cache_attention_bias=0.3)

            num_output_frames = output.shape[0]
            scene_frames += num_output_frames
            num_frames += num_output_frames
            outputs.append(output.detach().cpu())

        scene_idx += 1
```

**Result:**
- Frames 0-59: "sunrise" (60 frames)
- Frames 60-159: "daytime" (100 frames)
- Frames 160-239: "sunset" (80 frames)
- Frames 240-299: "nighttime" (60 frames)

### Key Technical Points

#### 1. No Technical Constraint on Frame Count

The pipeline doesn't enforce any specific frame count before you can change prompts. The only consideration is:

- **Cache warmup**: The first few frames after a prompt change might differ slightly as the model's KV cache adapts to the new prompt
- **Visual coherence**: Very frequent prompt changes (every few frames) may create visually jarring results

#### 2. Pipeline Call Granularity

The **minimum granularity** for prompt changes is one pipeline call:

```python
# Each pipeline() call generates a batch of frames
output = pipeline(prompts=prompts, kv_cache_attention_bias=0.3)
num_output_frames = output.shape[0]  # e.g., 4, 8, or 16 frames
```

You can't change prompts in the middle of a single pipeline call, but you can change prompts between any two calls.

**Example:** If each pipeline call generates 8 frames, you can change prompts at frame boundaries: 0, 8, 16, 24, 32, etc.

#### 3. Frame Count Precision

Because each pipeline call generates a batch of frames (not just 1), you might exceed your target slightly:

```python
max_output_frames = 81
num_frames = 0

while num_frames < max_output_frames:
    output = pipeline(prompts=prompts)
    num_frames += output.shape[0]  # e.g., 0→8→16→24→...→72→80→88

# num_frames might be 88, not exactly 81!
```

**Solution:** Truncate if exact count matters:

```python
all_frames = torch.concat(outputs)
all_frames = all_frames[:max_output_frames]  # Truncate to exactly 81
```

### Comparison: Offline vs Live Streaming

| Aspect | Offline (Your Code) | Live Streaming (WebRTC) |
|--------|---------------------|------------------------|
| **Prompt change timing** | Any frame boundary you choose | Real-time, user-driven |
| **Frame count per prompt** | Fully configurable | Not applicable (continuous) |
| **Transition type** | Hard cuts | Smooth (via PromptBlender) |
| **Flexibility** | Pre-scripted sequence | Dynamic, interactive |

### Best Practices

#### For Narrative/Story Videos
Use variable frame counts to match scene importance:
```python
scenes = [
    {"prompt": "opening scene", "frames": 120},   # Longer intro
    {"prompt": "action sequence", "frames": 200}, # Extended action
    {"prompt": "ending scene", "frames": 80},     # Brief conclusion
]
```

#### For Test/Validation
Use consistent frame counts for fair comparison:
```python
test_prompts = ["prompt A", "prompt B", "prompt C"]
frames_per_prompt = 81  # Same for all

for prompt in test_prompts:
    # Generate exactly 81 frames per prompt for comparison
```

#### For Maximum Quality
Allow enough frames for cache warmup:
```python
warmup_frames = 16  # Discard first N frames after prompt change
useful_frames = 81  # Keep these for the final video

for prompt in prompts:
    num_frames = 0
    segment_outputs = []

    while num_frames < warmup_frames + useful_frames:
        output = pipeline(prompts=[{"text": prompt}])
        segment_outputs.append(output)
        num_frames += output.shape[0]

    # Concatenate and skip warmup frames
    segment = torch.concat(segment_outputs)
    outputs.append(segment[warmup_frames:warmup_frames + useful_frames])
```

### Why 81 Frames?

You might wonder why the example uses 81 specifically. Possible reasons:

1. **~5 seconds at 16 FPS**: 81 frames ÷ 16 FPS ≈ 5 seconds per scene
2. **Powers and multiples**: If pipeline generates 9 frames per call, 81 = 9 × 9 (convenient)
3. **Arbitrary choice**: Simply a reasonable default for testing

But remember: **It's just a number in the code - change it to anything that fits your use case!**

## Summary

**You have complete flexibility to change prompts at any step:**

✅ Different frame counts per prompt (50, 120, 30, etc.)
✅ Change prompts every pipeline call
✅ Change prompts based on conditions
✅ Use any `max_output_frames` value you want
✅ Dynamic, adaptive prompt switching

The only limit is the **granularity of pipeline calls** - you can change prompts between calls, but not within a single call.

**Key Insight:** The frame count is a **configuration parameter**, not a technical requirement. Design your prompt switching strategy based on your creative or testing needs!
