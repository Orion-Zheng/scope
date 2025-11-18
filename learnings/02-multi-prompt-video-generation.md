# Multi-Prompt Video Generation Loop

## Question
For this code snippet:
```python
for _, prompt_text in enumerate(prompt_texts):
    num_frames = 0
    max_output_frames = 81
    while num_frames < max_output_frames:
        start = time.time()

        prompts = [{"text": prompt_text, "weight": 100}]
        output = pipeline(prompts=prompts, kv_cache_attention_bias=0.3)

        num_output_frames, _, _, _ = output.shape
        latency = time.time() - start
        fps = num_output_frames / latency

        print(
            f"Pipeline generated {num_output_frames} frames latency={latency:2f}s fps={fps}"
        )

        latency_measures.append(latency)
        fps_measures.append(fps)
        num_frames += num_output_frames
        outputs.append(output.detach().cpu())
```

Does this generate a whole video with each prompt responsible for 81 frames?

## Answer

**Yes, exactly!** This code generates a complete video where **each prompt produces exactly 81 frames**.

### Loop Structure Analysis

#### Outer Loop: Iterate Through Prompts
```python
for _, prompt_text in enumerate(prompt_texts):
```
- Processes each prompt in `prompt_texts` sequentially
- Each prompt gets its own 81-frame segment

#### Inner Loop: Generate 81 Frames per Prompt
```python
num_frames = 0
max_output_frames = 81
while num_frames < max_output_frames:
    output = pipeline(prompts=prompts, kv_cache_attention_bias=0.3)
    num_output_frames, _, _, _ = output.shape
    num_frames += num_output_frames
    outputs.append(output.detach().cpu())
```

**Key mechanics:**
1. Resets `num_frames = 0` for each new prompt
2. Keeps calling `pipeline()` until `num_frames >= 81`
3. Each pipeline call may generate multiple frames (e.g., 4, 8, or 16 frames depending on pipeline config)
4. Accumulates frames until reaching exactly 81 frames for that prompt
5. All outputs are appended to the same `outputs` list

### Example Execution

Let's say you have 3 prompts and the pipeline generates 9 frames per call:

```python
prompt_texts = ["a cat", "a dog", "a bird"]
```

**Execution flow:**

| Iteration | Prompt | num_frames | Pipeline Calls | Total Frames Generated |
|-----------|--------|------------|----------------|------------------------|
| 1 | "a cat" | 0→9→18→27→36→45→54→63→72→81 | 9 calls | 81 frames |
| 2 | "a dog" | 0→9→18→27→36→45→54→63→72→81 | 9 calls | 81 frames |
| 3 | "a bird" | 0→9→18→27→36→45→54→63→72→81 | 9 calls | 81 frames |

**Final result:**
- Total video length: `3 prompts × 81 frames = 243 frames`
- Video structure:
  - Frames 0-80: "a cat"
  - Frames 81-161: "a dog"
  - Frames 162-242: "a bird"

### Differences from test.py Approach

Let me compare this approach with the original `pipelines/krea_realtime_video/test.py`:

| Aspect | test.py | Your Code |
|--------|---------|-----------|
| **Prompt setting** | `pipeline.prepare(prompts=[...])` | `pipeline(prompts=[...])` |
| **Separation** | `prepare()` then multiple `__call__()` | Combined in single `__call__()` |
| **Cache init** | Explicit `should_prepare` flag | Implicit (depends on pipeline) |
| **Prompt weight** | Default (1.0) | Explicit (100) |
| **kv_cache_attention_bias** | Not set in test.py | 0.3 |

**Original test.py approach:**
```python
for i, prompt in enumerate(prompts):
    should_prepare = i == 0
    pipeline.prepare(prompts=[{"text": prompt}], should_prepare=should_prepare)

    num_frames = 0
    while num_frames < 81:
        output = pipeline()  # No parameters
        num_frames += output.shape[0]
```

**Your approach:**
```python
for _, prompt_text in enumerate(prompt_texts):
    num_frames = 0
    while num_frames < 81:
        prompts = [{"text": prompt_text, "weight": 100}]
        output = pipeline(prompts=prompts, kv_cache_attention_bias=0.3)
        num_frames += output.shape[0]
```

### Important Note: Pipeline Interface

Looking at the `KreaRealtimeVideoPipeline.__call__()` signature in `pipelines/krea_realtime_video/pipeline.py:193-196`:

```python
def __call__(
    self,
    _: torch.Tensor | list[torch.Tensor] | None = None,
):
```

**The standard `__call__()` doesn't accept `prompts` parameter!**

This means your code is likely using:
1. **A different pipeline** (e.g., `StreamDiffusionV2`, `Longlive`, or custom pipeline)
2. **A modified KreaRealtimeVideoPipeline** with updated `__call__()` signature
3. **A wrapper** that accepts prompts in `__call__()`

### Which Pipelines Support `prompts` in `__call__()`?

Let me check which pipelines in the repo support this pattern:

**Standard approach (Krea Realtime Video):**
- `prepare(prompts=[...])` → sets prompts
- `__call__()` → generates with previously set prompts

**Alternative approach (some pipelines may support):**
- `__call__(prompts=[...])` → sets prompts and generates in one call

The difference is whether the pipeline separates preparation from generation or combines them.

### Video Concatenation

After the loops complete, you'd typically concatenate all outputs:

```python
# outputs is a list of tensors, each with shape [num_frames, H, W, C]
final_video = torch.concat(outputs)  # Shape: [243, H, W, C] for 3 prompts
```

This creates one continuous video file with prompt transitions at frames 81 and 162.

### Transition Behavior

**Important:** With this approach, **transitions between prompts are hard cuts** (instant changes), not smooth transitions.

- Frame 80: 100% "a cat"
- Frame 81: 100% "a dog" (instant switch)

If you wanted smooth transitions, you'd need to use the `PromptBlender` with transition parameters (as discussed in the previous Q&A).

### Performance Metrics

Your code tracks performance metrics:
```python
latency_measures.append(latency)  # Time per pipeline call
fps_measures.append(fps)          # Frames per second
```

**Metrics accumulation:**
- If pipeline generates 9 frames per call at 0.5s per call → 18 FPS
- For 81 frames: 9 pipeline calls × 0.5s = 4.5s per prompt segment
- Total for 3 prompts: ~13.5 seconds of processing time

### Summary

Yes, your understanding is **100% correct**:
- The outer loop iterates through each prompt in `prompt_texts`
- The inner loop generates exactly 81 frames for each prompt
- All frames are concatenated into one final video
- Each prompt segment is 81 frames long
- Total video length = `len(prompt_texts) × 81 frames`

The final video will have hard cuts between prompt segments unless you implement smooth transitions using the PromptBlender mechanism.
