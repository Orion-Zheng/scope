# How Scope Implements Prompt Switching During Generation

## Question
How does the scope repo implement switching prompts during generation? For example, `pipelines/krea_realtime_video/test.py` only uses one prompt per round of generation, but in the demo they achieve changing prompts during generation.

## Answer

The scope repo implements prompt switching during generation through **two different mechanisms** depending on the use case:

### 1. Offline Testing: Sequential Prompt Switching

In `pipelines/krea_realtime_video/test.py:44-75`, prompts are changed between sequential generation rounds:

```python
for i, prompt in enumerate(prompts):
    should_prepare = i == 0

    pipeline.prepare(prompts=[{"text": prompt}], should_prepare=should_prepare)

    num_frames = 0
    max_output_frames = 81
    while num_frames < max_output_frames:
        output = pipeline()
        num_frames += num_output_frames
        outputs.append(output.detach().cpu())
```

**Key Points:**
- Each iteration calls `pipeline.prepare()` with a new prompt
- The `should_prepare` flag is only `True` on the first iteration
- The pipeline generates multiple frames for each prompt before switching to the next

### 2. Live Streaming: Real-time Dynamic Prompt Switching

For live WebRTC streaming, the architecture is more sophisticated and allows **on-the-fly prompt changes during generation**:

#### Architecture Flow

```
Frontend (React)
    ↓ [WebRTC Data Channel]
WebRTCManager (lib/webrtc.py:224-247)
    ↓ [update_parameters()]
FrameProcessor (lib/frame_processor.py:182-191)
    ↓ [parameters queue]
Worker Loop (lib/frame_processor.py:221-262)
    ↓ [pipeline.prepare()]
KreaRealtimeVideoPipeline (pipelines/krea_realtime_video/pipeline.py:138-191)
    ↓ [PromptBlender]
PromptBlender (pipelines/blending.py)
```

#### Step-by-Step Breakdown

**Step 1: Frontend Sends Parameter Update**

The frontend sends a JSON message via WebRTC data channel containing the new prompt and transition settings:
```javascript
{
  "prompts": [{"text": "new prompt", "weight": 1.0}],
  "transition": {
    "target_prompts": [{"text": "new prompt"}],
    "num_steps": 30,
    "temporal_interpolation_method": "slerp"
  }
}
```

**Step 2: WebRTC Manager Receives Update** (`lib/webrtc.py:224-238`)

```python
@data_channel.on("message")
def on_data_channel_message(message):
    data = json.loads(message)

    # Send parameters to the frame processor
    if session.video_track and hasattr(session.video_track, "frame_processor"):
        session.video_track.frame_processor.update_parameters(data)
```

**Step 3: FrameProcessor Queues Update** (`lib/frame_processor.py:182-191`)

```python
def update_parameters(self, parameters: dict[str, Any]):
    """Update parameters that will be used in the next pipeline call."""
    try:
        self.parameters_queue.put_nowait(parameters)
    except queue.Full:
        logger.info("Parameter queue full, dropping parameter update")
        return False
```

**Step 4: Worker Loop Applies Update** (`lib/frame_processor.py:224-262`)

The worker loop continuously processes frames and checks for parameter updates:

```python
def process_chunk(self):
    # Check if there are new parameters
    new_parameters = self.parameters_queue.get_nowait()
    if new_parameters != self.parameters:
        self.parameters = {**self.parameters, **new_parameters}
        logger.info(f"Updated parameters: {self.parameters}")

    # Prepare pipeline with new parameters
    requirements = pipeline.prepare(
        should_prepare=not self.is_prepared or reset_cache,
        **self.parameters
    )

    # Generate frames with updated parameters
    output = pipeline(input, **call_params)
```

**Step 5: Pipeline Handles Prompt Change** (`pipelines/krea_realtime_video/pipeline.py:138-191`)

The pipeline's `prepare()` method detects prompt changes and handles transitions:

```python
def prepare(self, should_prepare: bool = False, **kwargs) -> Requirements | None:
    prompts = kwargs.get("prompts", None)
    transition = kwargs.get("transition", None)
    prompt_interpolation_method = kwargs.get("prompt_interpolation_method", "linear")

    # Check if prompts changed using prompt blender
    if self.prompt_blender.should_update(prompts, prompt_interpolation_method):
        logger.info("prepare: Initiating pipeline prepare for prompt update")
        should_prepare = True

    # Handle prompt transition requests
    with torch.autocast(str(self.device), dtype=self.dtype):
        should_prepare_from_transition, target_prompts = handle_transition_prepare(
            transition, self.prompt_blender, self.stream.text_encoder
        )

    if should_prepare:
        self._apply_prompt_blending(
            prompts,
            prompt_interpolation_method,
            denoising_step_list,
            init_cache,
            kv_cache_attention_bias,
        )
```

### 3. The PromptBlender: The Key Innovation

The `PromptBlender` class (`pipelines/blending.py:199-446`) is the core component that enables smooth prompt transitions:

#### Features

**A. Prompt Caching** (`blending.py:274-317`)
- Caches encoded prompt embeddings in an LRU cache (max 10 prompts by default)
- Avoids re-encoding the same prompts repeatedly
- Uses OrderedDict for efficient LRU eviction

**B. Weighted Blending** (`blending.py:76-108`)
- Supports blending multiple prompts with custom weights
- Two interpolation methods:
  - **Linear**: Weighted average with magnitude preservation
  - **SLERP** (Spherical Linear Interpolation): Smooth interpolation on the embedding sphere

**C. Smooth Temporal Transitions** (`blending.py:319-393`)

This is the **magic** that enables prompt changes during generation:

```python
def start_transition(
    self,
    target_prompts,
    num_steps: int,
    temporal_interpolation_method: str,
    text_encoder,
) -> None:
    """Start a temporal transition from current blend to target blend.

    This pre-computes interpolated embeddings.
    """
    # Pre-compute interpolation steps
    t_values = torch.linspace(0, 1, steps=num_steps).to(self.device)

    interpolated_embeddings = []
    for _i, t in enumerate(t_values):
        if temporal_interpolation_method == "slerp":
            interpolated = slerp(
                self._current_blend_embedding, target_blend, t.item()
            )
        else:
            # Linear interpolation
            interpolated = torch.lerp(
                self._current_blend_embedding, target_blend, t
            )
        interpolated_embeddings.append(interpolated.detach())

    # Store interpolated embeddings in queue
    self._transition_queue = interpolated_embeddings
    self._state = BlenderState.TRANSITIONING
```

**D. Per-Frame Embedding Updates** (`blending.py:395-432`)

On each generation call, the pipeline retrieves the next embedding:

```python
def get_next_embedding(self, text_encoder) -> torch.Tensor | None:
    """Get the next embedding, either from transition queue or current blend."""

    # If transitioning, pop from queue
    if self._state == BlenderState.TRANSITIONING and self._transition_queue:
        next_embedding = self._transition_queue.pop(0)

        # Reset cross-attention cache for model to respond to new embedding
        if self._cache_reset_callback:
            self._cache_reset_callback()

        # Update cached current blend as we progress
        self._current_blend_embedding = next_embedding

        if not self._transition_queue:
            self._state = BlenderState.IDLE

        return next_embedding

    # Otherwise, return current blend
    return self._encode_and_blend(text_encoder)
```

This is called in the pipeline's `__call__()` method (`pipeline.py:193-210`):

```python
def __call__(self, _: torch.Tensor | list[torch.Tensor] | None = None):
    # Update prompt embedding for this generation call
    with torch.autocast(str(self.device), dtype=self.dtype):
        next_embedding = self.prompt_blender.get_next_embedding(
            self.stream.text_encoder
        )

    if next_embedding is not None:
        next_embedding = next_embedding.to(dtype=self.dtype)
        self.stream.conditional_dict = {"prompt_embeds": next_embedding}

    return self.stream()
```

### Key Differences: Test vs Live Streaming

| Aspect | test.py (Offline) | Live Streaming (WebRTC) |
|--------|-------------------|------------------------|
| **Prompt Update** | Sequential (between generations) | Real-time (during generation) |
| **Transition** | Instant (hard cut) | Smooth (interpolated over N steps) |
| **Caching** | No caching | LRU cache for embeddings |
| **Communication** | Direct Python calls | WebRTC data channel |
| **Blending** | Single prompt | Multiple prompts with weights |
| **Interpolation** | None | Linear or SLERP |

### Example Transition Flow

Let's say you're generating video and want to change from "a cat" to "a dog" over 30 frames:

1. **Frame 0-29**: Generating with embedding for "a cat"
2. **User changes prompt to "a dog"**
3. **PromptBlender pre-computes 30 interpolated embeddings** between "a cat" and "a dog"
4. **Frame 30**: Uses embedding at t=0.0 (100% cat, 0% dog)
5. **Frame 31**: Uses embedding at t=0.033 (96.7% cat, 3.3% dog)
6. **Frame 32**: Uses embedding at t=0.066 (93.4% cat, 6.6% dog)
7. **...**
8. **Frame 59**: Uses embedding at t=1.0 (0% cat, 100% dog)
9. **Frame 60+**: Continues with "a dog" embedding

This creates a **smooth, visually pleasing transition** instead of a jarring cut.

### Cache Reset During Transitions

An important detail: The PromptBlender calls a `cache_reset_callback` when popping each transition embedding (`blending.py:416-418`).

For Krea Realtime Video pipeline, this resets the cross-attention cache (`pipeline.py:131-136`):

```python
def _reset_cache_for_transition(self):
    """Reset cross-attention cache for prompt transitions."""
    generator_param = next(self.stream.generator.model.parameters())
    self.stream._initialize_crossattn_cache(
        batch_size=1, dtype=generator_param.dtype, device=generator_param.device
    )
```

This ensures the diffusion model **responds to the changing prompt embeddings** rather than using stale cached attention values.

## Summary

The scope repo achieves prompt switching during generation through:

1. **WebRTC Data Channel** for real-time parameter updates from frontend to backend
2. **FrameProcessor** for queueing and applying parameter updates asynchronously
3. **PromptBlender** for:
   - Caching prompt embeddings (avoid re-encoding)
   - Blending multiple prompts with weights
   - Pre-computing smooth transitions between prompts
   - Providing per-frame embeddings during transitions
4. **Cache Reset Callbacks** to ensure the model responds to prompt changes

This architecture enables **seamless, smooth transitions** between prompts during live video generation, which is what you see in the demos.
