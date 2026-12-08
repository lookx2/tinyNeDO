# tinyNeDO for Godot 4 (`RenderingDevice`)

### Small rigged cloth patches

`addons/tinynedo/patch_solver.gd` runs the pretrained v2 optimizer on one connected cage of up to 64 points. It uses Godot's global rendering device and returns a `Texture2DRD` that a character material can sample directly. The checkpoint is embedded in `weights_v2.tres` for Android export.

Call `initialize(rest_positions, edges, group_ids, capsule_count)` once. Each edge is a pair of point indices. Groups describe connected coarse patches. Each call to `advance` takes 64 padded float32 position vectors (xyz pose target, w = 0 for a pin or 1 for a free point), followed by two float32 vectors per capsule (xyz endpoint, w radius). Supply the frame interval, acceleration, and a reset flag after a teleport. The first texture row gives offsets from the pose targets. The second row contains the capsule endpoints. Call `close` when the instance exits.

The physics model uses length springs, pose attachment, and body capsules. The graph encoder, two-level coarse correction, direction head, and scale head use the bundled Tiny-NeDO v2 weights. Each GPU workgroup evaluates one point's network with a lane per output channel. Self-collision and garment layers are outside this solver's scope.

At initialization the solver builds sorted neighbor lists and expands the FP16 checkpoint into FP32 tiles. Each neural lane loads four weights at a time and accumulates them in checkpoint order. The two-iteration solve uses 13 compute dispatches. The GPU holds approximately 44 KiB of weights per patch.

## Trying the patch solver

Copy `addons/tinynedo` into your Godot project. Instantiate `preload("res://addons/tinynedo/patch_solver.gd").new()` from your character integration. Use a compute-capable renderer and check the result of `initialize` before enabling the material that samples the texture. The shader is imported directly by Godot. This path was tested with the Godot 4.7.2 Mobile renderer on a Galaxy Tab S7+ using Vulkan.

The upstream `tiny_nedo_cloth.gd` node is a separate scaffold. It sets up buffers and a pipeline. Frame dispatch and garment rendering on this branch go through the patch solver and the host character's material.
