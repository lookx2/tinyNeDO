extends RefCounted
## Tiny-NeDO v2 GPU solver for a single rigged patch (1–64 points).
## Targets, accelerations, capsule endpoints and returned offsets share a coordinate frame.
const SHADER := preload("shaders/patch_v2.glsl")
const WEIGHTS := preload("weights_v2.tres")
const CAPACITY := 64
# Static graph layout in patch_v2.glsl, in bytes.
const GROUP_MASKS := CAPACITY * 4
const NODE_RANGES := GROUP_MASKS + CAPACITY * 8
const NEIGHBORS := NODE_RANGES + CAPACITY * 8
enum Pass { PREDICT, ENCODE, RESTRICT, COARSE_FIRST, COARSE_SECOND, DIRECTION, APPLY }
var texture := Texture2DRD.new()
var iterations := 2
var last_gpu_ms := -1.0
var last_gpu_frame := -1
var _rd: RenderingDevice
var _rids: Array[RID] = []
var _pipelines: Array[RID] = []
var _set: RID
var _output: RID
var _frame: RID
var _count: int
var _groups: int
var _caps: int
var _opened := Semaphore.new()
var _active := false
static var _gpu_weights := PackedByteArray()

func initialize(rest: PackedVector3Array, edges: Array, groups: PackedInt32Array, capsule_count: int) -> bool:
	_count = rest.size()
	_caps = capsule_count
	if _count < 1 or _count > CAPACITY or groups.size() != _count or _caps < 0 or _caps > CAPACITY/2:
		return false
	for group in groups:
		if group < 0: return false
		_groups = maxi(_groups, group + 1)
	if _groups > _count or RenderingServer.get_rendering_device() == null:
		return false
	var graph := PackedByteArray()
	graph.resize(NEIGHBORS)
	var adjacent: Array[Dictionary] = []
	for i in _count:
		graph.encode_s32(i*4, groups[i])
		_link_groups(graph, groups[i], groups[i])
		adjacent.append({})
		adjacent[i][i] = 0.0
	for edge in edges:
		var a: int = edge[0]
		var b: int = edge[1]
		if a < 0 or b < 0 or a >= _count or b >= _count: return false
		var length_m := rest[a].distance_to(rest[b])
		if length_m > 0.0:
			adjacent[a][b] = length_m
			adjacent[b][a] = length_m
		_link_groups(graph, groups[a], groups[b])
		_link_groups(graph, groups[b], groups[a])
	var offset := 0
	for i in _count:
		# Keep accumulation in vertex-index order, including the node itself.
		var indices := adjacent[i].keys()
		indices.sort()
		graph.encode_s32(NODE_RANGES + 8*i, offset)
		graph.encode_s32(NODE_RANGES + 8*i + 4, offset + indices.size())
		graph.resize(NEIGHBORS + 8*(offset + indices.size()))
		for j in indices:
			graph.encode_s32(NEIGHBORS + 8*offset, j)
			graph.encode_float(NEIGHBORS + 8*offset + 4, adjacent[i][j])
			offset += 1
	RenderingServer.call_on_render_thread(_open.bind(graph))
	_opened.wait()
	if _active:
		texture.texture_rd_rid = _output
	return _active

func _link_groups(graph: PackedByteArray, a: int, b: int):
	var byte := GROUP_MASKS + a*8 + (b >> 3)
	graph[byte] |= 1 << (b % 8)

func _own(rid: RID) -> RID:
	if rid.is_valid(): _rids.append(rid)
	return rid

static func _packed_weights() -> PackedByteArray:
	if not _gpu_weights.is_empty(): return _gpu_weights
	var checkpoint: PackedByteArray = WEIGHTS.get_meta("packed")
	var scalar := PackedFloat32Array()
	scalar.resize(checkpoint.size() / 2)
	for i in scalar.size():
		scalar[i] = checkpoint.decode_half(2*i)
	var tiled := scalar.duplicate()
	# Each GPU lane reads four consecutive input coefficients for its neuron.
	# Biases, input projection and three-component heads retain checkpoint order.
	for layer in [Vector3i(416,32,32), Vector3i(1536,32,32), Vector3i(2592,32,64),
			Vector3i(4704,64,32), Vector3i(6784,32,32), Vector3i(7972,32,32),
			Vector3i(9160,32,32), Vector3i(10216,32,32)]:
		for first in range(0, layer.y, 4):
			for output in layer.z:
				for k in 4:
					tiled[layer.x + first*layer.z + 4*output+k] = scalar[layer.x + (first+k)*layer.z + output]
	_gpu_weights = tiled.to_byte_array()
	return _gpu_weights

func _open(graph: PackedByteArray):
	_rd = RenderingServer.get_rendering_device()
	var shader := _own(_rd.shader_create_from_spirv(SHADER.get_spirv()))
	if shader.is_valid():
		for pass_id in Pass.size():
			var specialization := RDPipelineSpecializationConstant.new()
			specialization.constant_id = 0
			specialization.value = pass_id
			var pipeline := _own(_rd.compute_pipeline_create(shader, [specialization]))
			if not pipeline.is_valid(): break
			_pipelines.append(pipeline)
	if _pipelines.size() == Pass.size():
		var fmt := RDTextureFormat.new()
		fmt.width = CAPACITY
		fmt.height = 2
		fmt.format = RenderingDevice.DATA_FORMAT_R32G32B32A32_SFLOAT
		fmt.usage_bits = RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT
		var zero := PackedByteArray()
		zero.resize(CAPACITY*2*16)
		_output = _own(_rd.texture_create(fmt, RDTextureView.new(), [zero]))
		var weights := _packed_weights()
		_frame = _own(_rd.storage_buffer_create(16*(CAPACITY+2*_caps)))
		var resources := [
			_own(_rd.storage_buffer_create(weights.size(),weights)),
			_own(_rd.storage_buffer_create(_count*(7*16+96*4))),
			_own(_rd.storage_buffer_create(graph.size(),graph)),_frame,
			_own(_rd.storage_buffer_create(16+3*CAPACITY*32*4)),_output]
		var uniforms: Array[RDUniform] = []
		for i in resources.size():
			if not resources[i].is_valid(): break
			var uniform := RDUniform.new()
			uniform.uniform_type = RenderingDevice.UNIFORM_TYPE_IMAGE if i == 5 else RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
			uniform.binding = i
			uniform.add_id(resources[i])
			uniforms.append(uniform)
		if uniforms.size()==resources.size():
			_set = _own(_rd.uniform_set_create(uniforms,shader,0))
			_active = _set.is_valid()
	if not _active: _free()
	_opened.post()

func advance(frame: PackedByteArray, dt: float, acceleration: Vector3, reset: bool):
	if not _active or dt <= 0. or frame.size() != 16*(CAPACITY+2*_caps): return
	RenderingServer.call_on_render_thread(_dispatch.bind(frame,dt,acceleration,reset,iterations))

func _dispatch(frame: PackedByteArray, dt: float, accel: Vector3, reset: bool, steps: int):
	# Godot returns the last completed timestamp frame. Match our own pair.
	var sample_frame := _rd.get_captured_timestamps_frame()
	if last_gpu_frame != sample_frame:
		var begin := -1
		for k in _rd.get_captured_timestamps_count():
			match _rd.get_captured_timestamp_name(k):
				"tinyNeDO begin": begin = _rd.get_captured_timestamp_gpu_time(k)
				"tinyNeDO end":
					if begin >= 0:
						last_gpu_ms = float(_rd.get_captured_timestamp_gpu_time(k)-begin)/1000000.
						last_gpu_frame = sample_frame
	_rd.capture_timestamp("tinyNeDO begin")
	_rd.buffer_update(_frame,0,frame.size(),frame)
	var pc := PackedByteArray()
	pc.resize(48)
	pc.encode_s32(4,_count)
	pc.encode_s32(8,_groups)
	pc.encode_s32(12,_caps)
	pc.encode_float(16,dt)
	pc.encode_float(20,1. if reset else 0.)
	pc.encode_float(32,accel.x)
	pc.encode_float(36,accel.y)
	pc.encode_float(40,accel.z)
	var list := _rd.compute_list_begin()
	var count_steps := maxi(1, steps)
	var dispatches := 1 + count_steps * Pass.APPLY
	for k in dispatches:
		var pass_id := Pass.PREDICT if k == 0 else 1 + (k-1) % Pass.APPLY
		var final_dispatch := k == dispatches-1
		_rd.compute_list_bind_compute_pipeline(list, _pipelines[pass_id])
		if k == 0: _rd.compute_list_bind_uniform_set(list, _set, 0)
		pc.encode_s32(0, int(final_dispatch))
		_rd.compute_list_set_push_constant(list, pc, pc.size())
		var groups := 1
		if pass_id == Pass.ENCODE or pass_id == Pass.DIRECTION: groups = _count
		elif pass_id >= Pass.RESTRICT and pass_id <= Pass.COARSE_SECOND: groups = _groups
		_rd.compute_list_dispatch(list, groups, 1, 1)
		if not final_dispatch: _rd.compute_list_add_barrier(list)
	_rd.compute_list_end()
	_rd.capture_timestamp("tinyNeDO end")

func close():
	if _active:
		_active=false
		texture.texture_rd_rid=RID()
		RenderingServer.call_on_render_thread(_free)

func _free():
	_pipelines.clear()
	_rids.reverse()
	for rid in _rids: _rd.free_rid(rid)
	_rids.clear()

