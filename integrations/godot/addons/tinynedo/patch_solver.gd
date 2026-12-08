extends RefCounted
## Tiny-NeDO v2 GPU solver for a single rigged patch (1–64 points).
## Targets, accelerations, capsule endpoints and returned offsets share a coordinate frame.
const SHADER := preload("shaders/patch_v2.glsl")
const WEIGHTS := preload("weights_v2.tres")
const CAPACITY := 64
var texture := Texture2DRD.new()
var iterations := 2
var last_gpu_ms := -1.0
var last_gpu_frame := -1
var _rd: RenderingDevice
var _rids: Array[RID] = []
var _pipeline: RID
var _set: RID
var _output: RID
var _frame: RID
var _count: int
var _groups: int
var _caps: int
var _adjacency := PackedByteArray()
var _opened := Semaphore.new()
var _active := false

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
	graph.resize(4*(CAPACITY + CAPACITY*CAPACITY))
	_adjacency.resize(_groups*16)
	for i in _count:
		graph.encode_s32(i*4, groups[i])
		_link_groups(groups[i],groups[i])
	for edge in edges:
		var a: int = edge[0]
		var b: int = edge[1]
		if a < 0 or b < 0 or a >= _count or b >= _count: return false
		var length_m := rest[a].distance_to(rest[b])
		graph.encode_float(4*(CAPACITY+a*CAPACITY+b),length_m)
		graph.encode_float(4*(CAPACITY+b*CAPACITY+a),length_m)
		_link_groups(groups[a],groups[b])
		_link_groups(groups[b],groups[a])
	RenderingServer.call_on_render_thread(_open.bind(graph))
	_opened.wait()
	if _active:
		texture.texture_rd_rid = _output
	return _active

func _link_groups(a: int, b: int):
	var byte := a*16 + (b >> 3)
	_adjacency[byte] |= 1 << (b % 8)

func _own(rid: RID) -> RID:
	if rid.is_valid(): _rids.append(rid)
	return rid

func _open(graph: PackedByteArray):
	_rd = RenderingServer.get_rendering_device()
	var shader := _own(_rd.shader_create_from_spirv(SHADER.get_spirv()))
	if shader.is_valid():
		_pipeline = _own(_rd.compute_pipeline_create(shader))
	if _pipeline.is_valid():
		var fmt := RDTextureFormat.new()
		fmt.width = CAPACITY
		fmt.height = 2
		fmt.format = RenderingDevice.DATA_FORMAT_R32G32B32A32_SFLOAT
		fmt.usage_bits = RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT
		var zero := PackedByteArray()
		zero.resize(CAPACITY*2*16)
		_output = _own(_rd.texture_create(fmt, RDTextureView.new(), [zero]))
		var weights: PackedByteArray = WEIGHTS.get_meta("packed")
		_frame = _own(_rd.storage_buffer_create(16*(CAPACITY+2*_caps+_groups)))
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
	frame.append_array(_adjacency)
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
	_rd.compute_list_bind_compute_pipeline(list,_pipeline)
	_rd.compute_list_bind_uniform_set(list,_set,0)
	for k in range(1+8*maxi(1,steps)):
		var pass_id := 0 if k==0 else (k-1)%8+1
		pc.encode_s32(0,pass_id)
		_rd.compute_list_set_push_constant(list,pc,pc.size())
		var groups := 1
		if pass_id==2 or pass_id==6: groups=_count
		elif pass_id>=3 and pass_id<=5: groups=_groups
		_rd.compute_list_dispatch(list,groups,1,1)
		if k < 8*maxi(1,steps): _rd.compute_list_add_barrier(list)
	_rd.compute_list_end()
	_rd.capture_timestamp("tinyNeDO end")

func close():
	if _active:
		_active=false
		texture.texture_rd_rid=RID()
		RenderingServer.call_on_render_thread(_free)

func _free():
	_rids.reverse()
	for rid in _rids: _rd.free_rid(rid)
	_rids.clear()

