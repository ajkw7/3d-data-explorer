struct Camera {
    view_proj: mat4x4<f32>,
};

@group(0)
@binding(0)
var<uniform> camera: Camera;

struct VertexInput {
    // Per-vertex: one of the 8 corners of the unit cube, in
    // model-local space (see CUBE_VERTICES in src/renderer/geometry.rs).
    @location(0)
    position: vec3<f32>,

    // Per-instance: the item's world-space position (see
    // Instance::position / Instance::layout in
    // src/renderer/geometry.rs).
    @location(1)
    instance_position: vec3<f32>,

    // Per-instance: the item's language color (see Instance::color).
    @location(2)
    color: vec3<f32>,

    // Per-instance: multiplies the per-vertex position on top of the
    // "Cube size" slider already baked into it — the active "Scale
    // boxes by" property, or 1.0 (see Instance::scale).
    @location(3)
    scale: f32,
};

struct VertexOutput {
    @builtin(position)
    clip_position: vec4<f32>,

    // World-space position, passed through so the fragment shader can
    // derive a per-face normal from screen-space derivatives
    // (dpdx/dpdy) without needing extra per-vertex normal data — the
    // cube's 8 shared corners can't otherwise carry a flat per-face
    // normal.
    @location(0)
    world_position: vec3<f32>,

    @location(1)
    color: vec3<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var out: VertexOutput;

    let world_position = input.position * input.scale + input.instance_position;

    out.clip_position = camera.view_proj * vec4<f32>(world_position, 1.0);
    out.world_position = world_position;
    out.color = input.color;

    return out;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let normal = normalize(cross(dpdx(input.world_position), dpdy(input.world_position)));
    let light_dir = normalize(vec3<f32>(0.4, 0.8, 0.5));
    let shade = clamp(dot(normal, light_dir), 0.35, 1.0);

    return vec4<f32>(input.color * shade, 1.0);
}
