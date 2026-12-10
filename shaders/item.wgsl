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

    @location(2)
    local_position: vec3<f32>,
};

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var out: VertexOutput;

    let world_position = input.position * input.scale + input.instance_position;

    out.clip_position = camera.view_proj * vec4<f32>(world_position, 1.0);
    out.world_position = world_position;
    out.color = input.color;
    out.local_position = input.position;

    return out;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    // In wgpu (Y-down framebuffer, right-handed world space),
    // cross(dpdy, dpdx) points outward from the cube face.
    let normal = normalize(cross(dpdy(input.world_position), dpdx(input.world_position)));
    let key_dir = normalize(vec3<f32>(0.45, 0.82, 0.36));
    let fill_dir = normalize(vec3<f32>(-0.6, 0.2, -0.75));
    let key = max(dot(normal, key_dir), 0.0) * 0.52;
    let fill = max(dot(normal, fill_dir), 0.0) * 0.16;
    let hemi = mix(0.32, 0.46, normal.y * 0.5 + 0.5);

    // Subtle anti-aliased edge crease so adjacent/clustered cubes read cleanly.
    let p = abs(input.local_position);
    let half_extent = max(p.x, max(p.y, p.z));
    let uv = p / max(half_extent, 1e-5);
    let second = max(min(uv.x, uv.y), min(max(uv.x, uv.y), uv.z));
    let fw = max(fwidth(second), 0.01);
    let edge = smoothstep(1.0 - max(0.06, fw * 1.4), 1.0, second);
    let edge_strength = clamp(1.0 - fw * 2.0, 0.0, 1.0) * 0.14;

    let shade = clamp(hemi + key + fill, 0.28, 1.05) * (1.0 - edge * edge_strength);

    return vec4<f32>(input.color * shade, 1.0);
}
