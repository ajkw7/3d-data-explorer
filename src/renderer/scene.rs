//! The 3D viewport as an `iced` shader widget: [`SceneProgram`] forwards
//! raw mouse/keyboard input to the application as
//! [`Message::Scene`](super::message::Message::Scene) and hands the
//! renderer one [`ScenePrimitive`] per frame, which [`ScenePipeline`]
//! uploads and draws with the item/line pipelines from
//! [`super::pipeline`].
//!
//! Geometry travels as [`Versioned`] buffers: each rebuild gets a fresh
//! version number, so the GPU side re-uploads only the buffers that
//! actually changed since the last frame (a camera orbit, say, touches
//! none of them, only the camera uniform).

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytemuck::{Pod, Zeroable};
use iced::widget::shader::{self, Viewport};
use iced::{Point, Rectangle, mouse, touch};
use wgpu::util::DeviceExt;

use super::camera::CameraUniform;
use super::geometry::{CUBE_INDICES, CUBE_VERTICES, Instance, LineVertex, Vertex};
use super::message::{Message, SceneInput};
use super::pipeline::{self, DepthTexture, MsaaTarget};

/// Source of [`Versioned::version`] numbers, unique for the process.
static NEXT_VERSION: AtomicU64 = AtomicU64::new(1);

/// A shared, immutable buffer's contents plus a version number that
/// changes whenever the contents are rebuilt.
pub(super) struct Versioned<T> {
    version: u64,
    data: Arc<Vec<T>>,
}

impl<T> Versioned<T> {
    pub(super) fn new(data: Vec<T>) -> Self {
        Self {
            version: NEXT_VERSION.fetch_add(1, Ordering::Relaxed),
            data: Arc::new(data),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.data.len()
    }
}

impl<T> Clone for Versioned<T> {
    fn clone(&self) -> Self {
        Self {
            version: self.version,
            data: Arc::clone(&self.data),
        }
    }
}

impl<T> Default for Versioned<T> {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

/// Every buffer the scene draws, rebuilt by `State::refresh` whenever the
/// items, filters, selection, or display toggles change.
#[derive(Clone, Default)]
pub(super) struct SceneGeometry {
    pub(super) instances: Versioned<Instance>,
    pub(super) compass: Versioned<LineVertex>,
    pub(super) connections: Versioned<LineVertex>,
    pub(super) groups: Versioned<LineVertex>,
    pub(super) highlight: Versioned<LineVertex>,
}

/// The shader-widget program for the 3D viewport. Built fresh in every
/// `view` from the current state; it owns only cheap clones (`Arc`s and
/// small `Copy` values).
pub(super) struct SceneProgram {
    pub(super) geometry: SceneGeometry,
    pub(super) camera: CameraUniform,
    pub(super) clear_color: wgpu::Color,
    pub(super) sample_count: u32,
    pub(super) cube_scale: f32,
    /// Shows a pointing-hand cursor (an item is under the pointer).
    pub(super) pointer: bool,
    /// Shows a grabbing cursor (an orbit/pan/look drag is in progress).
    pub(super) grabbing: bool,
}

impl shader::Program<Message> for SceneProgram {
    type State = ();
    type Primitive = ScenePrimitive;

    fn update(
        &self,
        _state: &mut Self::State,
        event: &iced::Event,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Option<shader::Action<Message>> {
        if !matches!(
            event,
            iced::Event::Mouse(_) | iced::Event::Keyboard(_) | iced::Event::Touch(_)
        ) {
            return None;
        }

        // A panel layered above the viewport "levitates" the cursor for
        // this widget (see `iced::widget::Stack`): `position_over` is
        // then `None`, which is what keeps a click on a panel from also
        // picking or orbiting in 3D. The landed position is still passed
        // along so a drag that started in the scene keeps tracking the
        // pointer while it crosses a panel.
        let over_scene = cursor.position_over(bounds).is_some();
        let position = cursor
            .land()
            .position()
            .map(|point| Point::new(point.x - bounds.x, point.y - bounds.y));

        Some(shader::Action::publish(Message::Scene(SceneInput {
            event: to_scene_local_event(event, bounds),
            position,
            over_scene,
            viewport: bounds.size(),
        })))
    }

    fn draw(
        &self,
        _state: &Self::State,
        _cursor: mouse::Cursor,
        _bounds: Rectangle,
    ) -> Self::Primitive {
        ScenePrimitive {
            geometry: self.geometry.clone(),
            camera: self.camera,
            clear_color: self.clear_color,
            sample_count: self.sample_count,
            cube_scale: self.cube_scale,
        }
    }

    fn mouse_interaction(
        &self,
        _state: &Self::State,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> mouse::Interaction {
        if self.grabbing {
            mouse::Interaction::Grabbing
        } else if self.pointer && cursor.is_over(bounds) {
            mouse::Interaction::Pointer
        } else {
            mouse::Interaction::None
        }
    }
}

/// Converts touch event coordinates from window space to scene-local space.
fn to_scene_local_event(event: &iced::Event, bounds: Rectangle) -> iced::Event {
    let local = |point: Point| Point::new(point.x - bounds.x, point.y - bounds.y);
    match event {
        iced::Event::Touch(touch_event) => {
            let mapped = match *touch_event {
                touch::Event::FingerPressed { id, position } => touch::Event::FingerPressed {
                    id,
                    position: local(position),
                },
                touch::Event::FingerMoved { id, position } => touch::Event::FingerMoved {
                    id,
                    position: local(position),
                },
                touch::Event::FingerLifted { id, position } => touch::Event::FingerLifted {
                    id,
                    position: local(position),
                },
                touch::Event::FingerLost { id, position } => touch::Event::FingerLost {
                    id,
                    position: local(position),
                },
            };
            iced::Event::Touch(mapped)
        }
        other => other.clone(),
    }
}

/// One frame's worth of scene data, handed to [`ScenePipeline`].
pub(super) struct ScenePrimitive {
    geometry: SceneGeometry,
    camera: CameraUniform,
    clear_color: wgpu::Color,
    sample_count: u32,
    cube_scale: f32,
}

impl fmt::Debug for ScenePrimitive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScenePrimitive")
            .field("instances", &self.geometry.instances.len())
            .field("sample_count", &self.sample_count)
            .field("cube_scale", &self.cube_scale)
            .finish_non_exhaustive()
    }
}

impl shader::Primitive for ScenePrimitive {
    type Pipeline = ScenePipeline;

    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        pipeline.prepare(self, device, queue, bounds, viewport);
    }

    fn render(
        &self,
        pipeline: &Self::Pipeline,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        clip_bounds: &Rectangle<u32>,
    ) {
        pipeline.render(self, encoder, target, clip_bounds);
    }
}

/// A growable GPU vertex buffer tracking which [`Versioned`] contents it
/// currently holds.
struct GpuBuffer {
    label: &'static str,
    buffer: wgpu::Buffer,
    capacity: usize,
    count: u32,
    version: u64,
}

impl GpuBuffer {
    fn new<T: Pod + Zeroable>(device: &wgpu::Device, label: &'static str) -> Self {
        let buffer = create_vertex_buffer::<T>(device, &[], label);
        Self {
            label,
            buffer,
            capacity: 1,
            count: 0,
            // Never a real version, so the first `sync` always uploads.
            version: 0,
        }
    }

    /// Re-uploads `data` if it isn't what this buffer already holds,
    /// reusing the allocation when it's big enough.
    fn sync<T: Pod + Zeroable>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &Versioned<T>,
    ) {
        if data.version == self.version {
            return;
        }
        self.version = data.version;
        self.count = data.data.len() as u32;

        if data.data.len() <= self.capacity {
            if !data.data.is_empty() {
                queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&data.data));
            }
        } else {
            self.buffer = create_vertex_buffer(device, &data.data, self.label);
            self.capacity = data.data.len();
        }
    }
}

/// A `VERTEX | COPY_DST` buffer holding `data` (or one zeroed element,
/// since a zero-sized buffer can't be bound).
fn create_vertex_buffer<T: Pod + Zeroable>(
    device: &wgpu::Device,
    data: &[T],
    label: &str,
) -> wgpu::Buffer {
    let dummy = T::zeroed();
    let contents: &[T] = if data.is_empty() {
        std::slice::from_ref(&dummy)
    } else {
        data
    };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(contents),
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
    })
}

/// GPU resources for the scene, created on the first frame (the sample
/// count comes from the primitive, which `Pipeline::new` doesn't see) and
/// recreated only if that sample count ever changes.
struct Gpu {
    sample_count: u32,
    item_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    camera_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    cube_vertex_buffer: wgpu::Buffer,
    cube_index_buffer: wgpu::Buffer,
    cube_scale: f32,
    instances: GpuBuffer,
    compass: GpuBuffer,
    connections: GpuBuffer,
    groups: GpuBuffer,
    highlight: GpuBuffer,
    depth: DepthTexture,
    msaa: MsaaTarget,
    /// The widget's bounds in physical pixels, from the last `prepare`.
    viewport_rect: [f32; 4],
    clear_color: wgpu::Color,
}

impl Gpu {
    fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        sample_count: u32,
        width: u32,
        height: u32,
    ) -> Self {
        let camera_layout = pipeline::create_camera_layout(device);
        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Camera Buffer"),
            contents: bytemuck::bytes_of(&CameraUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Camera Bind Group"),
            layout: &camera_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        let item_shader =
            device.create_shader_module(wgpu::include_wgsl!("../../shaders/item.wgsl"));
        let line_shader =
            device.create_shader_module(wgpu::include_wgsl!("../../shaders/compass.wgsl"));
        let item_pipeline = pipeline::create_item_pipeline(
            device,
            &item_shader,
            &camera_layout,
            format,
            sample_count,
        );
        let line_pipeline = pipeline::create_line_pipeline(
            device,
            &line_shader,
            &camera_layout,
            format,
            sample_count,
        );

        // `COPY_DST`: the "Cube size" slider rewrites these 8 vertices in
        // place rather than allocating a new buffer per size.
        let cube_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Item Vertex Buffer"),
            contents: bytemuck::cast_slice(&CUBE_VERTICES),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let cube_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Item Index Buffer"),
            contents: bytemuck::cast_slice(&CUBE_INDICES),
            usage: wgpu::BufferUsages::INDEX,
        });

        Self {
            sample_count,
            item_pipeline,
            line_pipeline,
            camera_buffer,
            camera_bind_group,
            cube_vertex_buffer,
            cube_index_buffer,
            cube_scale: 1.0,
            instances: GpuBuffer::new::<Instance>(device, "Item Instance Buffer"),
            compass: GpuBuffer::new::<LineVertex>(device, "Compass Line Buffer"),
            connections: GpuBuffer::new::<LineVertex>(device, "Connection Line Buffer"),
            groups: GpuBuffer::new::<LineVertex>(device, "Group Box Line Buffer"),
            highlight: GpuBuffer::new::<LineVertex>(device, "Highlight Line Buffer"),
            depth: DepthTexture::new(device, width, height, sample_count),
            msaa: MsaaTarget::new(device, width, height, format, sample_count),
            viewport_rect: [0.0, 0.0, width as f32, height as f32],
            clear_color: wgpu::Color::BLACK,
        }
    }
}

/// The renderer-owned half of the scene: lives for the whole session in
/// `iced_wgpu`'s primitive storage.
pub(super) struct ScenePipeline {
    format: wgpu::TextureFormat,
    gpu: Option<Gpu>,
}

impl shader::Pipeline for ScenePipeline {
    fn new(_device: &wgpu::Device, _queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        Self { format, gpu: None }
    }
}

impl ScenePipeline {
    fn prepare(
        &mut self,
        primitive: &ScenePrimitive,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        let physical = viewport.physical_size();
        let (width, height) = (physical.width.max(1), physical.height.max(1));

        if self
            .gpu
            .as_ref()
            .is_none_or(|gpu| gpu.sample_count != primitive.sample_count)
        {
            self.gpu = Some(Gpu::new(
                device,
                self.format,
                primitive.sample_count,
                width,
                height,
            ));
        }
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        gpu.depth.ensure_size(device, width, height);
        gpu.msaa.ensure_size(device, width, height, self.format);

        let scale = viewport.scale_factor();
        gpu.viewport_rect = [
            bounds.x * scale,
            bounds.y * scale,
            (bounds.width * scale).max(1.0),
            (bounds.height * scale).max(1.0),
        ];
        gpu.clear_color = primitive.clear_color;

        queue.write_buffer(&gpu.camera_buffer, 0, bytemuck::bytes_of(&primitive.camera));

        if gpu.cube_scale != primitive.cube_scale {
            gpu.cube_scale = primitive.cube_scale;
            let scaled: [Vertex; 8] = CUBE_VERTICES.map(|vertex| Vertex {
                position: vertex
                    .position
                    .map(|component| component * primitive.cube_scale),
            });
            queue.write_buffer(&gpu.cube_vertex_buffer, 0, bytemuck::cast_slice(&scaled));
        }

        let geometry = &primitive.geometry;
        gpu.instances.sync(device, queue, &geometry.instances);
        gpu.compass.sync(device, queue, &geometry.compass);
        gpu.connections.sync(device, queue, &geometry.connections);
        gpu.groups.sync(device, queue, &geometry.groups);
        gpu.highlight.sync(device, queue, &geometry.highlight);
    }

    fn render(
        &self,
        _primitive: &ScenePrimitive,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        clip_bounds: &Rectangle<u32>,
    ) {
        let Some(gpu) = self.gpu.as_ref() else {
            return;
        };
        if clip_bounds.width == 0 || clip_bounds.height == 0 {
            return;
        }

        let (color_view, resolve_target) = match &gpu.msaa.view {
            Some(msaa_view) => (msaa_view, Some(target)),
            None => (target, None),
        };

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Scene Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(gpu.clear_color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &gpu.depth.view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            occlusion_query_set: None,
            timestamp_writes: None,
        });

        let [x, y, width, height] = gpu.viewport_rect;
        pass.set_viewport(x, y, width, height, 0.0, 1.0);
        pass.set_scissor_rect(
            clip_bounds.x,
            clip_bounds.y,
            clip_bounds.width,
            clip_bounds.height,
        );

        pass.set_pipeline(&gpu.item_pipeline);
        pass.set_bind_group(0, &gpu.camera_bind_group, &[]);
        pass.set_vertex_buffer(0, gpu.cube_vertex_buffer.slice(..));
        pass.set_vertex_buffer(1, gpu.instances.buffer.slice(..));
        pass.set_index_buffer(gpu.cube_index_buffer.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..CUBE_INDICES.len() as u32, 0, 0..gpu.instances.count);

        pass.set_pipeline(&gpu.line_pipeline);
        pass.set_bind_group(0, &gpu.camera_bind_group, &[]);
        for buffer in [&gpu.compass, &gpu.connections, &gpu.groups, &gpu.highlight] {
            if buffer.count > 0 {
                pass.set_vertex_buffer(0, buffer.buffer.slice(..));
                pass.draw(0..buffer.count, 0..1);
            }
        }
    }
}
