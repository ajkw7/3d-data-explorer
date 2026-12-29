//! Camera state, projection, and the orbit/free-fly movement math.
//! Adapted from `net_rf_mapper`'s voxel-viewer camera — the orbit/zoom/
//! look/fly math is unchanged; only the bounding-box type it frames on
//! is swapped, and screen<->world projection helpers are added for
//! item picking and compass-label placement.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use crate::model::BoundingBox;

/// GPU-uniform-buffer layout of the camera's combined view-projection
/// matrix.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CameraUniform {
    /// Column-major combined view-projection matrix.
    pub view_proj: [[f32; 4]; 4],
}

/// A `width / height` ratio that is always positive and finite; degenerate
/// inputs fall back to `1.0` rather than propagating NaN/infinity.
#[derive(Clone, Copy, Debug)]
pub struct AspectRatio(f32);

impl AspectRatio {
    const MIN_RATIO: f32 = 0.01;
    const MAX_RATIO: f32 = 100.0;

    /// Builds an aspect ratio from a viewport's width and height,
    /// falling back to `1.0` for degenerate input.
    pub fn new(width: f32, height: f32) -> Self {
        if width <= 0.0 || height <= 0.0 || !width.is_finite() || !height.is_finite() {
            return Self(1.0);
        }

        Self((width / height).clamp(Self::MIN_RATIO, Self::MAX_RATIO))
    }

    /// The clamped `width / height` ratio.
    pub fn value(self) -> f32 {
        debug_assert!(
            self.0.is_finite() && self.0 > 0.0,
            "AspectRatio invariant violated: {} is not positive and finite",
            self.0
        );
        self.0
    }
}

/// A camera eye position and look target that are guaranteed not to
/// coincide, since `Mat4::look_at_rh` produces a degenerate
/// (NaN-filled) matrix when they do.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LookAt {
    position: Vec3,
    target: Vec3,
}

impl LookAt {
    const MIN_DISTANCE: f32 = 1e-3;

    /// The shortest distance to look at `point` from. Far from the origin,
    /// neighbouring coordinates are further apart than [`MIN_DISTANCE`]
    /// (8 units at 1e8), so this keeps 32 steps or more: enough for the
    /// viewing direction to survive the rounding.
    ///
    /// [`MIN_DISTANCE`]: Self::MIN_DISTANCE
    pub fn min_distance_at(point: Vec3) -> f32 {
        const STEPS: f32 = 1.0 / (1 << 18) as f32;
        Self::MIN_DISTANCE.max(point.abs().max_element() * STEPS)
    }

    /// Builds a look-at pair, nudging `position` away from `target`
    /// if they coincide.
    pub fn new(position: Vec3, target: Vec3) -> Self {
        let offset = position - target;

        if !offset.is_finite() || offset.length() < Self::MIN_DISTANCE {
            let safe_target = if target.is_finite() {
                target
            } else {
                Vec3::ZERO
            };
            let distance = Self::min_distance_at(safe_target) * 2.0;
            let nudged = safe_target + Vec3::new(0.0, 0.0, distance);
            return Self {
                position: nudged,
                target: safe_target,
            };
        }

        Self { position, target }
    }

    pub fn position(self) -> Vec3 {
        self.position
    }

    pub fn target(self) -> Vec3 {
        self.target
    }

    /// The right-handed view matrix for this eye/target pair.
    pub fn view_matrix(self, up: Vec3) -> Mat4 {
        debug_assert!(
            (self.position - self.target).length() >= Self::MIN_DISTANCE,
            "LookAt invariant violated: position and target have collapsed to the same point"
        );
        // Looking exactly along `up` leaves no way to tell what is sideways.
        let direction = (self.target - self.position).normalize_or_zero();
        let up = if direction.cross(up).length() < 1e-6 {
            up.any_orthogonal_vector()
        } else {
            up
        };
        glam::camera::rh::view::look_at_mat4(self.position, self.target, up)
    }
}

/// Tunable camera parameters. Override only what you need — the
/// defaults are a sane starting camera.
#[derive(Clone, Copy, Debug)]
pub struct CameraConfig {
    /// Starting eye position, world space.
    pub initial_position: Vec3,
    /// Starting look-at point, world space.
    pub initial_target: Vec3,
    /// Vertical field of view, in degrees.
    pub fovy: f32,
    /// Near clip plane distance.
    pub znear: f32,
    /// Far clip plane distance.
    pub zfar: f32,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            initial_position: Vec3::new(10.0, 10.0, 10.0),
            initial_target: Vec3::new(0.0, 0.0, 0.0),
            fovy: 45.0,
            znear: 0.1,
            zfar: Camera::MAX_ORBIT_RADIUS * 1.1,
        }
    }
}

/// The unit vector from `target` to `position` for a given `yaw`/`pitch`
/// (radians).
fn spherical_unit(yaw_rad: f32, pitch_rad: f32) -> Vec3 {
    Vec3::new(
        pitch_rad.cos() * yaw_rad.cos(),
        pitch_rad.sin(),
        pitch_rad.cos() * yaw_rad.sin(),
    )
}

/// Decomposes a look-at's eye→target offset into `(yaw, pitch, radius)`,
/// the inverse of [`spherical_unit`] scaled by radius.
fn yaw_pitch_radius(look_at: LookAt) -> (f32, f32, f32) {
    let offset = look_at.position() - look_at.target();
    let radius = offset.length().max(LookAt::MIN_DISTANCE);

    let yaw = offset.z.atan2(offset.x);
    let pitch = (offset.y / radius).clamp(-1.0, 1.0).asin();

    (yaw, pitch, radius)
}

/// An orbit/free-fly camera and its projection state, kept in sync
/// with a ready-to-upload [`CameraUniform`].
pub struct Camera {
    look_at: LookAt,

    up: Vec3,

    aspect: AspectRatio,

    fovy: f32,

    znear: f32,

    zfar: f32,

    /// Half the diagonal of everything there is to see, and the distance of
    /// its farthest corner from the origin (where the compass is).
    scene_radius: f32,
    scene_reach: f32,

    uniform: CameraUniform,
}

impl Camera {
    /// Builds a camera with default framing/projection parameters.
    pub fn new(aspect: AspectRatio) -> Self {
        Self::with_config(aspect, CameraConfig::default())
    }

    /// Builds a camera with custom framing/projection parameters.
    /// `znear`/`zfar` are guarded into a valid, non-empty clip range.
    pub fn with_config(aspect: AspectRatio, config: CameraConfig) -> Self {
        let znear = config.znear.max(Self::MIN_CLIP_GAP);
        let zfar = config.zfar.max(znear + Self::MIN_CLIP_GAP);

        let mut camera = Self {
            look_at: LookAt::new(config.initial_position, config.initial_target),
            up: Vec3::Y,
            aspect,
            fovy: config.fovy,
            znear,
            zfar,
            scene_radius: 0.0,
            scene_reach: 0.0,
            uniform: CameraUniform {
                view_proj: [[0.0; 4]; 4],
            },
        };

        camera.update();

        camera
    }

    /// Builds a camera framing `bbox`, at a distance proportional to its
    /// size so data of any scale is visible on load.
    pub fn framing(aspect: AspectRatio, bbox: BoundingBox) -> Self {
        let center = bbox.center();
        let target = Vec3::new(center[0], center[1], center[2]);

        let radius = bbox.radius();
        let distance = (f64::from(radius) * 2.5).clamp(1.0, 1e15) as f32;
        let distance = distance.max(Self::min_view_distance(target));
        let direction = Vec3::new(1.0, 1.0, 1.0).normalize();

        // The far plane follows the scene (see `Camera::far_plane`). The near
        // plane stays far closer than anything worth looking at: cubes are
        // about one unit across, whatever the data's scale.
        let znear = (distance * 1e-4).clamp(Self::MIN_FRAMING_ZNEAR, 0.1);

        let mut camera = Self::with_config(
            aspect,
            CameraConfig {
                initial_position: target + direction * distance,
                initial_target: target,
                znear,
                ..CameraConfig::default()
            },
        );
        camera.set_scene(Some(bbox));
        camera
    }

    /// Tells the camera how large the whole scene is, whatever part of it is
    /// framed: how far out it may zoom, and how far it has to see.
    pub(crate) fn set_scene(&mut self, bbox: Option<BoundingBox>) {
        self.scene_radius = bbox.map_or(0.0, BoundingBox::radius);
        self.scene_reach = bbox.map_or(0.0, BoundingBox::reach);
        self.update();
    }

    /// The near clip plane distance.
    pub(crate) fn znear(&self) -> f32 {
        self.znear
    }

    /// The far clip plane: the configured distance, or as far as needed to
    /// have the scene and its compass in front of it from where the eye is.
    fn far_plane(&self) -> f32 {
        if self.scene_reach <= 0.0 {
            return self.zfar;
        }
        // 1.5 times the reach also covers the corners of the compass.
        let needed =
            (self.position().as_dvec3().length() + f64::from(self.scene_reach) * 1.5) * 1.1;
        self.zfar.max(needed.min(f64::from(f32::MAX) / 4.0) as f32)
    }

    fn update(&mut self) {
        debug_assert!(
            self.znear > 0.0 && self.zfar > self.znear,
            "Camera invariant violated: znear/zfar is not a valid clip range ({}, {})",
            self.znear,
            self.zfar
        );

        let view = self.look_at.view_matrix(self.up);

        // wgpu's clip volume is 0 <= z <= w (Z in [0, 1]) — the
        // `directx`/webgpu projection convention, not glam's OpenGL one
        // (Z in [-1, 1]), which would clip geometry near the camera.
        let projection = glam::camera::rh::proj::directx::perspective(
            self.fovy.to_radians(),
            self.aspect.value(),
            self.znear,
            self.far_plane(),
        );

        self.uniform.view_proj = (projection * view).to_cols_array_2d();
    }

    /// The current view-projection matrix, ready to upload to the GPU.
    pub fn uniform(&self) -> CameraUniform {
        self.uniform
    }

    /// Updates the projection for a new viewport aspect ratio, e.g.
    /// after a window resize.
    pub fn resize(&mut self, aspect: AspectRatio) {
        self.aspect = aspect;
        self.update();
    }

    /// The aspect ratio currently in use.
    pub fn aspect(&self) -> AspectRatio {
        self.aspect
    }

    /// The shortest distance the camera can look at `target` from: next to
    /// nothing, unless its coordinates are very large.
    pub(crate) fn min_view_distance(target: Vec3) -> f32 {
        LookAt::min_distance_at(target)
    }

    /// The current eye position.
    pub fn position(&self) -> Vec3 {
        self.look_at.position()
    }

    /// The current look-at target.
    pub fn target(&self) -> Vec3 {
        self.look_at.target()
    }

    /// Vertical field of view, in degrees.
    pub fn fovy_deg(&self) -> f32 {
        self.fovy
    }

    /// Updates the near/far clip planes (clamped to a valid range).
    pub fn set_clip_planes(&mut self, znear: f32, zfar: f32) {
        let znear = znear.max(Self::MIN_CLIP_GAP);
        let zfar = zfar.max(znear + Self::MIN_CLIP_GAP);
        self.znear = znear;
        self.zfar = zfar;
        self.update();
    }

    /// Moves the eye to `position`, keeping the current look-at target.
    pub fn set_position(&mut self, position: Vec3) {
        self.look_at = LookAt::new(position, self.look_at.target());
        self.update();
    }

    /// Repoints the look-at target, keeping the current eye position.
    pub fn set_target(&mut self, target: Vec3) {
        self.look_at = LookAt::new(self.look_at.position(), target);
        self.update();
    }

    const MIN_PITCH_DEG: f32 = -89.0;
    const MAX_PITCH_DEG: f32 = 89.0;
    const MIN_ORBIT_RADIUS: f32 = 0.5;
    /// How far out the camera may zoom, unless the scene needs more.
    const MAX_ORBIT_RADIUS: f32 = 10_000.0;
    /// The smallest near plane distance, and distance between the planes.
    const MIN_CLIP_GAP: f32 = 1e-3;
    /// The nearest near plane [`Camera::framing`] picks.
    const MIN_FRAMING_ZNEAR: f32 = 1e-2;

    fn max_orbit_radius(&self) -> f32 {
        // Four times the distance that `Camera::framing` views the scene from.
        (f64::from(self.scene_radius) * 10.0).clamp(f64::from(Self::MAX_ORBIT_RADIUS), 1e16) as f32
    }

    /// Orbits the camera around its current look-at target, in degrees.
    /// Pitch is clamped short of the poles so it can never flip upside down.
    pub fn orbit(&mut self, delta_yaw_deg: f32, delta_pitch_deg: f32) {
        let target = self.look_at.target();
        let (yaw, pitch, radius) = yaw_pitch_radius(self.look_at);

        let yaw = yaw + delta_yaw_deg.to_radians();
        let pitch = (pitch + delta_pitch_deg.to_radians()).clamp(
            Self::MIN_PITCH_DEG.to_radians(),
            Self::MAX_PITCH_DEG.to_radians(),
        );

        self.set_position(target + spherical_unit(yaw, pitch) * radius);
    }

    /// Moves toward/away from the target by a multiplicative factor
    /// (`0.9` zooms in 10%), clamped to a sane distance range for the scene.
    /// A camera already outside that range stays where it is rather than
    /// moving the opposite way.
    pub fn zoom(&mut self, factor: f32) {
        let target = self.look_at.target();
        let offset = self.look_at.position() - target;
        let radius = offset.length().max(LookAt::MIN_DISTANCE);

        let new_radius = if factor > 1.0 {
            (radius * factor).min(self.max_orbit_radius().max(radius))
        } else {
            let min_radius = Self::MIN_ORBIT_RADIUS.max(Self::min_view_distance(target));
            (radius * factor).max(min_radius.min(radius))
        };
        let direction = offset.normalize();

        self.set_position(target + direction * new_radius);
    }

    /// Translates both the eye and look-at target along the camera's own
    /// right and up axes — orbit-mode panning.
    pub fn pan(&mut self, delta_right: f32, delta_up: f32) {
        let position = self.look_at.position();
        let target = self.look_at.target();
        let forward = (target - position).normalize_or_zero();
        let horizontal_cross = forward.cross(self.up);
        let right = if horizontal_cross.length() < 1e-4 {
            Vec3::X
        } else {
            horizontal_cross.normalize()
        };
        let cam_up = right.cross(forward).normalize_or_zero();
        let offset = right * delta_right + cam_up * delta_up;

        self.look_at = LookAt::new(position + offset, target + offset);
        self.update();
    }

    /// Rotates the view direction in place — free-fly "mouse look". Unlike
    /// [`Camera::orbit`], the eye doesn't move, only the facing direction.
    pub fn look(&mut self, delta_yaw_deg: f32, delta_pitch_deg: f32) {
        let eye = self.look_at.position();
        let (yaw, pitch, _) = yaw_pitch_radius(self.look_at);

        let yaw = yaw + delta_yaw_deg.to_radians();
        let pitch = (pitch + delta_pitch_deg.to_radians()).clamp(
            Self::MIN_PITCH_DEG.to_radians(),
            Self::MAX_PITCH_DEG.to_radians(),
        );

        let distance = Self::min_view_distance(eye).max(1.0);
        self.set_target(eye - spherical_unit(yaw, pitch) * distance);
    }

    /// Moves the eye along its current facing — free-fly "WASD". The
    /// facing direction itself is unchanged.
    pub fn fly(&mut self, forward: f32, right: f32, up: f32) {
        let eye = self.look_at.position();
        let (yaw, pitch, _) = yaw_pitch_radius(self.look_at);

        let forward_dir = -spherical_unit(yaw, pitch);

        let horizontal_cross = forward_dir.cross(self.up);
        let right_dir = if horizontal_cross.length() < 1e-4 {
            Vec3::X
        } else {
            horizontal_cross.normalize()
        };

        let new_eye = eye + forward_dir * forward + right_dir * right + self.up * up;

        let distance = Self::min_view_distance(new_eye).max(1.0);
        self.look_at = LookAt::new(new_eye, new_eye + forward_dir * distance);
        self.update();
    }

    /// Projects a world-space point to pixel coordinates within a
    /// `viewport_size` window (origin top-left, `+y` down — matching
    /// iced's cursor coordinates). `None` if the point is behind the
    /// camera (nothing sane to project).
    pub fn project_to_screen(&self, world: Vec3, viewport_size: (f32, f32)) -> Option<(f32, f32)> {
        let view_proj = Mat4::from_cols_array_2d(&self.uniform.view_proj);
        let clip = view_proj * world.extend(1.0);

        if clip.w <= 1e-5 {
            return None;
        }

        let ndc = clip.truncate() / clip.w;
        let x = (ndc.x * 0.5 + 0.5) * viewport_size.0;
        let y = (1.0 - (ndc.y * 0.5 + 0.5)) * viewport_size.1;
        Some((x, y))
    }

    /// The world-space ray through pixel `(x, y)` of a `viewport_size`
    /// window, as `(origin, direction)` with `direction` normalized —
    /// for mouse picking. `origin` is the eye. Built from the camera's axes
    /// and field of view, not by unprojecting through the clip planes:
    /// those differ so much in scale that the result rounds to nothing.
    pub fn screen_ray(&self, x: f32, y: f32, viewport_size: (f32, f32)) -> (Vec3, Vec3) {
        let ndc_x = (x / viewport_size.0.max(1.0)) * 2.0 - 1.0;
        let ndc_y = 1.0 - (y / viewport_size.1.max(1.0)) * 2.0;

        // The rows of the view matrix are the camera's right, up and
        // backward axes in world space.
        let view = self.look_at.view_matrix(self.up);
        let half_height = (self.fovy.to_radians() * 0.5).tan();
        let half_width = half_height * self.aspect.value();
        let direction = view.row(0).truncate() * (ndc_x * half_width)
            + view.row(1).truncate() * (ndc_y * half_height)
            - view.row(2).truncate();

        (self.position(), direction.normalize_or_zero())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Position;
    use glam::Vec4;

    #[test]
    fn camera_projection_uses_the_wgpu_zero_to_one_ndc_convention() {
        let znear = 0.5;
        let camera = Camera::with_config(
            AspectRatio::new(16.0, 9.0),
            CameraConfig {
                initial_position: Vec3::new(0.0, 0.0, 5.0),
                initial_target: Vec3::new(0.0, 0.0, 0.0),
                fovy: 45.0,
                znear,
                zfar: 100.0,
            },
        );

        let near_point_world = Vec4::new(0.0, 0.0, 5.0 - znear, 1.0);
        let view_proj = Mat4::from_cols_array_2d(&camera.uniform().view_proj);
        let clip = view_proj * near_point_world;
        let ndc_z = clip.z / clip.w;

        assert!(
            ndc_z.abs() < 1e-4,
            "wgpu's clip volume requires near-plane NDC Z == 0, got {ndc_z}",
        );
    }

    #[test]
    fn look_at_rejects_coincident_position_and_target() {
        let point = Vec3::new(1.0, 2.0, 3.0);
        let look_at = LookAt::new(point, point);
        assert_ne!(look_at.position(), look_at.target());
    }

    #[test]
    fn the_view_stays_valid_at_very_large_coordinates() {
        let is_valid = |camera: &Camera| {
            camera.position() != camera.target()
                && camera
                    .uniform()
                    .view_proj
                    .iter()
                    .flatten()
                    .all(|v| v.is_finite())
        };
        for at in [1e6, 1e8, 1.7e9, 1e15] {
            for (x, y, z) in [(at, at, at), (at, 5.0, at), (0.0, at, 0.0)] {
                let point = Position::new(x, y, z);
                let bbox = BoundingBox {
                    min: point,
                    max: point,
                };
                let mut camera = Camera::framing(AspectRatio::new(1.0, 1.0), bbox);
                assert!(is_valid(&camera), "framing {point:?}");
                for _ in 0..50 {
                    camera.zoom(0.5);
                }
                assert!(is_valid(&camera), "zooming {point:?}");
                camera.orbit(30.0, 10.0);
                assert!(is_valid(&camera), "orbiting {point:?}");
                camera.look(30.0, 10.0);
                assert!(is_valid(&camera), "looking {point:?}");
                camera.fly(1.0, 0.0, 0.0);
                assert!(is_valid(&camera), "flying {point:?}");
                camera.set_position(camera.target());
                assert!(is_valid(&camera), "coinciding {point:?}");
            }
        }
    }

    #[test]
    fn looking_straight_down_gives_a_valid_view() {
        let look_at = LookAt::new(Vec3::new(0.0, 5.0, 0.0), Vec3::ZERO);
        assert!(look_at.view_matrix(Vec3::Y).is_finite());
    }

    #[test]
    fn aspect_ratio_handles_zero_height_without_producing_nan_or_infinity() {
        let aspect = AspectRatio::new(800.0, 0.0);
        assert!(aspect.value().is_finite());
        assert!(aspect.value() > 0.0);
    }

    #[test]
    fn with_config_guards_degenerate_near_far_planes() {
        let camera = Camera::with_config(
            AspectRatio::new(1.0, 1.0),
            CameraConfig {
                znear: -5.0,
                zfar: -1.0,
                ..CameraConfig::default()
            },
        );

        assert!(camera.znear > 0.0);
        assert!(camera.zfar > camera.znear);
    }

    #[test]
    fn framing_targets_the_bounding_box_center() {
        let bbox = BoundingBox {
            min: Position::new(-2.0, -2.0, -2.0),
            max: Position::new(2.0, 2.0, 2.0),
        };

        let camera = Camera::framing(AspectRatio::new(1.0, 1.0), bbox);

        assert_eq!(camera.look_at.target(), Vec3::new(0.0, 0.0, 0.0));
    }

    #[test]
    fn target_reports_the_current_look_at_target() {
        let camera = Camera::with_config(
            AspectRatio::new(1.0, 1.0),
            CameraConfig {
                initial_position: Vec3::new(5.0, 0.0, 0.0),
                initial_target: Vec3::new(1.0, 2.0, 3.0),
                ..CameraConfig::default()
            },
        );

        assert_eq!(camera.target(), Vec3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn set_target_updates_what_target_reports() {
        let mut camera = Camera::new(AspectRatio::new(1.0, 1.0));
        camera.set_target(Vec3::new(4.0, 5.0, 6.0));

        assert_eq!(camera.target(), Vec3::new(4.0, 5.0, 6.0));
    }

    #[test]
    fn orbit_with_positive_yaw_moves_screen_content_toward_the_right() {
        let target = Vec3::new(0.0, 0.0, 0.0);
        let mut camera = Camera::with_config(
            AspectRatio::new(1.0, 1.0),
            CameraConfig {
                initial_position: Vec3::new(5.0, 0.0, 0.0),
                initial_target: target,
                ..CameraConfig::default()
            },
        );

        let marker = Vec3::new(0.3, 0.2, 0.5);
        let view_space_x = |camera: &Camera| {
            let view = LookAt::new(camera.position(), target).view_matrix(Vec3::Y);
            (view * marker.extend(1.0)).x
        };

        let x_before = view_space_x(&camera);
        camera.orbit(10.0, 0.0);
        let x_after = view_space_x(&camera);

        assert!(x_after > x_before);
    }

    #[test]
    fn orbit_preserves_distance_from_target() {
        let mut camera = Camera::new(AspectRatio::new(1.0, 1.0));
        let target = camera.look_at.target();
        let radius_before = (camera.position() - target).length();

        camera.orbit(30.0, 10.0);

        let radius_after = (camera.position() - target).length();
        assert!((radius_before - radius_after).abs() < 1e-3);
    }

    #[test]
    fn zoom_moves_toward_target_without_crossing_it() {
        let mut camera = Camera::new(AspectRatio::new(1.0, 1.0));
        let target = camera.look_at.target();
        let radius_before = (camera.position() - target).length();

        camera.zoom(0.5);

        let radius_after = (camera.position() - target).length();
        assert!(radius_after < radius_before);
        assert!(radius_after >= Camera::MIN_ORBIT_RADIUS);
    }

    #[test]
    fn look_rotates_the_view_without_moving_the_eye() {
        let mut camera = Camera::new(AspectRatio::new(1.0, 1.0));
        let eye_before = camera.position();

        camera.look(30.0, 15.0);

        assert_eq!(camera.position(), eye_before);
        assert_ne!(camera.look_at.target(), Vec3::new(0.0, 0.0, 0.0));
    }

    #[test]
    fn fly_moves_the_eye_without_changing_the_facing_direction() {
        let mut camera = Camera::new(AspectRatio::new(1.0, 1.0));
        camera.look(45.0, 20.0);

        let (yaw_before, pitch_before, _) = yaw_pitch_radius(camera.look_at);
        let eye_before = camera.position();

        camera.fly(2.0, 1.0, 0.5);

        assert_ne!(camera.position(), eye_before);

        let (yaw_after, pitch_after, _) = yaw_pitch_radius(camera.look_at);
        assert!((yaw_before - yaw_after).abs() < 1e-4);
        assert!((pitch_before - pitch_after).abs() < 1e-4);
    }

    #[test]
    fn project_to_screen_places_the_target_at_the_viewport_center() {
        let camera = Camera::with_config(
            AspectRatio::new(800.0, 600.0),
            CameraConfig {
                initial_position: Vec3::new(0.0, 0.0, 10.0),
                initial_target: Vec3::new(0.0, 0.0, 0.0),
                ..CameraConfig::default()
            },
        );

        let (x, y) = camera
            .project_to_screen(Vec3::new(0.0, 0.0, 0.0), (800.0, 600.0))
            .unwrap();

        assert!((x - 400.0).abs() < 1.0);
        assert!((y - 300.0).abs() < 1.0);
    }

    #[test]
    fn project_to_screen_returns_none_behind_the_camera() {
        let camera = Camera::with_config(
            AspectRatio::new(800.0, 600.0),
            CameraConfig {
                initial_position: Vec3::new(0.0, 0.0, 10.0),
                initial_target: Vec3::new(0.0, 0.0, 0.0),
                ..CameraConfig::default()
            },
        );

        // Far behind the eye along its own look direction.
        assert!(
            camera
                .project_to_screen(Vec3::new(0.0, 0.0, 20.0), (800.0, 600.0))
                .is_none()
        );
    }

    #[test]
    fn screen_ray_through_the_viewport_center_points_at_the_target() {
        let camera = Camera::with_config(
            AspectRatio::new(800.0, 600.0),
            CameraConfig {
                initial_position: Vec3::new(0.0, 0.0, 10.0),
                initial_target: Vec3::new(0.0, 0.0, 0.0),
                ..CameraConfig::default()
            },
        );

        let (_origin, direction) = camera.screen_ray(400.0, 300.0, (800.0, 600.0));

        assert!(direction.dot(Vec3::new(0.0, 0.0, -1.0)) > 0.999);
    }

    #[test]
    fn project_and_unproject_round_trip_is_consistent() {
        let camera = Camera::with_config(
            AspectRatio::new(800.0, 600.0),
            CameraConfig {
                initial_position: Vec3::new(4.0, 6.0, 8.0),
                initial_target: Vec3::new(1.0, 0.0, -2.0),
                ..CameraConfig::default()
            },
        );

        let world_point = Vec3::new(2.0, 1.0, -1.0);
        let (x, y) = camera
            .project_to_screen(world_point, (800.0, 600.0))
            .unwrap();
        let (origin, direction) = camera.screen_ray(x, y, (800.0, 600.0));

        // The projected pixel's ray, extended out, should pass close to
        // the original world point.
        let to_point = world_point - origin;
        let t = to_point.dot(direction);
        let closest = origin + direction * t;

        assert!((closest - world_point).length() < 1e-2);
    }

    #[test]
    fn pan_translates_position_and_target_equally_preserving_view_direction() {
        let mut camera = Camera::with_config(
            AspectRatio::new(1.0, 1.0),
            CameraConfig {
                initial_position: Vec3::new(0.0, 0.0, 10.0),
                initial_target: Vec3::ZERO,
                ..CameraConfig::default()
            },
        );
        let dir_before = camera.target() - camera.position();

        camera.pan(2.5, -1.5);

        assert!((camera.position() - Vec3::new(2.5, -1.5, 10.0)).length() < 1e-4);
        assert!((camera.target() - Vec3::new(2.5, -1.5, 0.0)).length() < 1e-4);
        assert!((camera.target() - camera.position() - dir_before).length() < 1e-4);
    }

    #[test]
    fn framing_extreme_bounding_box_stays_finite() {
        let bbox = BoundingBox {
            min: Position::new(-1e38, -1e38, -1e38),
            max: Position::new(1e38, 1e38, 1e38),
        };
        let camera = Camera::framing(AspectRatio::new(16.0, 9.0), bbox);
        assert!(camera.position().is_finite());
        assert!(camera.target().is_finite());
        for col in camera.uniform().view_proj {
            assert!(col.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn screen_ray_goes_through_what_is_projected_to_that_pixel_at_every_scale() {
        for viewport in [(1280.0, 800.0), (300.0, 900.0)] {
            for (radius, offset) in [
                (0.1_f32, 0.0_f32),
                (1.0, 0.0),
                (5.0, 100.0),
                (500.0, 0.0),
                (50_000.0, 1000.0),
                (1e7, 0.0),
            ] {
                let bbox = BoundingBox {
                    min: Position::new(offset - radius, -radius, offset - radius),
                    max: Position::new(offset + radius, radius, offset + radius),
                };
                let mut camera = Camera::framing(AspectRatio::new(viewport.0, viewport.1), bbox);
                for step in 0..12 {
                    camera.orbit(31.0, if step % 2 == 0 { 17.0 } else { -23.0 });
                    let point = Vec3::splat(offset) + Vec3::new(0.7, -0.4, 0.2) * radius
                        - Vec3::new(0.0, offset, 0.0);
                    let (x, y) = camera.project_to_screen(point, viewport).unwrap();
                    let (origin, direction) = camera.screen_ray(x, y, viewport);
                    let to_point = point - origin;
                    assert!((direction.length() - 1.0).abs() < 1e-5);
                    assert!(direction.dot(to_point) > 0.0);
                    let miss = to_point.normalize().cross(direction).length();
                    assert!(miss < 1e-5, "radius {radius} offset {offset}: {miss}");
                }
            }
        }
    }

    #[test]
    fn screen_ray_does_not_depend_on_the_clip_planes() {
        let mut camera = Camera::new(AspectRatio::new(800.0, 600.0));
        let before = camera.screen_ray(123.0, 456.0, (800.0, 600.0));
        camera.set_clip_planes(1e-3, 1e12);
        assert_eq!(camera.screen_ray(123.0, 456.0, (800.0, 600.0)), before);
    }

    #[test]
    fn zooming_out_never_moves_the_camera_inwards() {
        for radius in [1.0_f32, 4_000.0, 20_000.0, 1e9] {
            let corner = Position::new(radius, radius, radius);
            let bbox = BoundingBox {
                min: Position::new(-radius, -radius, -radius),
                max: corner,
            };
            let mut camera = Camera::framing(AspectRatio::new(16.0, 9.0), bbox);
            let distance = |camera: &Camera| (camera.position() - camera.target()).length();
            let framed = distance(&camera);
            for _ in 0..100 {
                let before = distance(&camera);
                camera.zoom(1.1);
                assert!(distance(&camera) >= before * 0.9999, "radius {radius}");
            }
            assert!(distance(&camera) > framed * 2.0, "radius {radius}");

            // Everything is still in front of the far plane from out there.
            let view_proj = Mat4::from_cols_array_2d(&camera.uniform().view_proj);
            let far = view_proj * (-Vec3::from(corner.as_array())).extend(1.0);
            assert!(far.z <= far.w, "radius {radius}");
        }

        // Nor does zooming in ever move it outwards.
        let mut camera = Camera::with_config(
            AspectRatio::new(1.0, 1.0),
            CameraConfig {
                initial_position: Vec3::new(0.0, 0.0, 0.2),
                initial_target: Vec3::ZERO,
                ..CameraConfig::default()
            },
        );
        camera.zoom(0.9);
        assert!(camera.position().z <= 0.2);
    }
}
