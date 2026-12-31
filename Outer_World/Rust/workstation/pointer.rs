//! Pointer travel — the hand's path to a target.
//!
//! The desktop tool used to teleport: one XTest motion event put the
//! pointer on its target with no journey in between. A hand does not
//! do that. This is the hand's physics — the pointer as a critically
//! damped spring per axis (`super::kinematics`), stepped at the
//! pointer's frame rate until it settles within a pixel of the
//! target. The daemon serves the resulting waypoints over
//! `GET_POINTER_PATH`; the mind's desktop tool rides them.

use super::kinematics::damped_spring_step;

/// The pointer's frame rate — the cadence waypoints are stepped at
/// (60 fps, matching the desktop tool's feed rhythm).
pub const POINTER_DT_S: f64 = 0.016;
/// The hand's natural spring rate — critical damping per axis, so the
/// pointer approaches without overshoot and settles without hunting.
pub const POINTER_OMEGA: f64 = 8.0;
/// Path length cap: a settle is bounded, so a reply is bounded — a
/// pathological request cannot grow an unbounded response.
pub const POINTER_PATH_MAX: usize = 256;
/// The settle band — within half a pixel, at rest, is arrived.
pub const POINTER_SETTLE_PX: f64 = 0.5;

/// The damped-spring path from `(sx, sy)` to `(tx, ty)`: waypoints
/// the pointer rides, starting on the start and settling onto the
/// target. Duration is the spring's own — a short reach finishes
/// fast, a long one takes the time a hand takes.
pub fn pointer_path(sx: i32, sy: i32, tx: i32, ty: i32) -> Vec<(i32, i32)> {
    let (mut ax, mut ay): (f64, f64) = (sx as f64, sy as f64);
    let (mut vx, mut vy): (f64, f64) = (0.0, 0.0);
    let (tfx, tfy) = (tx as f64, ty as f64);
    let mut path = vec![(sx, sy)];
    while path.len() < POINTER_PATH_MAX {
        if (ax - tfx).abs() < POINTER_SETTLE_PX
            && (ay - tfy).abs() < POINTER_SETTLE_PX
            && vx.abs() < POINTER_SETTLE_PX
            && vy.abs() < POINTER_SETTLE_PX
        {
            break;
        }
        damped_spring_step(&mut ax, &mut vx, tfx, POINTER_OMEGA, POINTER_DT_S);
        damped_spring_step(&mut ay, &mut vy, tfy, POINTER_OMEGA, POINTER_DT_S);
        path.push((ax.round() as i32, ay.round() as i32));
    }
    path
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_starts_on_the_start_and_settles_on_the_target() {
        let path = pointer_path(0, 0, 400, 300);
        assert_eq!(path[0], (0, 0));
        assert_eq!(*path.last().unwrap(), (400, 300));
        assert!(path.len() > 2, "a real reach travels");
    }

    #[test]
    fn critically_damped_approach_never_overshoots() {
        let path = pointer_path(0, 0, 200, 0);
        for &(x, _y) in &path {
            assert!(x <= 200, "overshot past the target: {x}");
        }
    }

    #[test]
    fn a_short_reach_takes_fewer_points_than_a_long_one() {
        let near = pointer_path(0, 0, 10, 10);
        let far = pointer_path(0, 0, 1000, 1000);
        assert!(near.len() < far.len());
        assert!(far.len() <= POINTER_PATH_MAX);
    }

    #[test]
    fn a_zero_move_is_a_single_point() {
        let path = pointer_path(50, 50, 50, 50);
        assert_eq!(path, vec![(50, 50)]);
    }
}
