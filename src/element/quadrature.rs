//! Gauss-Lobatto quadrature rules on `[0, 1]` for distributed-plasticity beam-columns.
//!
//! Gauss-Lobatto rules include both element endpoints (`xi = 0.0` and `xi = 1.0`), which is
//! essential in OpenSees (`LobattoBeamIntegration`) for accurately capturing end plastic hinges
//! in reinforced concrete members.

use crate::error::ConcreteError;

/// Returns `(xi, weight)` Gauss-Lobatto quadrature points mapped onto `[0.0, 1.0]` such that
/// `sum(weights) == 1.0`.
///
/// Supports `n_points` in `2..=7`.
pub fn gauss_lobatto_01(n_points: usize) -> Result<Vec<(f64, f64)>, ConcreteError> {
    // Nodes t in [-1, 1] and weights w with sum(w) = 2.
    let raw: &[(f64, f64)] = match n_points {
        2 => &[(-1.0, 1.0), (1.0, 1.0)],
        3 => &[(-1.0, 1.0 / 3.0), (0.0, 4.0 / 3.0), (1.0, 1.0 / 3.0)],
        4 => &[
            (-1.0, 1.0 / 6.0),
            (-0.447_213_595_499_957_9, 5.0 / 6.0),
            (0.447_213_595_499_957_9, 5.0 / 6.0),
            (1.0, 1.0 / 6.0),
        ],
        5 => &[
            (-1.0, 0.1),
            (-0.654_653_670_707_977_1, 49.0 / 90.0),
            (0.0, 32.0 / 45.0),
            (0.654_653_670_707_977_1, 49.0 / 90.0),
            (1.0, 0.1),
        ],
        6 => &[
            (-1.0, 1.0 / 15.0),
            (-0.765_055_323_929_464_7, 0.378_474_956_297_847),
            (-0.285_231_516_480_645_1, 0.554_858_377_035_486_3),
            (0.285_231_516_480_645_1, 0.554_858_377_035_486_3),
            (0.765_055_323_929_464_7, 0.378_474_956_297_847),
            (1.0, 1.0 / 15.0),
        ],
        7 => &[
            (-1.0, 1.0 / 21.0),
            (-0.830_223_896_278_566_9, 0.276_826_047_361_565_9),
            (-0.468_848_793_470_714_2, 0.431_745_381_209_862_6),
            (0.0, 256.0 / 525.0),
            (0.468_848_793_470_714_2, 0.431_745_381_209_862_6),
            (0.830_223_896_278_566_9, 0.276_826_047_361_565_9),
            (1.0, 1.0 / 21.0),
        ],
        _ => {
            return Err(ConcreteError::InvalidParameter(format!(
                "Gauss-Lobatto integration points must be in 2..=7, got {n_points}"
            )));
        }
    };

    Ok(raw
        .iter()
        .map(|&(t, w)| (0.5 * (t + 1.0), 0.5 * w))
        .collect())
}
