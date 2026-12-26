//! Intraocular pressure: production/drainage balance + ocular rigidity.
//! Port of eye/iop.py.

pub struct IntraocularPressure {
    pub p_aq: f64,
    pub c: f64,
    pub p_v: f64,
    pub v_eye: f64,
    pub rigidity_k: f64,
}

impl Default for IntraocularPressure {
    fn default() -> Self {
        Self {
            p_aq: 2.4,
            c: 0.30,
            p_v: 7.5,
            v_eye: 6.0,
            rigidity_k: 0.0126,
        }
    }
}

impl IntraocularPressure {
    pub fn new() -> Self {
        Self::default()
    }

    /// Steady-state IOP (mmHg).
    pub fn iop(&self) -> f64 {
        self.p_aq / self.c + self.p_v
    }

    /// Outflow rate at given IOP (uL/min).
    pub fn outflow(&self, iop: f64) -> f64 {
        self.c * (iop - self.p_v)
    }

    /// Volume change (uL) for pressure change P1->P2 (mmHg, linearized).
    pub fn delta_volume(&self, p1: f64, p2: f64) -> f64 {
        (p2 - p1) / self.rigidity_k
    }

    /// New IOP after injecting dV microliters (cube-root rigidity).
    pub fn pressure_for_volume(&self, v_initial: f64, dv: f64) -> f64 {
        let p1 = self.iop();
        let strain = dv / v_initial;
        p1 + self.rigidity_k * 1000.0 * strain.powf(1.0 / 3.0)
    }

    /// IOP if outflow facility drops by factor (TM obstruction).
    pub fn glaucomatous_iop(&self, resistance_factor: f64) -> f64 {
        self.p_aq / (self.c / resistance_factor) + self.p_v
    }
}

/// TM as a deformable porous medium (simplified 1D poroelastic model).
pub struct TrabecularMeshwork {
    pub thickness: f64,
    pub k0: f64,
    pub mu: f64,
    pub gamma: f64,
    pub nx: usize,
    pub dx: f64,
}

impl TrabecularMeshwork {
    pub fn new() -> Self {
        let thickness = 0.0002;
        let nx = 50;
        Self {
            thickness,
            k0: 1e-14,
            mu: 0.89e-3,
            gamma: 5.0,
            nx,
            dx: thickness / nx as f64,
        }
    }

    /// Strain-dependent permeability: compression reduces k.
    pub fn permeability(&self, strain: f64) -> f64 {
        self.k0 * (-self.gamma * strain).exp()
    }

    /// Outflow resistance at given tissue strain (scaled units).
    pub fn resistance(&self, strain: f64) -> f64 {
        let k = self.permeability(strain);
        let r_si = self.mu * self.thickness / k;
        r_si * 133.3 * 1e6
    }

    /// Steady IOP given TM compressive strain.
    pub fn iop_with_strain(&self, strain: f64, p_aq: f64, c_ref: f64, p_v: f64) -> f64 {
        let r = self.resistance(strain);
        let c_eff = c_ref * (self.resistance(0.0) / r.max(1e-30));
        p_aq / c_eff + p_v
    }
}

impl Default for TrabecularMeshwork {
    fn default() -> Self {
        Self::new()
    }
}
