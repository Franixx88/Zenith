//! Small, independently testable search controls. Every constant below keeps
//! its hand-picked baseline value; the table only makes them settable so SPSA
//! can tune them. A value changes only after a held-out match supports it.

/// One table generates the struct, its defaults, range checks and the UCI
/// names. `$uci` is shown to GUIs; matching is case-insensitive.
macro_rules! search_parameters {
    ($($(#[$doc:meta])* $field:ident: $ty:ty = $default:expr, $min:expr, $max:expr, $uci:literal;)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct SearchParameters {
            $($(#[$doc])* pub $field: $ty,)*
        }
        impl Default for SearchParameters {
            fn default() -> Self {
                Self { $($field: $default,)* }
            }
        }
        impl SearchParameters {
            /// (UCI name, default, min, max) for every parameter.
            pub const OPTIONS: &'static [(&'static str, i32, i32, i32)] =
                &[$(($uci, $default as i32, $min, $max),)*];

            pub fn validate(self) -> Result<Self, String> {
                $(
                    let value = i32::from(self.$field);
                    if !($min..=$max).contains(&value) {
                        return Err(format!("{} must be {}..{}", $uci, $min, $max));
                    }
                )*
                Ok(self)
            }

            /// Set one parameter by UCI name (any case). `Ok(false)` means the
            /// name is not a search parameter; the result is range-checked.
            pub fn set(&mut self, name: &str, value: &str) -> Result<bool, String> {
                $(
                    if name.eq_ignore_ascii_case($uci) {
                        let number = value
                            .trim()
                            .parse::<i32>()
                            .map_err(|_| format!("{} requires an integer", $uci))?;
                        if !($min..=$max).contains(&number) {
                            return Err(format!("{} must be {}..{}", $uci, $min, $max));
                        }
                        self.$field = <$ty>::try_from(number).map_err(|_| format!("{} out of range", $uci))?;
                        return Ok(true);
                    }
                )*
                Ok(false)
            }
        }
    };
}

search_parameters! {
    rfp_margin: i32 = 120, 40, 300, "RFP Margin";
    futility_margin: i32 = 120, 40, 300, "Futility Margin";
    nmp_base_reduction: i16 = 3, 2, 5, "NMP Base Reduction";
    /// Hundredths: 300 means ln(depth)*ln(move_number)/3.0.
    lmr_divisor: u16 = 300, 150, 600, "LMR Divisor";
    /// Hundredths added to every LMR table entry before truncation.
    lmr_offset: i32 = 100, 0, 250, "LMR Offset";
    rfp_offset: i32 = 70, 0, 200, "RFP Offset";
    /// Percent of the RFP depth margin removed while improving.
    rfp_improving: i32 = 50, 0, 100, "RFP Improving";
    rfp_depth: i32 = 6, 3, 10, "RFP Depth";
    futility_offset: i32 = 100, 0, 250, "Futility Offset";
    futility_tt_pv: i32 = 80, 0, 200, "Futility TT PV";
    nmp_depth_divisor: i32 = 4, 2, 8, "NMP Depth Divisor";
    nmp_eval_divisor: i32 = 160, 60, 400, "NMP Eval Divisor";
    lmr_history_divisor: i32 = 4000, 1000, 16000, "LMR History Divisor";
    lmp_base: i32 = 3, 1, 8, "LMP Base";
    history_prune: i32 = 1500, 300, 4000, "History Prune";
    quiet_see: i32 = 30, 5, 120, "Quiet SEE";
    probcut_margin: i32 = 180, 60, 400, "ProbCut Margin";
    probcut_improving: i32 = 50, 0, 150, "ProbCut Improving";
    singular_depth_margin: i32 = 2, 1, 6, "Singular Depth Margin";
    singular_double_margin: i32 = 20, 0, 80, "Singular Double Margin";
    aspiration_window: i32 = 35, 10, 120, "Aspiration Window";
    qsearch_delta: i32 = 180, 50, 400, "QSearch Delta";
    qsearch_see: i32 = 80, 0, 250, "QSearch SEE";
    history_bonus_scale: i32 = 16, 4, 48, "History Bonus Scale";
    history_bonus_max: i32 = 2048, 512, 8192, "History Bonus Max";
    continuation_bonus_scale: i32 = 8, 2, 32, "Continuation Bonus Scale";
    continuation_bonus_max: i32 = 1024, 256, 4096, "Continuation Bonus Max";
}

impl SearchParameters {
    /// The four controls that predate the tuning table stay visible to GUIs;
    /// the rest are listed only by builds with the `tune` feature.
    pub const PUBLIC: [&'static str; 4] = [
        "RFP Margin",
        "Futility Margin",
        "NMP Base Reduction",
        "LMR Divisor",
    ];

    pub(super) fn reductions(self) -> Vec<i16> {
        (0..128 * 256)
            .map(|index| {
                let depth = (index / 256) as f64;
                let number = (index % 256) as f64;
                (f64::from(self.lmr_offset) / 100.0
                    + depth.max(1.0).ln() * number.max(1.0).ln()
                        / (f64::from(self.lmr_divisor) / 100.0)) as i16
            })
            .collect()
    }
}

/// Per-node confidence shared by pruning and reductions. Correction is in cp,
/// not the fixed-point units used internally by correction-history tables.
#[derive(Clone, Copy)]
pub(super) struct Selectivity {
    pub depth: i16,
    pub tt_pv: bool,
    pub cut_node: bool,
    pub improving: bool,
    pub correction: i32,
}
impl Selectivity {
    pub fn rfp_margin(self, p: &SearchParameters) -> i32 {
        p.rfp_margin * i32::from(self.depth) + p.rfp_offset
            - i32::from(self.improving) * p.rfp_margin * p.rfp_improving / 100
            + 2 * self.correction
    }
    pub fn null_reduction(self, p: &SearchParameters, eval_margin: i32) -> i16 {
        (p.nmp_base_reduction
            + self.depth / p.nmp_depth_divisor as i16
            + (eval_margin.max(0) / p.nmp_eval_divisor).min(3) as i16
            - i16::from(self.tt_pv)
            - (self.correction / 64).min(2) as i16)
            .clamp(2, (self.depth - 1).max(2))
    }
    pub fn lmr(self, p: &SearchParameters, base: i16, history: i32) -> i16 {
        (base + i16::from(self.cut_node)
            - i16::from(self.improving)
            - i16::from(self.tt_pv)
            - (history / p.lmr_history_divisor) as i16
            - (self.correction / 80).min(2) as i16)
            .clamp(0, (self.depth - 2).max(0))
    }
    pub fn quiet_limit(self, p: &SearchParameters, lmr_depth: i16) -> usize {
        (p.lmp_base as usize + usize::from(lmr_depth.max(0) as u16).pow(2))
            * if self.improving { 2 } else { 1 }
    }
    pub fn futility_margin(self, p: &SearchParameters, lmr_depth: i16) -> i32 {
        p.futility_offset
            + p.futility_margin * i32::from(lmr_depth.max(0) + 1)
            + 2 * self.correction
            + p.futility_tt_pv * i32::from(self.tt_pv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn uncertainty_and_pv_protect_depth_while_eval_surplus_strengthens_null() {
        let p = SearchParameters::default();
        let plain = Selectivity {
            depth: 10,
            tt_pv: false,
            cut_node: true,
            improving: false,
            correction: 0,
        };
        let uncertain = Selectivity {
            correction: 128,
            ..plain
        };
        let pv = Selectivity {
            tt_pv: true,
            ..plain
        };
        assert!(uncertain.rfp_margin(&p) > plain.rfp_margin(&p));
        assert!(uncertain.futility_margin(&p, 3) > plain.futility_margin(&p, 3));
        assert!(uncertain.lmr(&p, 4, 0) < plain.lmr(&p, 4, 0));
        assert!(pv.lmr(&p, 4, 0) < plain.lmr(&p, 4, 0));
        assert!(plain.null_reduction(&p, 640) > plain.null_reduction(&p, 0));
        assert!(uncertain.null_reduction(&p, 0) < plain.null_reduction(&p, 0));
        assert!(plain.lmr(&p, 4, 8000) < plain.lmr(&p, 4, -8000));
        for depth in 3..=120 {
            let s = Selectivity { depth, ..uncertain };
            assert!((0..=depth - 2).contains(&s.lmr(&p, 120, -16000)));
            assert!((2..depth).contains(&s.null_reduction(&p, 30_000)));
        }
    }

    #[test]
    fn defaults_reproduce_the_hand_picked_formulas() {
        let p = SearchParameters::default();
        for depth in 1..=12i16 {
            for improving in [false, true] {
                for correction in [0, 37, 128] {
                    let s = Selectivity {
                        depth,
                        tt_pv: false,
                        cut_node: false,
                        improving,
                        correction,
                    };
                    assert_eq!(
                        s.rfp_margin(&p),
                        120 * i32::from(depth) + 70 - i32::from(improving) * 120 / 2
                            + 2 * correction
                    );
                    assert_eq!(
                        s.futility_margin(&p, depth),
                        100 + 120 * i32::from(depth + 1) + 2 * correction
                    );
                }
            }
        }
        let old: Vec<i16> = (0..128 * 256)
            .map(|index| {
                let depth = (index / 256) as f64;
                let number = (index % 256) as f64;
                (1.0 + depth.max(1.0).ln() * number.max(1.0).ln() / 3.0) as i16
            })
            .collect();
        assert_eq!(p.reductions(), old);
    }

    #[test]
    fn parameters_are_set_by_name_and_range_checked() {
        let mut p = SearchParameters::default();
        assert_eq!(p.set("qsearch delta", "200"), Ok(true));
        assert_eq!(p.qsearch_delta, 200);
        assert_eq!(p.set("Unknown", "1"), Ok(false));
        assert!(p.set("QSearch Delta", "20").is_err());
        assert!(p.set("NMP Base Reduction", "65535").is_err());
        assert!(p.set("LMR Divisor", "x").is_err());
        assert_eq!(p.qsearch_delta, 200);
        assert!(p.validate().is_ok());
        for &(name, default, min, max) in SearchParameters::OPTIONS {
            assert!(min <= default && default <= max, "{name}");
        }
        assert!(SearchParameters::default().validate().is_ok());
    }
}
