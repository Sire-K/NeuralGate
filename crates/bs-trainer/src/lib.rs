use candle_core::{DType, Device, Result as CandleResult, Tensor};
use candle_nn::{linear, Linear, Module, Optimizer, ParamsAdamW, VarBuilder, VarMap, loss};
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdDate {
    pub year: i32,
    pub month: u8,
    pub day: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BsDate {
    pub year: i32,
    pub month: u8,
    pub day: u8,
}

#[derive(Debug, Clone)]
pub struct AdBsSample {
    pub ad: AdDate,
    pub bs: BsDate,
    /// Ground-truth BS day index (e.g. days since a fixed BS epoch)
    pub bs_day_index: f32,
}

#[derive(Debug, Clone, Default)]
pub struct EvalMetrics {
    pub total: usize,
    pub exact_matches: usize,
    pub exact_match_pct: f64,
    pub err_zero_days: usize,
    pub err_plus_minus_one_day: usize,
    pub err_gt_one_day: usize,
}

pub fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

/// 7 normalized/cyclical features from a Gregorian date
pub fn encode_ad_features(ad: AdDate, day_of_year: u16, ref_year: f32) -> [f32; 7] {
    let leap = is_leap_year(ad.year);
    let days_in_year = if leap { 366.0 } else { 365.0 };
    let angle = 2.0 * PI as f32 * (day_of_year as f32) / 365.25;

    [
        (ad.year as f32 - ref_year) / 50.0,
        (ad.month as f32 - 6.5) / 6.5,
        (ad.day as f32 - 15.5) / 15.5,
        (day_of_year as f32) / days_in_year,
        angle.sin(),
        angle.cos(),
        if leap { 1.0 } else { 0.0 },
    ]
}

pub struct BsMlp {
    fc1: Linear,
    fc2: Linear,
    out: Linear,
}

impl BsMlp {
    pub fn new(in_dim: usize, hidden: usize, vb: VarBuilder) -> CandleResult<Self> {
        Ok(Self {
            fc1: linear(in_dim, hidden, vb.pp("fc1"))?,
            fc2: linear(hidden, hidden, vb.pp("fc2"))?,
            out: linear(hidden, 1, vb.pp("out"))?,
        })
    }
}

impl Module for BsMlp {
    fn forward(&self, xs: &Tensor) -> CandleResult<Tensor> {
        let h = self.fc1.forward(xs)?.silu()?;
        let h = self.fc2.forward(&h)?.silu()?;
        self.out.forward(&h)
    }
}

pub fn train_candle_mlp(
    x_train: &Tensor,
    y_train: &Tensor,
    device: &Cpu,
    epochs: usize,
    lr: f64,
) -> CandleResult<(VarMap, BsMlp)> {
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
    let in_dim = x_train.dim(1)?;
    let model = BsMlp::new(in_dim, 64, vb)?;
    let mut opt = candle_nn::AdamW::new(varmap.all_vars(), ParamsAdamW { lr, ..Default::default() })?;

    for _epoch in 0..epochs {
        let pred = model.forward(x_train)?.squeeze(1)?;
        let mse = loss::mse(&pred, y_train)?;
        opt.backward_step(&mse)?;
    }

    Ok((varmap, model))
}

pub fn evaluate_day_indices(
    samples: &[AdBsSample],
    predicted_bs_day_indices: &[f32],
    decode_bs: impl Fn(i32) -> BsDate,
) -> EvalMetrics {
    let mut metrics = EvalMetrics {
        total: samples.len(),
        ..Default::default()
    };

    for (sample, &pred_idx) in samples.iter().zip(predicted_bs_day_indices.iter()) {
        let pred_rounded = pred_idx.round() as i32;
        let actual_rounded = sample.bs_day_index.round() as i32;
        let diff_days = (pred_rounded - actual_rounded).abs();

        if diff_days == 0 {
            metrics.err_zero_days += 1;
        } else if diff_days == 1 {
            metrics.err_plus_minus_one_day += 1;
        } else {
            metrics.err_gt_one_day += 1;
        }

        if decode_bs(pred_rounded) == sample.bs {
            metrics.exact_matches += 1;
        }
    }

    if metrics.total > 0 {
        metrics.exact_match_pct = (metrics.exact_matches as f64 / metrics.total as f64) * 100.0;
    }

    metrics
}
