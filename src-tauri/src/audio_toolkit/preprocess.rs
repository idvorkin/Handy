//! Voice preprocessing before transcription: a voice boost (band-limit, level
//! the speech, soft-limit) and an optional spectral-gate denoiser. Both work
//! on 16 kHz mono f32, the audio every model here takes.
//!
//! Ported from Audio Debugger's `Processing.swift` (idvorkin/audio-debugger).
//! The algorithms and their thresholds are the same; the differences are
//! named where they occur:
//! - the boost's gain is capped at +40 dB, and frames of digital silence are
//!   left out of its level estimate, so silence (or a clip padded with zeros)
//!   is never lifted into audible noise;
//! - the denoiser's frame is 512 samples (32 ms at 16 kHz) instead of 2048
//!   (43 ms at Audio Debugger's 48 kHz; 128 ms here would smear speech);
//! - [`StreamingVoiceBoost`] is a causal version of the boost for models that
//!   decode audio as it arrives, with a running level estimate.

use std::sync::OnceLock;

use rustfft::{num_complex::Complex32, FftPlanner};

use super::constants::WHISPER_SAMPLE_RATE;

const RATE: f32 = WHISPER_SAMPLE_RATE as f32;

/// The level the speech is brought to, in dBFS RMS.
pub const TARGET_DB: f32 = -16.0;
/// The most the boost will raise anything, in dB. Not in Audio Debugger: a
/// recording of near-silence (no voice, VAD off) would otherwise be lifted to
/// the target like speech. +40 dB still brings -56 dBFS speech to the target.
pub const MAX_GAIN_DB: f32 = 40.0;
/// tanh soft limiter drive: unity gain for small signals, peaks under 1/drive.
const DRIVE: f32 = 1.2;
/// 20 ms level frames.
const LEVEL_FRAME: usize = (WHISPER_SAMPLE_RATE / 50) as usize;
/// A frame at or under this RMS (-120 dBFS) is digital silence, not the room:
/// a muted start, a dropout, or the zero padding added to short clips. The
/// denoiser excludes it from its noise profile by the same rule.
const SILENCE_RMS: f32 = 1e-6;
/// Speech is at least this much (6 dB) over the floor.
const SPEECH_OVER_FLOOR: f32 = 2.0;
/// How fast the streaming boost's gain follows its estimate: up slowly, so a
/// wrong early estimate can't slam the first syllable into the limiter, and
/// down fast, so a loud word isn't overdriven.
const GAIN_RISE_S: f32 = 0.1;
const GAIN_FALL_S: f32 = 0.01;
/// The streaming boost stays at unity until this many frames (100 ms) pass
/// the speech rule: one transient is not a voice.
const STREAM_MIN_SPEECH_FRAMES: usize = 5;
/// The denoiser's STFT frame (32 ms at 16 kHz), hop a quarter of it.
pub const DENOISE_FRAME: usize = 512;
/// Bins under the noise threshold are turned down by this much (0.9 = -20 dB).
pub const DENOISE_REDUCTION: f32 = 0.9;

/// Which passes run on audio before it is transcribed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Preprocess {
    pub voice_boost: bool,
    pub noise_reduction: bool,
}

static OVERRIDE: OnceLock<Preprocess> = OnceLock::new();

impl Preprocess {
    /// The passes for this process: the settings', unless the command line
    /// overrode them for this run (`--voice-boost`, `--noise-reduction`).
    pub fn resolve(voice_boost: bool, noise_reduction: bool) -> Self {
        OVERRIDE.get().copied().unwrap_or(Self {
            voice_boost,
            noise_reduction,
        })
    }

    /// A runtime-only override of the settings, for the command line. It is
    /// never persisted. Only the first call takes effect.
    pub fn set_override(preprocess: Self) {
        let _ = OVERRIDE.set(preprocess);
    }

    pub fn is_noop(self) -> bool {
        !self.voice_boost && !self.noise_reduction
    }

    /// Runs the passes on a whole clip: denoise first, then boost, as Audio
    /// Debugger chains them (the boost then levels the cleaned speech).
    pub fn apply(self, audio: Vec<f32>) -> Vec<f32> {
        let audio = if self.noise_reduction {
            denoise(&audio, DENOISE_REDUCTION, DENOISE_FRAME)
        } else {
            audio
        };
        if self.voice_boost {
            voice_boost(&audio, TARGET_DB)
        } else {
            audio
        }
    }
}

/// One RBJ-cookbook biquad section (Butterworth Q), direct form I, with its
/// state, so audio can go through it in pieces.
#[derive(Clone, Copy, Debug)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl Biquad {
    fn high_pass(f: f32, rate: f32) -> Self {
        Self::make(f, rate, true)
    }

    fn low_pass(f: f32, rate: f32) -> Self {
        Self::make(f, rate, false)
    }

    fn make(f: f32, rate: f32, high: bool) -> Self {
        let w = 2.0 * std::f32::consts::PI * f / rate;
        let alpha = w.sin() / (2.0 * std::f32::consts::FRAC_1_SQRT_2);
        let c = w.cos();
        let a0 = 1.0 + alpha;
        let b1 = if high { -(1.0 + c) } else { 1.0 - c };
        let b0 = if high {
            (1.0 + c) / 2.0
        } else {
            (1.0 - c) / 2.0
        };
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b0 / a0,
            a1: -2.0 * c / a0,
            a2: (1.0 - alpha) / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// The boost's band limit: 90 Hz–7.5 kHz, 4th order each side (two cascaded
/// sections). The high-pass takes out rumble, hum and handling noise; the
/// low-pass the hiss above the speech band.
#[derive(Clone, Copy, Debug)]
struct VoiceBand([Biquad; 4]);

impl VoiceBand {
    fn new() -> Self {
        let hp = Biquad::high_pass(90.0, RATE);
        let lp = Biquad::low_pass(7500.0_f32.min(RATE / 2.0 - 1.0), RATE);
        Self([hp, hp, lp, lp])
    }

    fn process(&mut self, x: f32) -> f32 {
        self.0.iter_mut().fold(x, |v, section| section.process(v))
    }
}

fn rms(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
}

/// The linear gain that brings the speech in `loudness` (20 ms frame RMS
/// values, digital silence already left out) to `target_db`. Speech is the
/// frames at least 6 dB over the floor (the 20th-percentile frame), levelled
/// by their median: a fixed percentile of all frames lands on the background
/// when only a second of a 20-second clip is speech, and drives that speech
/// hard into the limiter.
///
/// With no frame over the floor (a sustained sound), a whole clip
/// (`min_speech: None`) is levelled by its 90th-percentile frame, as in Audio
/// Debugger. A stream (`Some(n)`) instead waits for `n` speech frames: what
/// it has heard so far may be only the room (VAD hands over up to 450 ms of
/// pre-roll before each word), and that must not be lifted to speech level.
/// `None` when there is nothing to level yet.
fn speech_gain(loudness: &mut [f32], target_db: f32, min_speech: Option<usize>) -> Option<f32> {
    if loudness.is_empty() {
        return None;
    }
    loudness.sort_by(f32::total_cmp);
    let frames = loudness.len();
    let floor = loudness[frames / 5];
    let speech: Vec<f32> = loudness
        .iter()
        .copied()
        .filter(|&l| l >= floor * SPEECH_OVER_FLOOR)
        .collect();
    let loud = match min_speech {
        Some(n) if speech.len() < n.max(1) => return None,
        None if speech.is_empty() => loudness[(frames - 1).min((frames as f32 * 0.9) as usize)],
        _ => speech[speech.len() / 2],
    };
    if loud <= 0.0 {
        return None;
    }
    let max_gain = 10f32.powf(MAX_GAIN_DB / 20.0);
    Some((10f32.powf(target_db / 20.0) / loud).min(max_gain))
}

fn soft_limit(x: f32, gain: f32) -> f32 {
    (x * gain * DRIVE).tanh() / DRIVE
}

/// Voice boost: band-limit to 90 Hz–7.5 kHz (4th order each side), bring the
/// speech to `target_db` RMS, then soft-limit with tanh so peaks round off
/// instead of clipping. See [`speech_gain`] for what counts as speech. Audio
/// with no level to measure (all digital silence) is only band-limited, so
/// silence stays silence.
pub fn voice_boost(x: &[f32], target_db: f32) -> Vec<f32> {
    let mut band = VoiceBand::new();
    let y: Vec<f32> = x.iter().map(|&v| band.process(v)).collect();
    let mut loudness: Vec<f32> = y
        .as_chunks::<LEVEL_FRAME>()
        .0
        .iter()
        .map(|frame| rms(frame))
        .filter(|&l| l > SILENCE_RMS)
        .collect();
    match speech_gain(&mut loudness, target_db, None) {
        Some(gain) => y.into_iter().map(|v| soft_limit(v, gain)).collect(),
        None => y,
    }
}

/// The voice boost for audio that arrives in pieces and is decoded as it
/// arrives (a streaming model), so there is no whole clip to measure. The
/// filters are the same and carry their state across pieces. The gain comes
/// from every 20 ms frame heard so far, by the same speech rule, but with no
/// fallback for audio with no speech in it: it stays at unity until 100 ms of
/// frames stand 6 dB over the floor, so the room heard before the first word
/// is never boosted. It then rises toward the estimate with a 100 ms time
/// constant and falls with a 10 ms one.
pub struct StreamingVoiceBoost {
    band: VoiceBand,
    target_db: f32,
    frame_sum_sq: f32,
    frame_len: usize,
    loudness: Vec<f32>,
    target_gain: f32,
    gain: f32,
    rise: f32,
    fall: f32,
}

impl StreamingVoiceBoost {
    pub fn new(target_db: f32) -> Self {
        Self {
            band: VoiceBand::new(),
            target_db,
            frame_sum_sq: 0.0,
            frame_len: 0,
            loudness: Vec::new(),
            target_gain: 1.0,
            gain: 1.0,
            rise: 1.0 - (-1.0 / (GAIN_RISE_S * RATE)).exp(),
            fall: 1.0 - (-1.0 / (GAIN_FALL_S * RATE)).exp(),
        }
    }

    /// Boosts one piece of the stream in place.
    pub fn process(&mut self, pcm: &mut [f32]) {
        for sample in pcm.iter_mut() {
            let y = self.band.process(*sample);
            self.frame_sum_sq += y * y;
            self.frame_len += 1;
            if self.frame_len == LEVEL_FRAME {
                let level = (self.frame_sum_sq / LEVEL_FRAME as f32).sqrt();
                if level > SILENCE_RMS {
                    self.loudness.push(level);
                    let mut sorted = self.loudness.clone();
                    if let Some(gain) =
                        speech_gain(&mut sorted, self.target_db, Some(STREAM_MIN_SPEECH_FRAMES))
                    {
                        self.target_gain = gain;
                    }
                }
                self.frame_sum_sq = 0.0;
                self.frame_len = 0;
            }
            let rate = if self.target_gain > self.gain {
                self.rise
            } else {
                self.fall
            };
            self.gain += (self.target_gain - self.gain) * rate;
            *sample = soft_limit(y, self.gain);
        }
    }
}

/// A Hann window, periodic (sums cleanly under overlap-add).
fn hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos())
        .collect()
}

fn decibels(amplitude: f32) -> f32 {
    20.0 * amplitude.max(1e-10).log10()
}

/// Spectral-gating noise reduction. The noise profile (per-bin mean + 1.5σ
/// in dB) comes from the quietest 20% of STFT frames: profiling the whole
/// clip would count sustained voice as noise and gate it away. Bins under the
/// threshold are turned down by `reduction` (0.9 = -20 dB); the mask is
/// smoothed over 3 frames × 3 bins to avoid "musical noise". Audio shorter
/// than two frames, or with nothing but digital silence, comes back as is.
pub fn denoise(x: &[f32], reduction: f32, frame_size: usize) -> Vec<f32> {
    let hop = frame_size / 4;
    if frame_size < 4 || x.len() < frame_size * 2 {
        return x.to_vec();
    }
    let mut planner = FftPlanner::<f32>::new();
    let forward = planner.plan_fft_forward(frame_size);
    let inverse = planner.plan_fft_inverse(frame_size);
    let window = hann_window(frame_size);
    let bins = frame_size / 2 + 1;

    let mut padded = vec![0.0f32; frame_size];
    padded.extend_from_slice(x);
    padded.extend(std::iter::repeat_n(0.0, frame_size));
    let starts: Vec<usize> = (0..=padded.len() - frame_size).step_by(hop).collect();

    let mut spectra: Vec<Vec<Complex32>> = Vec::with_capacity(starts.len());
    let mut mags: Vec<Vec<f32>> = Vec::with_capacity(starts.len());
    let mut energy: Vec<f32> = Vec::with_capacity(starts.len());
    for &s in &starts {
        let raw = &padded[s..s + frame_size];
        energy.push(rms(raw));
        let mut buf: Vec<Complex32> = raw
            .iter()
            .zip(&window)
            .map(|(&v, &w)| Complex32::new(v * w, 0.0))
            .collect();
        forward.process(&mut buf);
        // Clamp: exact zeros would skew the profile.
        mags.push(
            buf[..bins]
                .iter()
                .map(|c| decibels(c.norm()).max(-140.0))
                .collect(),
        );
        spectra.push(buf);
    }

    // Noise profile from the quietest frames, among those wholly inside the
    // clip: the zero padding (or any digital silence) would put -200 dB
    // readings in the profile, blow up its σ and lift the threshold over the
    // voice. Recorded digital silence (a mic starting, a dropout) is excluded
    // the same way: it is not the room's noise.
    let mut inside: Vec<usize> = (0..starts.len())
        .filter(|&f| {
            starts[f] >= frame_size
                && starts[f] + frame_size <= frame_size + x.len()
                && energy[f] > SILENCE_RMS
        })
        .collect();
    if inside.is_empty() {
        // Nothing but silence: nothing to learn the noise from.
        return x.to_vec();
    }
    let quiet_count = (inside.len() / 5).max(1);
    inside.sort_by(|&a, &b| energy[a].total_cmp(&energy[b]));
    let quiet = &inside[..quiet_count];
    let threshold: Vec<f32> = (0..bins)
        .map(|k| {
            let n = quiet.len() as f32;
            let mean = quiet.iter().map(|&f| mags[f][k]).sum::<f32>() / n;
            let var = quiet
                .iter()
                .map(|&f| (mags[f][k] - mean).powi(2))
                .sum::<f32>()
                / n;
            mean + 1.5 * var.sqrt()
        })
        .collect();

    let floor_gain = 1.0 - reduction;
    let raw_mask: Vec<Vec<f32>> = mags
        .iter()
        .map(|m| {
            (0..bins)
                .map(|k| if m[k] > threshold[k] { 1.0 } else { floor_gain })
                .collect()
        })
        .collect();

    let mut out = vec![0.0f32; padded.len()];
    let mut weight = vec![0.0f32; padded.len()];
    let scale = 1.0 / frame_size as f32;
    for (f, &s) in starts.iter().enumerate() {
        let rows = &raw_mask[f.saturating_sub(1)..=(f + 1).min(raw_mask.len() - 1)];
        let mask: Vec<f32> = (0..bins)
            .map(|k| {
                let cols = k.saturating_sub(1)..=(k + 1).min(bins - 1);
                let sum: f32 = rows
                    .iter()
                    .map(|row| row[cols.clone()].iter().sum::<f32>())
                    .sum();
                sum / (rows.len() * cols.count()) as f32
            })
            .collect();
        let buf = &mut spectra[f];
        for k in 0..bins {
            buf[k] *= mask[k];
            // The mirrored bin keeps the spectrum conjugate-symmetric, so the
            // inverse is real.
            if k > 0 && k < frame_size - k {
                buf[frame_size - k] *= mask[k];
            }
        }
        inverse.process(buf);
        for i in 0..frame_size {
            out[s + i] += buf[i].re * scale * window[i];
            weight[s + i] += window[i] * window[i];
        }
    }
    (0..x.len())
        .map(|i| {
            let w = weight[i + frame_size];
            if w > 1e-6 {
                out[i + frame_size] / w
            } else {
                0.0
            }
        })
        .collect()
}

#[cfg(test)]
mod tests;
