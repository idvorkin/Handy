//! The first five tests are Audio Debugger's (`AudioCoreTests.swift`, "MARK:
//! Processing"), moved from 48 kHz to 16 kHz with the same signals and
//! thresholds. The rest pin what Handy adds: the gain cap, silence and zero
//! padding left alone, and the streaming boost.

use super::*;

const R: usize = WHISPER_SAMPLE_RATE as usize;

fn sine(freq: f32, amplitude: f32, count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| amplitude * (2.0 * std::f32::consts::PI * freq * i as f32 / RATE).sin())
        .collect()
}

/// Deterministic white-ish noise (no RNG state to share between tests).
fn noise(count: usize, amplitude: f32, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..count)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            amplitude * ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0)
        })
        .collect()
}

fn db_rms(x: &[f32]) -> f32 {
    decibels(rms(x))
}

fn peak(x: &[f32]) -> f32 {
    x.iter().fold(0.0f32, |m, v| m.max(v.abs()))
}

/// Level of one frequency in `x`, in dB: a Hann-windowed single-bin DFT.
fn tone_db(x: &[f32], freq: f32) -> f32 {
    let w = hann_window(x.len());
    let (mut re, mut im) = (0.0f64, 0.0f64);
    for (i, (&v, &wi)) in x.iter().zip(&w).enumerate() {
        let ph = 2.0 * std::f64::consts::PI * freq as f64 * i as f64 / RATE as f64;
        re += (v * wi) as f64 * ph.cos();
        im -= (v * wi) as f64 * ph.sin();
    }
    decibels(((re * re + im * im).sqrt() / x.len() as f64) as f32)
}

fn boost(x: &[f32]) -> Vec<f32> {
    voice_boost(x, TARGET_DB)
}

fn clean(x: &[f32]) -> Vec<f32> {
    denoise(x, DENOISE_REDUCTION, DENOISE_FRAME)
}

// A voice-like signal (harmonics, on half the time) under hiss. Denoise and
// boost widen the gap between the voiced and silent halves.
#[test]
fn denoise_and_boost_raise_voice_over_hiss() {
    let n = 4 * R;
    let on: Vec<bool> = (0..n)
        .map(|i| (2.0 * std::f32::consts::PI * 0.5 * i as f32 / RATE).sin() > 0.0)
        .collect();
    let mut voice = vec![0.0f32; n];
    for k in 1..=7 {
        let h = sine(150.0 * k as f32, 0.003 / k as f32, n);
        for i in 0..n {
            if on[i] {
                voice[i] += h[i];
            }
        }
    }
    let x: Vec<f32> = voice
        .iter()
        .zip(noise(n, 0.0035, 1))
        .map(|(a, b)| a + b)
        .collect();
    let snr = |y: &[f32]| {
        let (mut v, mut nv, mut s, mut ns) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..n {
            let p = (y[i] * y[i]) as f64;
            if on[i] {
                v += p;
                nv += 1.0;
            } else {
                s += p;
                ns += 1.0;
            }
        }
        (10.0 * ((v / nv) / (s / ns)).log10()) as f32
    };
    // Audio Debugger compares against peak normalisation, a pure gain, which
    // leaves the SNR as it is.
    let plain = snr(&x);
    let cleaned = boost(&clean(&x));
    assert_eq!(cleaned.len(), x.len());
    // Audio Debugger asks for +15 dB from both at 48 kHz, where about 5 dB
    // of it is the 7.5 kHz low-pass cutting the hiss from 7.5 to 24 kHz
    // (69% of white noise's power). At 16 kHz only 7.5–8 kHz is left to cut,
    // so here the boost's job is only not to undo what denoise gained.
    let denoised = snr(&clean(&x));
    assert!(
        denoised > plain + 8.0,
        "denoise alone: {denoised} vs {plain}"
    );
    assert!(snr(&cleaned) > denoised - 1.5, "the boost keeps the gain");
    assert!(snr(&cleaned) > plain + 8.0);
    assert!(peak(&cleaned) <= 1.0);
}

#[test]
fn voice_boost_brings_quiet_speech_to_target() {
    let y = boost(&sine(300.0, 0.003, R));
    assert!((db_rms(&y[R / 2..]) - TARGET_DB).abs() < 1.5);
}

// One second of speech in twenty of hiss: the speech, not the hiss, is
// brought to the target.
#[test]
fn voice_boost_levels_brief_speech_not_the_background() {
    let mut x = noise(20 * R, 0.002, 1);
    let speech = sine(300.0, 0.02, R);
    for i in 0..R {
        x[5 * R + i] += speech[i];
    }
    let y = boost(&x);
    let speech_db = db_rms(&y[5 * R + R / 10..6 * R - R / 10]);
    let hiss_db = db_rms(&y[10 * R..]);
    assert!((speech_db - TARGET_DB).abs() < 2.0, "speech at {speech_db}");
    assert!(speech_db - hiss_db > 15.0);
}

// Recorded digital silence (a dropout) must not become the noise profile and
// let the hiss through.
#[test]
fn denoise_ignores_digital_silence_in_the_profile() {
    let mut x = noise(4 * R, 0.003, 1);
    x[..R].fill(0.0); // the first second is a dropout
    let y = clean(&x);
    assert!(db_rms(&y[2 * R..]) < db_rms(&x[2 * R..]) - 10.0);
}

#[test]
fn voice_boost_cuts_rumble() {
    let mix: Vec<f32> = sine(30.0, 0.1, R)
        .iter()
        .zip(sine(300.0, 0.1, R))
        .map(|(a, b)| a + b)
        .collect();
    let y = boost(&mix);
    let tail = &y[R * 5 / 6..];
    assert!(tone_db(tail, 300.0) - tone_db(tail, 30.0) > 20.0);
}

// The lead's targets for Handy.

#[test]
fn quiet_speech_tone_in_noise_comes_out_near_target() {
    // A speech-like tone (harmonics, syllable-rate on and off) at about
    // -45 dBFS over a -65 dBFS room.
    let n = 3 * R;
    let mut x = noise(n, 0.001, 7);
    for k in 1..=5 {
        let h = sine(180.0 * k as f32, 0.008 / k as f32, n);
        for i in 0..n {
            if (i / (R / 4)).is_multiple_of(2) {
                x[i] += h[i];
            }
        }
    }
    let y = boost(&x);
    let voiced: Vec<f32> = (0..n)
        .filter(|i| (i / (R / 4)).is_multiple_of(2) && i % (R / 4) > R / 20)
        .map(|i| y[i])
        .collect();
    let level = db_rms(&voiced);
    assert!((level - TARGET_DB).abs() < 2.0, "voiced at {level}");
}

#[test]
fn silence_stays_silence() {
    let zeros = vec![0.0f32; 2 * R];
    assert!(boost(&zeros).iter().all(|&v| v == 0.0));
    assert!(clean(&zeros).iter().all(|&v| v == 0.0));
    assert!(Preprocess {
        voice_boost: true,
        noise_reduction: true
    }
    .apply(zeros)
    .iter()
    .all(|&v| v == 0.0));
    assert!(boost(&[]).is_empty());
}

// A near-silent room (-70 dBFS, no voice) is raised by at most the cap, so
// it stays far under speech level.
#[test]
fn near_silence_is_not_lifted_to_speech_level() {
    let x = noise(2 * R, 0.0005, 3);
    let y = boost(&x);
    assert!(db_rms(&y) < db_rms(&x) + MAX_GAIN_DB + 1.0);
    assert!(db_rms(&y) < -28.0, "room lifted to {}", db_rms(&y));
}

// Handy pads clips under a second to 1.25 s with zeros. The padding must not
// count as the floor or the speech.
#[test]
fn zero_padding_does_not_skew_the_level() {
    let mut x = sine(300.0, 0.01, R * 4 / 10);
    x.resize(R * 5 / 4, 0.0);
    let y = boost(&x);
    let level = db_rms(&y[R / 10..R * 3 / 10]);
    assert!((level - TARGET_DB).abs() < 1.5, "speech at {level}");
    assert!(peak(&y[R * 6 / 10..]) < 1e-3, "padding stays near silent");
}

#[test]
fn no_sample_exceeds_full_scale() {
    // Full-scale speech, and an input that already clips past 1.0.
    let mut x = sine(250.0, 1.0, R);
    x.extend(sine(400.0, 3.0, R));
    x.extend(noise(R, 2.0, 5));
    let y = boost(&x);
    assert!(peak(&y) <= 1.0 / DRIVE + 1e-6, "peak {}", peak(&y));
    let y = Preprocess {
        voice_boost: true,
        noise_reduction: true,
    }
    .apply(x);
    assert!(peak(&y) <= 1.0);
}

#[test]
fn high_pass_removes_50_hz_hum() {
    let mix: Vec<f32> = sine(50.0, 0.05, 2 * R)
        .iter()
        .zip(sine(300.0, 0.05, 2 * R))
        .map(|(a, b)| a + b)
        .collect();
    let y = boost(&mix);
    let tail = &y[R..];
    let before = tone_db(&mix[R..], 300.0) - tone_db(&mix[R..], 50.0);
    let after = tone_db(tail, 300.0) - tone_db(tail, 50.0);
    assert!(before.abs() < 1.0);
    // A 4th-order Butterworth at 90 Hz is -20 dB at 50 Hz.
    assert!(after > 18.0, "hum only {after} dB under the tone");
}

/// Speech-like audio: harmonics of 180 Hz switched on and off at a syllable
/// rate (125 ms on, 125 ms off), at `amplitude`, over a room at `room`.
fn syllables(count: usize, amplitude: f32, room: f32) -> Vec<f32> {
    let mut x = noise(count, room, 11);
    for k in 1..=5 {
        let h = sine(180.0 * k as f32, amplitude / k as f32, count);
        for i in 0..count {
            if (i / (R / 8)).is_multiple_of(2) {
                x[i] += h[i];
            }
        }
    }
    x
}

fn stream(x: &[f32], piece: usize) -> Vec<f32> {
    let mut s = StreamingVoiceBoost::new(TARGET_DB);
    let mut y = x.to_vec();
    for chunk in y.chunks_mut(piece) {
        s.process(chunk);
    }
    y
}

fn voiced_db(y: &[f32], from: usize) -> f32 {
    let v: Vec<f32> = (from..y.len())
        .filter(|i| (i / (R / 8)).is_multiple_of(2) && i % (R / 8) > R / 50)
        .map(|i| y[i])
        .collect();
    db_rms(&v)
}

#[test]
fn streaming_boost_reaches_target_and_keeps_silence() {
    let y = stream(&syllables(3 * R, 0.01, 0.0005), 512);
    let level = voiced_db(&y, R);
    assert!((level - TARGET_DB).abs() < 2.0, "voiced at {level}");
    assert!(peak(&y) <= 1.0);

    let zeros = stream(&vec![0.0f32; R], 512);
    assert!(zeros.iter().all(|&v| v == 0.0));
}

// VAD hands the stream up to 450 ms of the room before each word. The room
// must go out as it came in, not lifted toward speech level.
#[test]
fn streaming_boost_leaves_the_pre_roll_alone() {
    let preroll = R * 45 / 100;
    let mut x = noise(preroll, 0.003, 4); // a -55 dBFS room
    x.extend(syllables(2 * R, 0.01, 0.003));
    let y = stream(&x, 512);
    let filtered = voice_boost_band_only(&x[..preroll]);
    assert!(
        db_rms(&y[..preroll]) < db_rms(&filtered) + 1.0,
        "pre-roll lifted from {} to {}",
        db_rms(&filtered),
        db_rms(&y[..preroll])
    );
    let level = voiced_db(&y[preroll..], R);
    assert!((level - TARGET_DB).abs() < 2.5, "voiced at {level}");
}

/// Only the band limit, for comparing levels before any gain.
fn voice_boost_band_only(x: &[f32]) -> Vec<f32> {
    let mut band = VoiceBand::new();
    x.iter().map(|&v| band.process(v)).collect()
}

// Brief speech in a long stream of hiss: the running estimate levels the
// speech, not the hiss, as the whole-clip boost does.
#[test]
fn streaming_boost_levels_speech_not_the_background() {
    let mut x = noise(10 * R, 0.002, 1);
    let speech = sine(300.0, 0.02, R);
    for i in 0..R {
        x[5 * R + i] += speech[i];
    }
    let mut s = StreamingVoiceBoost::new(TARGET_DB);
    for piece in x.chunks_mut(480) {
        s.process(piece);
    }
    let speech_db = db_rms(&x[5 * R + R / 10..6 * R - R / 10]);
    assert!((speech_db - TARGET_DB).abs() < 2.5, "speech at {speech_db}");
    assert!(peak(&x) <= 1.0);
}

#[test]
fn preprocess_off_is_identity() {
    let x = noise(R, 0.1, 9);
    assert_eq!(Preprocess::default().apply(x.clone()), x);
    assert!(Preprocess::default().is_noop());
}
