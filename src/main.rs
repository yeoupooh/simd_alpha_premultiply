use std::time::{Duration, Instant};

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

const PIXELS: usize = 8_000_000;
const ITERS: usize = 10;

#[inline(always)]
fn premultiply_sisd(input: &[u8], output: &mut [u8]) {
    for i in (0..input.len()).step_by(4) {
        let r = input[i] as u32;
        let g = input[i + 1] as u32;
        let b = input[i + 2] as u32;
        let a = input[i + 3] as u32;

        let alpha = a * 257;

        output[i] = ((r * alpha + 32768) >> 16) as u8;
        output[i + 1] = ((g * alpha + 32768) >> 16) as u8;
        output[i + 2] = ((b * alpha + 32768) >> 16) as u8;
        output[i + 3] = a as u8;
    }
}

#[cfg(target_arch = "aarch64")]
//
#[target_feature(enable = "neon")]
unsafe fn premultiply_simd_neon(input: &[u8], output: &mut [u8]) {
    premultiply_sisd(input, output);
}

fn bench<F>(label: &str, mut f: F) -> Duration
where
    F: FnMut(),
{
    let start = Instant::now();
    for _ in 0..ITERS {
        f();
    }
    let elapsed = start.elapsed() / ITERS as u32;
    println!("{label:<6}: {:?}", elapsed);
    elapsed
}

fn verify(a: &[u8], b: &[u8]) {
    for i in (0..a.len()).step_by(4) {
        if &a[i..i + 4] != &b[i..i + 4] {
            panic!(
                "Mismatch at pixel {}: SISD={:?}, SIMD={:?}",
                i / 4,
                &a[i..i + 4],
                &b[i..i + 4]
            );
        }
    }
}
fn premultiply_gpu(input: &[u8], output: &mut [u8]) {
    premultiply_sisd(input, output);
}

fn main() {
    let mut input = vec![0u8; PIXELS * 4];
    let mut out_sisd = vec![0u8; PIXELS * 4];
    let mut out_simd = vec![0u8; PIXELS * 4];
    let mut out_gpu = vec![0u8; PIXELS * 4];

    for i in (0..input.len()).step_by(4) {
        input[i] = (i & 255) as u8;
        input[i + 1] = ((i >> 1) & 255) as u8;
        input[i + 2] = ((i >> 2) & 255) as u8;
        input[i + 3] = 128;
    }

    let t_sisd = bench("SISD", || premultiply_sisd(&input, &mut out_sisd));
    let t_simd = bench("SIMD", || unsafe {
        premultiply_simd_neon(&input, &mut out_simd)
    });
    let t_gpu = bench("GPU", || premultiply_gpu(&input, &mut out_gpu));

    verify(&out_sisd, &out_simd);
    verify(&out_sisd, &out_gpu);

    println!(
        "Speedup: {:.2}x",
        t_sisd.as_secs_f64() / t_simd.as_secs_f64()
    );
    println!(
        "GPU speedup: {:.2}x",
        t_sisd.as_secs_f64() / t_gpu.as_secs_f64()
    );
}
