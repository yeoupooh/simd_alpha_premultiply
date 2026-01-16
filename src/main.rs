use std::hint::black_box;
use std::time::Instant;

const PIXELS: usize = 8_000_000;
const ITERS: usize = 200;

fn premultiply_sisd(input: &[u8], output: &mut [u8]) {
    // Loop-carried dependency prevents SIMD
    let mut prev_alpha = 0u16;

    for i in (0..input.len()).step_by(4) {
        let r = input[i] as u16;
        let g = input[i + 1] as u16;
        let b = input[i + 2] as u16;
        let a = input[i + 3] as u16 + prev_alpha;

        prev_alpha = a;

        output[i] = ((r * a) / 255) as u8;
        output[i + 1] = ((g * a) / 255) as u8;
        output[i + 2] = ((b * a) / 255) as u8;
        output[i + 3] = (a.min(255)) as u8;
    }
}

fn premultiply_simd(input: &[u8], output: &mut [u8]) {
    // Flat, dependency-free loop → auto-vectorizes
    for i in (0..input.len()).step_by(4) {
        let r = input[i] as u16;
        let g = input[i + 1] as u16;
        let b = input[i + 2] as u16;
        let a = input[i + 3] as u16;

        output[i] = ((r * a) / 255) as u8;
        output[i + 1] = ((g * a) / 255) as u8;
        output[i + 2] = ((b * a) / 255) as u8;
        output[i + 3] = a as u8;
    }
}

fn checksum(buf: &[u8]) -> u64 {
    buf.iter().map(|&v| v as u64).sum()
}

fn main() {
    let mut input = vec![0u8; PIXELS * 4];
    let mut out_sisd = vec![0u8; PIXELS * 4];
    let mut out_simd = vec![0u8; PIXELS * 4];

    // Initialize input
    for i in (0..input.len()).step_by(4) {
        input[i] = 120;
        input[i + 1] = 200;
        input[i + 2] = 80;
        input[i + 3] = (i % 256) as u8;
    }

    // Warm-up (important on Apple Silicon)
    premultiply_sisd(&input, &mut out_sisd);
    premultiply_simd(&input, &mut out_simd);

    // --- SISD benchmark ---
    let t1 = Instant::now();
    for _ in 0..ITERS {
        premultiply_sisd(black_box(&input), black_box(&mut out_sisd));
    }
    let d1 = t1.elapsed();
    let sum1 = checksum(&out_sisd);

    // --- SIMD benchmark ---
    let t2 = Instant::now();
    for _ in 0..ITERS {
        premultiply_simd(black_box(&input), black_box(&mut out_simd));
    }
    let d2 = t2.elapsed();
    let sum2 = checksum(&out_simd);

    assert_ne!(sum1, 0);
    assert_eq!(sum2 != 0, true);

    println!("SISD  : {:?}", d1);
    println!("SIMD  : {:?}", d2);
    println!("Speedup: {:.2}x", d1.as_secs_f64() / d2.as_secs_f64());
}
