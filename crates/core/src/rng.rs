//! PCG-RXS-M-XS 32-bit generator, identical to the one in the GPU kernels so
//! CPU and GPU draw from the same family of streams.

#[derive(Debug, Clone, Copy)]
pub struct Pcg32(pub u32);

impl Pcg32 {
    pub fn new(seed: u64, stream: u64) -> Self {
        // SplitMix64 to spread (seed, stream) over the 32-bit state.
        let mut z = seed ^ stream.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        Pcg32(z as u32)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let old = self.0;
        self.0 = old.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let word = ((old >> ((old >> 28) + 4)) ^ old).wrapping_mul(277_803_737);
        (word >> 22) ^ word
    }

    /// Uniform in [0, 1) with 24 bits, matching the kernel's `rand01`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u32() >> 8) as f64 * (1.0 / 16_777_216.0)
    }
}
