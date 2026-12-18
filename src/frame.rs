//! Plain RGB frames and the small amount of image maths the pipeline needs
//! (bilinear sampling, affine warps, brightness).

/// An 8-bit RGB image, rows top to bottom, no padding between rows.
#[derive(Clone)]
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl Rgb {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0; width * height * 3],
        }
    }

    pub fn from_raw(width: usize, height: usize, data: Vec<u8>) -> Self {
        assert_eq!(
            data.len(),
            width * height * 3,
            "RGB buffer has the wrong size"
        );
        Self {
            width,
            height,
            data,
        }
    }

    pub fn from_image(img: image::RgbImage) -> Self {
        let (w, h) = img.dimensions();
        Self::from_raw(w as usize, h as usize, img.into_raw())
    }

    pub fn to_image(&self) -> image::RgbImage {
        image::RgbImage::from_raw(self.width as u32, self.height as u32, self.data.clone())
            .expect("buffer size matches")
    }

    /// Bilinear sample at continuous pixel-index coordinates (pixel `i` is centred on `i`).
    /// Coordinates outside the image are clamped to the nearest edge pixel.
    #[inline]
    pub fn sample(&self, x: f32, y: f32) -> [f32; 3] {
        let w = self.width as isize;
        let h = self.height as isize;
        let xf = x.floor();
        let yf = y.floor();
        let fx = x - xf;
        let fy = y - yf;
        let x0 = (xf as isize).clamp(0, w - 1) as usize;
        let y0 = (yf as isize).clamp(0, h - 1) as usize;
        let x1 = (xf as isize + 1).clamp(0, w - 1) as usize;
        let y1 = (yf as isize + 1).clamp(0, h - 1) as usize;
        let px = |xx: usize, yy: usize, c: usize| self.data[(yy * self.width + xx) * 3 + c] as f32;
        let mut out = [0f32; 3];
        for (c, o) in out.iter_mut().enumerate() {
            let top = px(x0, y0, c) * (1.0 - fx) + px(x1, y0, c) * fx;
            let bot = px(x0, y1, c) * (1.0 - fx) + px(x1, y1, c) * fx;
            *o = top * (1.0 - fy) + bot * fy;
        }
        out
    }

    /// Mean luma (BT.601) over the whole image, 0 to 255.
    pub fn mean_luma(&self) -> f32 {
        if self.data.is_empty() {
            return 0.0;
        }
        let mut sum = 0f64;
        for p in self.data.chunks_exact(3) {
            sum += 0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64;
        }
        (sum / (self.width * self.height) as f64) as f32
    }

    /// Centre crop to `size` x `size`.
    pub fn center_crop(&self, size: usize) -> Rgb {
        assert!(self.width >= size && self.height >= size);
        let ox = (self.width - size) / 2;
        let oy = (self.height - size) / 2;
        let mut out = Rgb::new(size, size);
        for y in 0..size {
            let src = ((oy + y) * self.width + ox) * 3;
            let dst = y * size * 3;
            out.data[dst..dst + size * 3].copy_from_slice(&self.data[src..src + size * 3]);
        }
        out
    }
}

/// A 2D affine map `p -> A p + b`, used to go from output-crop pixels to source-frame pixels.
#[derive(Clone, Copy, Debug)]
pub struct Affine {
    pub a: [[f32; 2]; 2],
    pub b: [f32; 2],
}

impl Affine {
    #[inline]
    pub fn apply(&self, x: f32, y: f32) -> (f32, f32) {
        (
            self.a[0][0] * x + self.a[0][1] * y + self.b[0],
            self.a[1][0] * x + self.a[1][1] * y + self.b[1],
        )
    }

    /// Map an output pixel's *centre* (continuous coords) through the transform.
    /// `out_x`/`out_y` are continuous coordinates where pixel `i` spans `[i, i+1)`.
    /// Returns continuous source coordinates in the same convention.
    pub fn warp(&self, src: &Rgb, out_w: usize, out_h: usize) -> Rgb {
        let mut out = Rgb::new(out_w, out_h);
        for oy in 0..out_h {
            for ox in 0..out_w {
                let (sx, sy) = self.apply(ox as f32 + 0.5, oy as f32 + 0.5);
                // Convert continuous coords to pixel-index coords for sampling.
                let px = src.sample(sx - 0.5, sy - 0.5);
                let i = (oy * out_w + ox) * 3;
                for (o, v) in out.data[i..i + 3].iter_mut().zip(px) {
                    *o = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        out
    }
}

/// Square region of interest, rotated by `rotation` radians around its centre (source pixels).
#[derive(Clone, Copy, Debug)]
pub struct RotatedRect {
    pub cx: f32,
    pub cy: f32,
    pub size: f32,
    pub rotation: f32,
}

impl RotatedRect {
    /// Affine map from an `n` x `n` crop (continuous coords) to the source frame.
    pub fn crop_to_frame(&self, n: f32) -> Affine {
        let (s, c) = self.rotation.sin_cos();
        let k = self.size / n;
        // p_src = centre + R * (p_out/n - 0.5) * size
        let a = [[c * k, -s * k], [s * k, c * k]];
        let half = n * 0.5;
        let b = [
            self.cx - (a[0][0] * half + a[0][1] * half),
            self.cy - (a[1][0] * half + a[1][1] * half),
        ];
        Affine { a, b }
    }
}

pub fn normalize_angle(a: f32) -> f32 {
    let two_pi = std::f32::consts::TAU;
    a - two_pi * ((a + std::f32::consts::PI) / two_pi).floor()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_warp_is_lossless() {
        let mut img = Rgb::new(8, 6);
        for (i, v) in img.data.iter_mut().enumerate() {
            *v = (i * 7 % 251) as u8;
        }
        let id = Affine {
            a: [[1.0, 0.0], [0.0, 1.0]],
            b: [0.0, 0.0],
        };
        let out = id.warp(&img, 8, 6);
        assert_eq!(out.data, img.data);
    }

    #[test]
    fn rect_maps_centre_to_centre() {
        let r = RotatedRect {
            cx: 100.0,
            cy: 50.0,
            size: 40.0,
            rotation: 0.7,
        };
        let m = r.crop_to_frame(256.0);
        let (x, y) = m.apply(128.0, 128.0);
        assert!((x - 100.0).abs() < 1e-3 && (y - 50.0).abs() < 1e-3);
    }
}
