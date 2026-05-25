//! Privacy Blur Flow-Like WASM node.
//!
//! Loads an image through a `FlowPath`, detects faces with an embedded
//! SeetaFace/rustface cascade model, blurs each detected region, and writes the
//! result to a target `FlowPath`.

use std::io::Cursor;

use flow_like_wasm_sdk::*;
use image::codecs::{jpeg::JpegEncoder, png::PngEncoder};
use image::imageops;
use image::{ColorType, GrayImage, ImageEncoder, RgbaImage};
use rustface::{Detector, FaceInfo, ImageData as FaceImageData};

const NODE_CATEGORY: &str = "Image/Privacy";
const FACE_MODEL_BYTES: &[u8] = include_bytes!("../models/seeta_fd_frontal_v1.0.bin");
const MIN_FACE_SIZE: u32 = 20;
const BALANCED_THRESHOLD: f64 = 2.0;
const AGGRESSIVE_THRESHOLD: f64 = 1.6;
const MAXIMUM_THRESHOLD: f64 = 0.8;
const WEAK_ACCEPT_THRESHOLD: f64 = 1.2;

#[register_node]
#[derive(Default)]
pub struct BlurFacesNode;

impl WasmNode for BlurFacesNode {
    fn get_node(&self) -> NodeDefinition {
        let mut node = NodeDefinition::new(
            "blur_faces",
            "Blur Faces",
            "Loads an image from FlowPath, blurs detected faces, and writes the result to a target FlowPath",
            NODE_CATEGORY,
        );

        node.add_input_pin("exec", "Exec", "Trigger pin", VariableType::Execution);
        node.add_input_pin(
            "image_path",
            "Image Path",
            "FlowPath for the source image",
            VariableType::Struct,
        )
        .set_schema::<FlowPath>()
        .set_enforce_schema(true);
        node.add_input_pin(
            "target_path",
            "Target Path",
            "FlowPath where the blurred image will be written",
            VariableType::Struct,
        )
        .set_schema::<FlowPath>()
        .set_enforce_schema(true);
        node.add_input_pin(
            "detection_mode",
            "Detection Mode",
            "Face detection recall/false-positive tradeoff",
            VariableType::String,
        )
        .set_default_value(json!("aggressive"))
        .set_valid_values(vec![
            "balanced".into(),
            "aggressive".into(),
            "maximum".into(),
        ]);

        node.add_output_pin(
            "exec_out",
            "Done",
            "Faces were processed",
            VariableType::Execution,
        );
        node.add_output_pin(
            "error_out",
            "Failed",
            "Image loading, detection, encoding, or writing failed",
            VariableType::Execution,
        );
        node.add_output_pin(
            "output_path",
            "Output Path",
            "FlowPath that received the blurred image",
            VariableType::Struct,
        )
        .set_schema::<FlowPath>()
        .set_enforce_schema(true);
        node.add_output_pin(
            "face_count",
            "Face Count",
            "Number of detected face regions that were blurred",
            VariableType::Integer,
        );
        node.add_output_pin(
            "succeeded",
            "Succeeded",
            "Whether the image was processed and written",
            VariableType::Boolean,
        );
        node.add_output_pin(
            "error_message",
            "Error Message",
            "Failure details when the Failed pin is activated",
            VariableType::String,
        );

        node.set_long_running(true);
        node.add_permission(NodePermission::StorageRead);
        node.add_permission(NodePermission::StorageWrite);
        node
    }

    fn run(&self, mut ctx: Context) -> ExecutionResult {
        let image_path: FlowPath = match ctx.require_input_as("image_path") {
            Ok(path) => path,
            Err(error) => return finish_error(ctx, None, error),
        };
        let target_path: FlowPath = match ctx.require_input_as("target_path") {
            Ok(path) => path,
            Err(error) => return finish_error(ctx, None, error),
        };
        let detection_mode = DetectionMode::from_input(ctx.get_string("detection_mode").as_deref());

        let bytes = match image_path.get(&ctx) {
            Some(bytes) => bytes,
            None => {
                return finish_error(
                    ctx,
                    Some(&target_path),
                    format!("Failed to read image from {}", image_path.path),
                )
            }
        };

        let decoded = match image::load_from_memory(&bytes) {
            Ok(image) => image,
            Err(error) => {
                return finish_error(
                    ctx,
                    Some(&target_path),
                    format!("Failed to decode image {}: {error}", image_path.path),
                )
            }
        };

        let gray = decoded.to_luma8();
        if gray.width() == 0 || gray.height() == 0 {
            return finish_error(ctx, Some(&target_path), "Decoded image has no pixels");
        }

        let mut detector = match create_detector(detection_mode) {
            Ok(detector) => detector,
            Err(error) => return finish_error(ctx, Some(&target_path), error),
        };

        let mut rgba = decoded.to_rgba8();
        let face_regions = detect_face_regions(&mut *detector, &gray, &rgba, detection_mode);
        let blurred_count = blur_regions(&mut rgba, &face_regions);

        let format = OutputFormat::from_path(&target_path);
        let output_bytes = match encode_image(&rgba, format) {
            Ok(bytes) => bytes,
            Err(error) => {
                return finish_error(
                    ctx,
                    Some(&target_path),
                    format!("Failed to encode output image: {error}"),
                )
            }
        };

        if !target_path.put(&ctx, &output_bytes) {
            return finish_error(
                ctx,
                Some(&target_path),
                format!("Failed to write blurred image to {}", target_path.path),
            );
        }

        ctx.set_output_json("output_path", &target_path);
        ctx.set_output("face_count", blurred_count as i64);
        ctx.set_output("succeeded", true);
        ctx.set_output("error_message", "");
        ctx.success()
    }
}

fn finish_error(
    mut ctx: Context,
    output_path: Option<&FlowPath>,
    error: impl Into<String>,
) -> ExecutionResult {
    let error = error.into();
    ctx.error(&error);
    if let Some(path) = output_path {
        ctx.set_output_json("output_path", path);
    }
    ctx.set_output("face_count", 0_i64);
    ctx.set_output("succeeded", false);
    ctx.set_output("error_message", error);
    ctx.activate_exec("error_out");
    ctx.finish()
}

fn create_detector(mode: DetectionMode) -> Result<Box<dyn Detector>, String> {
    let model = rustface::read_model(Cursor::new(FACE_MODEL_BYTES))
        .map_err(|error| format!("Failed to load embedded face detector model: {error}"))?;
    let mut detector = rustface::create_detector_with_model(model);
    detector.set_min_face_size(MIN_FACE_SIZE);
    detector.set_score_thresh(mode.score_threshold());
    detector.set_pyramid_scale_factor(0.8);
    detector.set_slide_window_step(4, 4);
    Ok(detector)
}

fn detect_face_regions(
    detector: &mut dyn Detector,
    gray: &GrayImage,
    image: &RgbaImage,
    mode: DetectionMode,
) -> Vec<FaceRegion> {
    detector.set_score_thresh(mode.score_threshold());
    let detection_image = DetectionImage::from_original(gray, mode.max_detection_side());

    let mut regions = Vec::new();
    collect_face_regions(
        detector,
        detection_image.gray(),
        detection_image.scale(),
        image,
        mode,
        &mut regions,
    );

    regions
}

fn collect_face_regions(
    detector: &mut dyn Detector,
    gray: &GrayImage,
    scale: f32,
    original_image: &RgbaImage,
    mode: DetectionMode,
    regions: &mut Vec<FaceRegion>,
) {
    let detection_image = FaceImageData::new(gray.as_raw(), gray.width(), gray.height());
    for face in detector.detect(&detection_image) {
        let Some(region) = FaceRegion::from_face(&face, scale) else {
            continue;
        };
        if mode.accepts_region(face.score(), &region, original_image) {
            push_merged_region(regions, region);
        }
    }
}

enum DetectionImage<'a> {
    Borrowed(&'a GrayImage),
    Owned { gray: GrayImage, scale: f32 },
}

impl<'a> DetectionImage<'a> {
    fn from_original(gray: &'a GrayImage, max_detection_side: u32) -> Self {
        let max_side = gray.width().max(gray.height());
        if max_side <= max_detection_side {
            return Self::Borrowed(gray);
        }

        let scale = max_detection_side as f32 / max_side as f32;
        let width = ((gray.width() as f32) * scale).round().max(1.0) as u32;
        let height = ((gray.height() as f32) * scale).round().max(1.0) as u32;
        Self::Owned {
            gray: imageops::resize(gray, width, height, imageops::FilterType::Triangle),
            scale,
        }
    }

    fn gray(&self) -> &GrayImage {
        match self {
            Self::Borrowed(gray) => gray,
            Self::Owned { gray, .. } => gray,
        }
    }

    fn scale(&self) -> f32 {
        match self {
            Self::Borrowed(_) => 1.0,
            Self::Owned { scale, .. } => *scale,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DetectionMode {
    Balanced,
    Aggressive,
    Maximum,
}

impl DetectionMode {
    fn from_input(input: Option<&str>) -> Self {
        match input
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "balanced" => Self::Balanced,
            "maximum" => Self::Maximum,
            _ => Self::Aggressive,
        }
    }

    fn score_threshold(self) -> f64 {
        match self {
            Self::Balanced => BALANCED_THRESHOLD,
            Self::Aggressive => AGGRESSIVE_THRESHOLD,
            Self::Maximum => MAXIMUM_THRESHOLD,
        }
    }

    fn max_detection_side(self) -> u32 {
        match self {
            Self::Balanced => 960,
            Self::Aggressive => 1280,
            Self::Maximum => 1280,
        }
    }

    fn accepts_region(self, score: f64, region: &FaceRegion, image: &RgbaImage) -> bool {
        if !matches!(self, Self::Maximum) || score >= WEAK_ACCEPT_THRESHOLD {
            return true;
        }

        let Some(region) = region.clamp_to_image(image.width(), image.height()) else {
            return false;
        };

        RegionMetrics::from_image(image, region).is_face_like()
    }
}

#[derive(Debug, Default)]
struct RegionMetrics {
    samples: u32,
    luma_variance: f32,
    edge_ratio: f32,
    warm_ratio: f32,
}

impl RegionMetrics {
    fn from_image(image: &RgbaImage, region: FaceRegion) -> Self {
        let step_x = (region.width / 28).max(1);
        let step_y = (region.height / 28).max(1);
        let mut samples = 0_u32;
        let mut warm_samples = 0_u32;
        let mut edge_samples = 0_u32;
        let mut sum = 0_f32;
        let mut sum_sq = 0_f32;

        let y_end = region.y.saturating_add(region.height).min(image.height());
        let x_end = region.x.saturating_add(region.width).min(image.width());

        let mut y = region.y;
        while y < y_end {
            let mut x = region.x;
            while x < x_end {
                let pixel = image.get_pixel(x, y).0;
                let pixel_luma = luma(pixel[0], pixel[1], pixel[2]);
                sum += pixel_luma;
                sum_sq += pixel_luma * pixel_luma;
                samples += 1;

                if is_warm_pixel(pixel[0], pixel[1], pixel[2]) {
                    warm_samples += 1;
                }

                if x > 0 && y > 0 && x + 1 < image.width() && y + 1 < image.height() {
                    let left = image.get_pixel(x - 1, y).0;
                    let right = image.get_pixel(x + 1, y).0;
                    let top = image.get_pixel(x, y - 1).0;
                    let bottom = image.get_pixel(x, y + 1).0;
                    let dx = (luma(left[0], left[1], left[2]) - luma(right[0], right[1], right[2]))
                        .abs();
                    let dy = (luma(top[0], top[1], top[2]) - luma(bottom[0], bottom[1], bottom[2]))
                        .abs();
                    if dx + dy > 42.0 {
                        edge_samples += 1;
                    }
                }

                x = x.saturating_add(step_x);
            }
            y = y.saturating_add(step_y);
        }

        if samples == 0 {
            return Self::default();
        }

        let mean = sum / samples as f32;
        Self {
            samples,
            luma_variance: (sum_sq / samples as f32 - mean * mean).max(0.0),
            edge_ratio: edge_samples as f32 / samples as f32,
            warm_ratio: warm_samples as f32 / samples as f32,
        }
    }

    fn is_face_like(&self) -> bool {
        self.samples >= 16
            && ((self.warm_ratio >= 0.10 && self.luma_variance >= 90.0)
                || (self.warm_ratio >= 0.04
                    && self.luma_variance >= 180.0
                    && self.edge_ratio >= 0.035)
                || (self.luma_variance >= 520.0 && self.edge_ratio >= 0.08))
    }
}

fn luma(r: u8, g: u8, b: u8) -> f32 {
    0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32
}

fn is_warm_pixel(r: u8, g: u8, b: u8) -> bool {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let chroma = max.saturating_sub(min);
    r >= 35 && g >= 25 && r >= b.saturating_add(6) && g >= b && chroma >= 10
}

fn push_merged_region(regions: &mut Vec<FaceRegion>, region: FaceRegion) {
    for existing in regions.iter_mut() {
        if existing.overlap_ratio(region) >= 0.35 || existing.coverage_ratio(region) >= 0.6 {
            *existing = existing.union(region);
            return;
        }
    }
    regions.push(region);
}

fn blur_regions(image: &mut RgbaImage, regions: &[FaceRegion]) -> usize {
    let mut blurred_count = 0;
    for region in regions {
        let Some(region) = region.clamp_to_image(image.width(), image.height()) else {
            continue;
        };
        blur_region(image, region);
        blurred_count += 1;
    }
    blurred_count
}

fn blur_region(image: &mut RgbaImage, region: FaceRegion) {
    let crop =
        imageops::crop_imm(&*image, region.x, region.y, region.width, region.height).to_image();
    let blurred = imageops::blur(&crop, region.sigma());
    imageops::replace(image, &blurred, i64::from(region.x), i64::from(region.y));
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FaceRegion {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

impl FaceRegion {
    fn from_face(face: &FaceInfo, scale: f32) -> Option<Self> {
        if scale <= 0.0 {
            return None;
        }

        let bbox = face.bbox();
        Self::from_bbox(
            (bbox.x() as f32 / scale).round() as i64,
            (bbox.y() as f32 / scale).round() as i64,
            ((bbox.width() as f32 / scale).round().max(1.0)) as u32,
            ((bbox.height() as f32 / scale).round().max(1.0)) as u32,
        )
    }

    fn from_bbox(x: i64, y: i64, width: u32, height: u32) -> Option<Self> {
        let width = i64::from(width);
        let height = i64::from(height);
        if width <= 0 || height <= 0 {
            return None;
        }

        let pad_x = ((width as f32) * 0.22).round() as i64;
        let pad_y = ((height as f32) * 0.30).round() as i64;

        let left = (x - pad_x).max(0);
        let top = (y - pad_y).max(0);
        let right = (x + width + pad_x).max(0);
        let bottom = (y + height + pad_y).max(0);

        if right <= left || bottom <= top {
            return None;
        }

        Some(Self {
            x: left as u32,
            y: top as u32,
            width: (right - left) as u32,
            height: (bottom - top) as u32,
        })
    }

    fn sigma(self) -> f32 {
        ((self.width.max(self.height) as f32) / 7.0).clamp(6.0, 35.0)
    }

    fn area(self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    fn intersection_area(self, other: Self) -> u64 {
        let left = self.x.max(other.x);
        let top = self.y.max(other.y);
        let right = (self.x + self.width).min(other.x + other.width);
        let bottom = (self.y + self.height).min(other.y + other.height);

        if right <= left || bottom <= top {
            return 0;
        }

        u64::from(right - left) * u64::from(bottom - top)
    }

    fn overlap_ratio(self, other: Self) -> f32 {
        let intersection = self.intersection_area(other);
        if intersection == 0 {
            return 0.0;
        }

        let union = self.area() + other.area() - intersection;
        intersection as f32 / union as f32
    }

    fn coverage_ratio(self, other: Self) -> f32 {
        let intersection = self.intersection_area(other);
        if intersection == 0 {
            return 0.0;
        }

        intersection as f32 / self.area().min(other.area()) as f32
    }

    fn union(self, other: Self) -> Self {
        let left = self.x.min(other.x);
        let top = self.y.min(other.y);
        let right = (self.x + self.width).max(other.x + other.width);
        let bottom = (self.y + self.height).max(other.y + other.height);

        Self {
            x: left,
            y: top,
            width: right - left,
            height: bottom - top,
        }
    }

    fn clamp_to_image(self, image_width: u32, image_height: u32) -> Option<Self> {
        if image_width == 0 || image_height == 0 {
            return None;
        }

        let left = self.x.min(image_width);
        let top = self.y.min(image_height);
        let right = self.x.saturating_add(self.width).min(image_width);
        let bottom = self.y.saturating_add(self.height).min(image_height);

        if right <= left || bottom <= top {
            return None;
        }

        Some(Self {
            x: left,
            y: top,
            width: right - left,
            height: bottom - top,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    Png,
    Jpeg,
}

impl OutputFormat {
    fn from_path(path: &FlowPath) -> Self {
        match path
            .extension()
            .map(|ext| ext.to_ascii_lowercase())
            .as_deref()
        {
            Some("jpg") | Some("jpeg") => Self::Jpeg,
            _ => Self::Png,
        }
    }
}

fn encode_image(image: &RgbaImage, format: OutputFormat) -> image::ImageResult<Vec<u8>> {
    let mut bytes = Vec::new();
    match format {
        OutputFormat::Png => {
            PngEncoder::new(&mut bytes).write_image(
                image.as_raw(),
                image.width(),
                image.height(),
                ColorType::Rgba8.into(),
            )?;
        }
        OutputFormat::Jpeg => {
            let rgb = image::DynamicImage::ImageRgba8(image.clone()).to_rgb8();
            JpegEncoder::new_with_quality(&mut bytes, 92).write_image(
                rgb.as_raw(),
                rgb.width(),
                rgb.height(),
                ColorType::Rgb8.into(),
            )?;
        }
    }
    Ok(bytes)
}

wasm_main!();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blur_faces_node_definition() {
        let node = BlurFacesNode.get_node();
        assert_eq!(node.name, "blur_faces");
        assert_eq!(node.category, NODE_CATEGORY);
        assert_eq!(node.long_running, Some(true));
        assert_eq!(node.pins.len(), 10);

        let source = node
            .pins
            .iter()
            .find(|pin| pin.name == "image_path")
            .unwrap();
        assert_eq!(source.data_type, VariableType::Struct);
        assert_eq!(source.enforce_schema, Some(true));
        assert!(source.schema.is_some());

        let target = node
            .pins
            .iter()
            .find(|pin| pin.name == "target_path")
            .unwrap();
        assert_eq!(target.data_type, VariableType::Struct);
        assert_eq!(target.enforce_schema, Some(true));
        assert!(target.schema.is_some());

        let output = node
            .pins
            .iter()
            .find(|pin| pin.name == "output_path")
            .unwrap();
        assert_eq!(output.data_type, VariableType::Struct);
        assert_eq!(output.enforce_schema, Some(true));
        assert!(output.schema.is_some());

        let mode = node
            .pins
            .iter()
            .find(|pin| pin.name == "detection_mode")
            .unwrap();
        assert_eq!(mode.data_type, VariableType::String);
        assert_eq!(mode.default_value, Some(json!("aggressive")));
        assert_eq!(mode.valid_values.as_ref().unwrap().len(), 3);
    }

    #[test]
    fn output_format_uses_target_extension() {
        let png = FlowPath::new("out/blurred.png".into(), "local".into(), None);
        assert_eq!(OutputFormat::from_path(&png), OutputFormat::Png);

        let jpg = FlowPath::new("out/blurred.JPG".into(), "local".into(), None);
        assert_eq!(OutputFormat::from_path(&jpg), OutputFormat::Jpeg);

        let unknown = FlowPath::new("out/blurred".into(), "local".into(), None);
        assert_eq!(OutputFormat::from_path(&unknown), OutputFormat::Png);
    }

    #[test]
    fn face_region_expands_and_scales_to_original_image() {
        let mut face = FaceInfo::new();
        face.bbox_mut().set_x(-5);
        face.bbox_mut().set_y(10);
        face.bbox_mut().set_width(40);
        face.bbox_mut().set_height(50);

        let region = FaceRegion::from_face(&face, 0.5).unwrap();
        assert_eq!(region.x, 0);
        assert!(region.y < 20);
        assert!(region.width > 80);
        assert!(region.height > 100);
    }

    #[test]
    fn face_region_rejects_invalid_scale() {
        let mut face = FaceInfo::new();
        face.bbox_mut().set_width(40);
        face.bbox_mut().set_height(50);
        assert_eq!(FaceRegion::from_face(&face, 0.0), None);
    }

    #[test]
    fn face_region_clamps_to_image_bounds() {
        let region = FaceRegion {
            x: 90,
            y: 80,
            width: 30,
            height: 50,
        }
        .clamp_to_image(100, 100)
        .unwrap();

        assert_eq!(region.x, 90);
        assert_eq!(region.y, 80);
        assert_eq!(region.width, 10);
        assert_eq!(region.height, 20);
    }

    #[test]
    fn merged_regions_collapse_overlapping_candidates() {
        let mut regions = Vec::new();
        push_merged_region(
            &mut regions,
            FaceRegion {
                x: 10,
                y: 10,
                width: 40,
                height: 40,
            },
        );
        push_merged_region(
            &mut regions,
            FaceRegion {
                x: 18,
                y: 18,
                width: 42,
                height: 42,
            },
        );

        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].x, 10);
        assert_eq!(regions[0].y, 10);
        assert_eq!(regions[0].width, 50);
        assert_eq!(regions[0].height, 50);
    }

    #[test]
    fn detection_mode_defaults_to_aggressive() {
        assert_eq!(DetectionMode::from_input(None), DetectionMode::Aggressive);
        assert_eq!(
            DetectionMode::from_input(Some("")),
            DetectionMode::Aggressive
        );
        assert_eq!(
            DetectionMode::from_input(Some("unknown")),
            DetectionMode::Aggressive
        );
    }

    #[test]
    fn detection_modes_change_scan_settings() {
        assert_eq!(
            DetectionMode::from_input(Some("balanced")),
            DetectionMode::Balanced
        );
        assert_eq!(
            DetectionMode::from_input(Some("Maximum")),
            DetectionMode::Maximum
        );
        assert!(
            DetectionMode::Maximum.score_threshold() < DetectionMode::Aggressive.score_threshold()
        );
        assert!(
            DetectionMode::Aggressive.score_threshold() < DetectionMode::Balanced.score_threshold()
        );
        assert_eq!(
            DetectionMode::Maximum.max_detection_side(),
            DetectionMode::Aggressive.max_detection_side()
        );
    }

    #[test]
    fn embedded_detector_model_loads() {
        let detector = create_detector(DetectionMode::Aggressive);
        assert!(detector.is_ok());
    }

    #[test]
    fn detection_modes_run_on_blank_image() {
        let image = GrayImage::from_pixel(160, 120, image::Luma([128]));
        let rgba = RgbaImage::from_pixel(160, 120, image::Rgba([128, 128, 128, 255]));
        for mode in [
            DetectionMode::Balanced,
            DetectionMode::Aggressive,
            DetectionMode::Maximum,
        ] {
            let mut detector = create_detector(mode).unwrap();
            let regions = detect_face_regions(&mut *detector, &image, &rgba, mode);
            assert!(regions.is_empty());
        }
    }

    #[test]
    fn maximum_filters_weak_flat_regions() {
        let image = RgbaImage::from_pixel(80, 80, image::Rgba([18, 24, 44, 255]));
        let region = FaceRegion {
            x: 8,
            y: 8,
            width: 48,
            height: 48,
        };
        assert!(!DetectionMode::Maximum.accepts_region(0.9, &region, &image));
        assert!(DetectionMode::Maximum.accepts_region(1.3, &region, &image));
    }

    #[test]
    fn maximum_keeps_weak_warm_textured_regions() {
        let mut image = RgbaImage::from_pixel(80, 80, image::Rgba([120, 75, 48, 255]));
        for y in 16..64 {
            for x in 16..64 {
                let delta = if (x + y) % 9 < 4 { 34 } else { 0 };
                image.put_pixel(
                    x,
                    y,
                    image::Rgba([
                        128_u8.saturating_add(delta),
                        82_u8.saturating_add(delta / 2),
                        48,
                        255,
                    ]),
                );
            }
        }

        let region = FaceRegion {
            x: 12,
            y: 12,
            width: 56,
            height: 56,
        };
        assert!(DetectionMode::Maximum.accepts_region(0.9, &region, &image));
    }

    #[test]
    fn detection_image_downscales_large_images() {
        let image = GrayImage::from_pixel(2000, 1000, image::Luma([128]));
        let detection =
            DetectionImage::from_original(&image, DetectionMode::Aggressive.max_detection_side());
        assert!(detection.scale() < 1.0);
        assert_eq!(
            detection.gray().width(),
            DetectionMode::Aggressive.max_detection_side()
        );
        assert_eq!(detection.gray().height(), 640);
    }

    #[test]
    fn png_encoding_produces_bytes() {
        let image = RgbaImage::from_pixel(2, 2, image::Rgba([255, 0, 0, 255]));
        let bytes = encode_image(&image, OutputFormat::Png).unwrap();
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    }
}
