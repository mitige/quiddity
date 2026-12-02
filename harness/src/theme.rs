//! Zero-chroma monochrome OKLab palette & typography tokens for `haec` harness.
//! Whisper-minimal DeepSeek-inspired layout: deep graphite canvas, crisp hairline rules,
//! generous negative space, and surgical tonal contrast.

use rune::color::{oklch, oklcha};
use rune::{Color, TextStyle};

#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub canvas: Color,
    pub sidebar: Color,
    pub surface: Color,
    pub surface_hover: Color,
    pub surface_active: Color,
    pub user_bubble: Color,
    pub code_bg: Color,
    pub code_head: Color,
    pub pill_off: Color,
    pub pill_on: Color,
    pub pill_on_border: Color,
    pub hairline: Color,
    pub border: Color,
    pub border_strong: Color,
    pub think_rail: Color,
    pub ink: Color,
    pub ink_mid: Color,
    pub ink_dim: Color,
    pub ink_faint: Color,
    pub btn_primary_bg: Color,
    pub btn_primary_fg: Color,
    pub btn_disabled_bg: Color,
    pub btn_disabled_fg: Color,
    pub dot_ready: Color,
    pub dot_busy: Color,
    pub dot_warn: Color,
}

pub fn palette() -> Palette {
    Palette {
        canvas: oklch(0.180, 0.0, 0.0),
        sidebar: oklch(0.152, 0.0, 0.0),
        surface: oklch(0.224, 0.0, 0.0),
        surface_hover: oklch(0.262, 0.0, 0.0),
        surface_active: oklch(0.295, 0.0, 0.0),
        user_bubble: oklch(0.250, 0.0, 0.0),
        code_bg: oklch(0.142, 0.0, 0.0),
        code_head: oklch(0.198, 0.0, 0.0),
        pill_off: oklch(0.224, 0.0, 0.0),
        pill_on: oklch(0.302, 0.0, 0.0),
        pill_on_border: oklcha(1.0, 0.0, 0.0, 0.36),
        hairline: oklcha(1.0, 0.0, 0.0, 0.08),
        border: oklcha(1.0, 0.0, 0.0, 0.135),
        border_strong: oklcha(1.0, 0.0, 0.0, 0.24),
        think_rail: oklcha(1.0, 0.0, 0.0, 0.22),
        ink: oklch(0.945, 0.0, 0.0),
        ink_mid: oklch(0.765, 0.0, 0.0),
        ink_dim: oklch(0.595, 0.0, 0.0),
        ink_faint: oklch(0.455, 0.0, 0.0),
        btn_primary_bg: oklch(0.945, 0.0, 0.0),
        btn_primary_fg: oklch(0.145, 0.0, 0.0),
        btn_disabled_bg: oklch(0.275, 0.0, 0.0),
        btn_disabled_fg: oklch(0.505, 0.0, 0.0),
        dot_ready: oklch(0.86, 0.0, 0.0),
        dot_busy: oklch(0.64, 0.0, 0.0),
        dot_warn: oklch(0.76, 0.0, 0.0),
    }
}

pub const FONT_HERO: TextStyle = TextStyle::new(28.0, 500.0).lh(34.0).tracking(-0.5);
pub const FONT_WORDMARK: TextStyle = TextStyle::new(15.0, 600.0).lh(20.0).tracking(-0.2);
pub const FONT_BODY: TextStyle = TextStyle::new(14.5, 400.0).lh(23.5);
pub const FONT_INPUT: TextStyle = TextStyle::new(14.5, 400.0).lh(22.0);
pub const FONT_THINK: TextStyle = TextStyle::new(13.0, 400.0).lh(20.5);
pub const FONT_CODE: TextStyle = TextStyle::new(12.5, 400.0).mono().lh(19.0);
pub const FONT_LABEL: TextStyle = TextStyle::new(12.5, 500.0).lh(17.0);
pub const FONT_SMALL: TextStyle = TextStyle::new(12.0, 400.0).lh(16.5);
pub const FONT_MICRO: TextStyle = TextStyle::new(11.0, 500.0).lh(15.0);
pub const FONT_MONO_MICRO: TextStyle = TextStyle::new(11.0, 400.0).mono().lh(15.0);

pub const CONTENT_MAX_W: f32 = 740.0;
pub const SIDEBAR_W: f32 = 240.0;
