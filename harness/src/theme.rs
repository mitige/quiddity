//! Thin compatibility shim: the harness chat views are re-skinned with the unified
//! `quiddity_ui::tokens` (thrive-identical zero-chroma `OKLab` monochrome). The old
//! dark-only `oklch` palette is retired; `Palette` now maps onto `MonoTheme` so the chat
//! column shares the exact same tokens as the twelve floating panels.
//!
//! A few legacy slots/constants are kept for compatibility with the chat view API.
#![allow(dead_code)]

use quiddity_ui::tokens::MonoTheme;
use rune::{Color, TextStyle};

#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub canvas: Color,
    pub sidebar: Color,
    pub surface: Color,
    pub surface_alt: Color,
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
    pub ink_inverse: Color,
    pub btn_primary_bg: Color,
    pub btn_primary_fg: Color,
    pub btn_disabled_bg: Color,
    pub btn_disabled_fg: Color,
    pub dot_ready: Color,
    pub dot_busy: Color,
    pub dot_warn: Color,
}

impl Palette {
    /// Maps the unified monochrome tokens onto the chat view's palette slots.
    pub fn from_mono(t: MonoTheme) -> Self {
        Self {
            canvas: t.bg,
            sidebar: t.surface_alt,
            surface: t.surface_alt,
            surface_alt: t.surface_alt,
            surface_hover: t.surface_hover,
            surface_active: t.surface_active,
            user_bubble: t.surface_alt,
            code_bg: t.surface,
            code_head: t.surface_alt,
            pill_off: t.surface_alt,
            pill_on: t.fill_solid,
            pill_on_border: t.border_focus,
            hairline: t.border,
            border: t.border,
            border_strong: t.border_focus,
            think_rail: t.border,
            ink: t.ink,
            ink_mid: t.ink_secondary,
            ink_dim: t.ink_muted,
            ink_faint: t.ink_muted,
            ink_inverse: t.ink_inverse,
            btn_primary_bg: t.fill_solid,
            btn_primary_fg: t.ink_inverse,
            btn_disabled_bg: t.surface,
            btn_disabled_fg: t.ink_muted,
            dot_ready: t.ink,
            dot_busy: t.ink_secondary,
            dot_warn: t.border_focus,
        }
    }
}

pub fn palette() -> Palette {
    Palette::from_mono(MonoTheme::for_appearance(true))
}

// Typography: the unified thrive scale (chat shares the panel type scale).
pub const FONT_HERO: TextStyle = quiddity_ui::tokens::FONT_PANEL;
pub const FONT_WORDMARK: TextStyle = quiddity_ui::tokens::FONT_PANEL;
pub const FONT_BODY: TextStyle = quiddity_ui::tokens::FONT_BODY;
pub const FONT_INPUT: TextStyle = quiddity_ui::tokens::FONT_BODY;
pub const FONT_THINK: TextStyle = quiddity_ui::tokens::FONT_BODY;
pub const FONT_CODE: TextStyle = quiddity_ui::tokens::FONT_MONO;
pub const FONT_LABEL: TextStyle = quiddity_ui::tokens::FONT_LABEL;
pub const FONT_SMALL: TextStyle = quiddity_ui::tokens::FONT_BODY;
pub const FONT_MICRO: TextStyle = quiddity_ui::tokens::FONT_MICRO;
pub const FONT_MONO_MICRO: TextStyle = quiddity_ui::tokens::FONT_MONO;

pub const CONTENT_MAX_W: f32 = 600.0;
pub const SIDEBAR_W: f32 = 240.0;
