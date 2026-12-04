pub mod chat;
pub mod composer;

use rune::{El, Tx};

use crate::state::AppState;

/// Projection trait so the chat views can be hosted by either a standalone `AppState`
/// (headless goldens) or the unified `HarnessShell` (chat column in workspace 1's center).
pub trait ChatHost: 'static {
    fn app_mut(&mut self) -> &mut AppState;
}

impl ChatHost for AppState {
    fn app_mut(&mut self) -> &mut AppState {
        self
    }
}

pub fn action<S: ChatHost>(node: El, f: impl Fn(&mut AppState) + 'static) -> El {
    node.on_press(move |s: &mut S| f(s.app_mut()))
}

pub fn action_tx<S: ChatHost>(node: El, f: impl Fn(&mut AppState, &mut Tx) + 'static) -> El {
    node.on_press_tx(move |s: &mut S, tx: &mut Tx| f(s.app_mut(), tx))
}
