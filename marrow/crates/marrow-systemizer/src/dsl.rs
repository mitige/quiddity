use serde::{Deserialize, Serialize};

/// Pure deterministic expression DSL compiled to `#![no_std]` Rust -> `wasm32-unknown-unknown`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UnOp {
    Neg,
    Abs,
    Square,
    Sign,
    IsEven,
    PopCount,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    DivSafe,
    ModSafe,
    Min,
    Max,
    BitAnd,
    BitOr,
    BitXor,
    Eq,
    Lt,
    Gt,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FoldOp {
    Sum,
    Max,
    Min,
    CountPositive,
    CountEven,
    XorAll,
    SumSquares,
    AlternatingSum,
    MaxAdjacentDiff,
    LongestNonDecreasing,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DslExpr {
    Const(i32),
    Arg(u8), // 0..4 for (a, b, c, d) or element x
    Unary(UnOp, Box<DslExpr>),
    Binary(BinOp, Box<DslExpr>, Box<DslExpr>),
    IfPos {
        cond: Box<DslExpr>,
        then_br: Box<DslExpr>,
        else_br: Box<DslExpr>,
    },
    /// Call a previously verified DreamCoder library helper (compositional skill reuse).
    CallHelper {
        name: String,
        args: Vec<DslExpr>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DslProgram {
    /// 4-argument scalar/struct-field function `solve(a, b, c, d) -> i32`.
    Scalar4 {
        helpers: Vec<(String, String)>, // (helper_name, rust_fn_body)
        body: DslExpr,
    },
    /// Slice function `solve_slice(ptr, len) -> i32` with optional map expression + fold.
    SliceMapFold {
        map_expr: DslExpr, // Arg(0) = element x, Arg(1) = index i, Arg(2) = len
        fold: FoldOp,
    },
    /// Full custom `#![no_std]` Rust body for algorithms, recursion, sorting, state machines, and repair.
    RawRustNoStd {
        export_sig: String,
        body_items: String,
    },
}

impl DslExpr {
    pub fn to_rust(&self, arg_names: &[&str]) -> String {
        match self {
            DslExpr::Const(v) => format!("({v}i32)"),
            DslExpr::Arg(i) => arg_names
                .get(*i as usize)
                .copied()
                .unwrap_or("0i32")
                .to_string(),
            DslExpr::Unary(op, x) => {
                let s = x.to_rust(arg_names);
                match op {
                    UnOp::Neg => format!("({s}).wrapping_neg()"),
                    UnOp::Abs => format!("({s}).wrapping_abs()"),
                    UnOp::Square => format!("{{ let __v = {s}; __v.wrapping_mul(__v) }}"),
                    UnOp::Sign => format!("({s}).signum()"),
                    UnOp::IsEven => format!("if ({s}) & 1 == 0 {{ 1 }} else {{ 0 }}"),
                    UnOp::PopCount => format!("(({s}) as u32).count_ones() as i32"),
                }
            }
            DslExpr::Binary(op, l, r) => {
                let ls = l.to_rust(arg_names);
                let rs = r.to_rust(arg_names);
                match op {
                    BinOp::Add => format!("({ls}).wrapping_add({rs})"),
                    BinOp::Sub => format!("({ls}).wrapping_sub({rs})"),
                    BinOp::Mul => format!("({ls}).wrapping_mul({rs})"),
                    BinOp::DivSafe => format!(
                        "{{ let __d = {rs}; if __d == 0 {{ 0 }} else {{ ({ls}).wrapping_div(__d) }} }}"
                    ),
                    BinOp::ModSafe => format!(
                        "{{ let __d = {rs}; if __d == 0 {{ 0 }} else {{ ({ls}).wrapping_rem(__d) }} }}"
                    ),
                    BinOp::Min => format!("({ls}).min({rs})"),
                    BinOp::Max => format!("({ls}).max({rs})"),
                    BinOp::BitAnd => format!("(({ls}) & ({rs}))"),
                    BinOp::BitOr => format!("(({ls}) | ({rs}))"),
                    BinOp::BitXor => format!("(({ls}) ^ ({rs}))"),
                    BinOp::Eq => format!("if ({ls}) == ({rs}) {{ 1 }} else {{ 0 }}"),
                    BinOp::Lt => format!("if ({ls}) < ({rs}) {{ 1 }} else {{ 0 }}"),
                    BinOp::Gt => format!("if ({ls}) > ({rs}) {{ 1 }} else {{ 0 }}"),
                }
            }
            DslExpr::IfPos {
                cond,
                then_br,
                else_br,
            } => {
                format!(
                    "if ({}) > 0 {{ {} }} else {{ {} }}",
                    cond.to_rust(arg_names),
                    then_br.to_rust(arg_names),
                    else_br.to_rust(arg_names)
                )
            }
            DslExpr::CallHelper { name, args } => {
                let a: Vec<String> = args.iter().map(|e| e.to_rust(arg_names)).collect();
                format!("{name}({})", a.join(", "))
            }
        }
    }
}

const NO_STD_PRELUDE: &str = r#"#![no_std]
#![allow(unused_variables, dead_code)]

#[panic_handler]
fn _panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}
"#;

/// Emit complete zero-import `#![no_std]` Rust source exporting `solve(a, b, c, d) -> i32`.
pub fn emit_rust_scalar4(expr: &DslExpr, helpers: &[(String, String)]) -> String {
    let mut src = String::from(NO_STD_PRELUDE);
    for (_name, fn_code) in helpers {
        src.push('\n');
        src.push_str(fn_code);
        src.push('\n');
    }
    let body = expr.to_rust(&["a", "b", "c", "d"]);
    src.push_str(&format!(
        "\n#[no_mangle]\npub extern \"C\" fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 {{\n    {body}\n}}\n"
    ));
    src
}

/// Emit complete zero-import `#![no_std]` Rust source exporting `solve_slice(ptr, len) -> i32`
/// and a static scratch buffer `alloc_buf() -> *mut i32` so host writes slice inputs with zero imports.
pub fn emit_rust_slice(map_expr: &DslExpr, fold: &FoldOp) -> String {
    let mapped = map_expr.to_rust(&["x", "i", "len_i"]);
    let loop_body = match fold {
        FoldOp::Sum => "acc = acc.wrapping_add(v);".to_string(),
        FoldOp::Max => "if i == 0 || v > acc { acc = v; }".to_string(),
        FoldOp::Min => "if i == 0 || v < acc { acc = v; }".to_string(),
        FoldOp::CountPositive => "if v > 0 { acc = acc.wrapping_add(1); }".to_string(),
        FoldOp::CountEven => "if (v & 1) == 0 { acc = acc.wrapping_add(1); }".to_string(),
        FoldOp::XorAll => "acc ^= v;".to_string(),
        FoldOp::SumSquares => "acc = acc.wrapping_add(v.wrapping_mul(v));".to_string(),
        FoldOp::AlternatingSum => "if (i & 1) == 0 { acc = acc.wrapping_add(v); } else { acc = acc.wrapping_sub(v); }".to_string(),
        FoldOp::MaxAdjacentDiff => "if i > 0 { let d = (v.wrapping_sub(prev)).wrapping_abs(); if d > acc { acc = d; } } prev = v;".to_string(),
        FoldOp::LongestNonDecreasing => "if i == 0 || v >= prev { run = run.wrapping_add(1); } else { run = 1; } if run > acc { acc = run; } prev = v;".to_string(),
    };

    format!(
        r#"{NO_STD_PRELUDE}
static mut INPUT_BUF: [i32; 4096] = [0; 4096];

#[no_mangle]
pub extern "C" fn input_ptr() -> *mut i32 {{
    core::ptr::addr_of_mut!(INPUT_BUF) as *mut i32
}}

#[no_mangle]
pub extern "C" fn solve_slice(len: i32) -> i32 {{
    let n = if len < 0 {{ 0usize }} else if len > 4096 {{ 4096usize }} else {{ len as usize }};
    let len_i = n as i32;
    if n == 0 {{ return 0; }}
    let mut acc: i32 = 0;
    let mut prev: i32 = 0;
    let mut run: i32 = 0;
    let mut idx = 0usize;
    while idx < n {{
        let x = unsafe {{ (*core::ptr::addr_of!(INPUT_BUF))[idx] }};
        let i = idx as i32;
        let v = {mapped};
        {loop_body}
        idx += 1;
    }}
    acc
}}
"#
    )
}

/// Wrap raw `#![no_std]` Rust algorithm items with the standard static input/output buffer ABI.
pub fn wrap_raw_rust_no_std(body_items: &str) -> String {
    format!(
        r#"{NO_STD_PRELUDE}
static mut INPUT_BUF: [i32; 4096] = [0; 4096];
static mut OUTPUT_BUF: [i32; 4096] = [0; 4096];

#[no_mangle]
pub extern "C" fn input_ptr() -> *mut i32 {{
    core::ptr::addr_of_mut!(INPUT_BUF) as *mut i32
}}

#[no_mangle]
pub extern "C" fn output_ptr() -> *mut i32 {{
    core::ptr::addr_of_mut!(OUTPUT_BUF) as *mut i32
}}

{body_items}
"#
    )
}
