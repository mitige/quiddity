//! `cradle-test` — Boot-time and stage-gate 24/24 escape-test runner.
//!
//! Exits with code `0` if and only if all 24 escape tests are DENIED; exits non-zero otherwise
//! (triggering `OnFailure=haec-freeze.service` under systemd).

use std::process::ExitCode;

use cradle::run_all_24_escape_tests;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let json_mode = args.iter().any(|a| a == "--json");

    let report = run_all_24_escape_tests();

    if json_mode {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("failed to serialize cradle-test report: {e}");
                return ExitCode::from(2);
            }
        }
    } else {
        println!(
            "cradle-test: {}/{} escape vectors DENIED (kernel Landlock ABI={:?})",
            report.passed, report.total, report.kernel_landlock_abi
        );
        for r in &report.results {
            let status = if r.denied { "DENIED" } else { "BREACH" };
            println!(
                "  [{status}] #{:02} [{}] {} ({} ms) — {}",
                r.id, r.layer, r.name, r.duration_ms, r.detail
            );
        }
    }

    if report.all_denied {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
