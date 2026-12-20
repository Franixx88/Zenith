//! A neural benchmark must exercise the search evaluator, not just load a file.
use std::process::Command;
use zenith::nnue::{Network, Parameters};

#[test]
fn neural_bench_uses_model_and_rejects_bad_input_before_search() {
    let unique = format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let path = std::env::temp_dir().join(format!("zenith bench model {unique}.znnue"));
    let mut parameters = Parameters::default();
    parameters.feature_bias.fill(128);
    Network::new(parameters).unwrap().save(&path).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_zenith"))
        .args(["bench", "1", "--eval-file"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("evaluation=nnue-v1 backend="));
    let evaluations: Vec<u64> = text
        .lines()
        .filter(|line| line.starts_with("nnue refreshes="))
        .map(|line| line.rsplit_once("evaluations=").unwrap().1.parse().unwrap())
        .collect();
    assert_eq!(evaluations.len(), zenith::bench::POSITIONS.len());
    assert!(evaluations.iter().all(|&count| count > 0));
    std::fs::write(&path, b"corrupt model").unwrap();
    let bad = Command::new(env!("CARGO_BIN_EXE_zenith"))
        .args(["bench", "1", "--eval-file"])
        .arg(&path)
        .output()
        .unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(!bad.status.success());
    assert!(bad.stdout.is_empty());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("NNUE"));
    let missing = Command::new(env!("CARGO_BIN_EXE_zenith"))
        .args(["bench", "--eval-file"])
        .output()
        .unwrap();
    assert!(!missing.status.success());
    assert!(missing.stdout.is_empty());
}

#[test]
fn bench_ends_with_the_tester_line_and_plays_the_startup_network() {
    let run = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_zenith"))
            .args(args)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        String::from_utf8(output.stdout).unwrap()
    };
    let default = run(&["bench", "2"]);
    let classical = run(&["bench", "2", "--eval-file", "<empty>"]);
    assert!(classical.contains("evaluation=classical"), "{classical}");
    let embedded = !zenith::nnue::EMBEDDED_NAME.is_empty();
    assert_eq!(default.contains("evaluation=nnue-"), embedded, "{default}");
    for text in [&default, &classical] {
        let total: u64 = text
            .lines()
            .find_map(|line| line.strip_prefix("total nodes="))
            .and_then(|rest| rest.split_whitespace().next())
            .unwrap()
            .parse()
            .unwrap();
        // OpenBench reads "<nodes> nodes <nps> nps" from the last line.
        let last: Vec<&str> = text.lines().last().unwrap().split(' ').collect();
        assert_eq!(last.len(), 4, "{last:?}");
        assert_eq!((last[1], last[3]), ("nodes", "nps"));
        assert_eq!(last[0].parse::<u64>().unwrap(), total);
        assert!(last[2].parse::<u64>().unwrap() > 0);
    }
}
