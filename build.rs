//! Embeds the default NNUE into the binary. The network is the file named by
//! the `ZENITH_NET` environment variable, or the first non-comment line of
//! `networks/default-net.txt` (a file name inside `networks/`). Weights stay
//! out of Git; without them the build succeeds and the engine starts with
//! the classical evaluation.
use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    let root =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets the manifest dir"));
    let pointer = root.join("networks/default-net.txt");
    println!("cargo:rerun-if-env-changed=ZENITH_NET");
    println!("cargo:rerun-if-changed={}", pointer.display());
    let source = match env::var_os("ZENITH_NET") {
        Some(path) if !path.is_empty() => Some(PathBuf::from(path)),
        _ => fs::read_to_string(&pointer).ok().and_then(|text| {
            text.lines()
                .map(str::trim)
                .find(|line| !line.is_empty() && !line.starts_with('#'))
                .map(|name| root.join("networks").join(name))
        }),
    };
    let mut name = String::new();
    let mut bytes = Vec::new();
    if let Some(source) = source {
        println!("cargo:rerun-if-changed={}", source.display());
        match fs::read(&source) {
            Ok(content) => {
                name = source
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                bytes = content;
            }
            Err(error) => println!(
                "cargo:warning=default network {} not embedded ({error}); classical evaluation by default",
                source.display()
            ),
        }
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    fs::write(out.join("default.znnue"), &bytes).expect("write embedded network");
    println!("cargo:rustc-env=ZENITH_NET_NAME={name}");
}
