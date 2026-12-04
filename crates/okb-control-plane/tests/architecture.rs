//! Keeps the dependency rule from `src/lib.rs`: use cases know neither HTTP
//! nor SQL, and the control plane depends on the adapter ports, never on the
//! adapters.

use std::path::{Path, PathBuf};

const ROOT: &str = env!("CARGO_MANIFEST_DIR");

/// Words that give away a layer, matched in `use` and code alike.
const HTTP: [&str; 4] = ["axum", "utoipa", "StatusCode", "crate::http"];
const SQL: [&str; 3] = ["sqlx", "PgPool", "postgres::"];
/// HTTP handlers go through the use cases, never straight to storage.
const STORAGE: [&str; 2] = ["Repository", "AppDb"];

fn rust_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).expect("read src") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            files.extend(rust_files(&path));
        } else if path.extension().is_some_and(|e| e == "rs") {
            files.push(path);
        }
    }
    files
}

/// The layer a file belongs to, by name.
fn layer(path: &Path) -> &'static str {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    let parent = path
        .parent()
        .and_then(Path::file_name)
        .and_then(|n| n.to_str());
    match (name, parent) {
        ("service.rs" | "clock.rs", _) => "core",
        ("postgres.rs", _) => "postgres",
        ("http.rs", _) | (_, Some("http")) => "http",
        _ => "wiring",
    }
}

#[test]
fn nothing_reads_the_config_file() {
    // okb-server turns the config into a catalog and adapters; the control
    // plane never sees the file's shape.
    for path in rust_files(&Path::new(ROOT).join("src")) {
        let source = std::fs::read_to_string(&path).expect("read file");
        let file = path.strip_prefix(ROOT).unwrap_or(&path).display();
        assert!(!source.contains("config::"), "{file} reads the config");
    }
}

#[test]
fn layers_only_use_what_they_may() {
    let mut broken = Vec::new();
    for path in rust_files(&Path::new(ROOT).join("src")) {
        let source = std::fs::read_to_string(&path).expect("read file");
        // Fakes in unit tests are free to use anything.
        let code = source.split("#[cfg(test)]").next().unwrap_or_default();
        let forbidden: Vec<&str> = match layer(&path) {
            "core" => HTTP.iter().chain(&SQL).copied().collect(),
            "postgres" => HTTP.to_vec(),
            "http" => SQL.iter().chain(&STORAGE).copied().collect(),
            _ => Vec::new(),
        };
        for word in forbidden {
            if code.contains(word) {
                let file = path.strip_prefix(ROOT).unwrap_or(&path).display();
                broken.push(format!("{file} ({}) uses {word}", layer(&path)));
            }
        }
    }
    assert!(
        broken.is_empty(),
        "layer rule broken:\n{}",
        broken.join("\n")
    );
}

fn dependencies(crate_dir: &str) -> Vec<String> {
    let manifest = Path::new(ROOT)
        .join("..")
        .join(crate_dir)
        .join("Cargo.toml");
    let text = std::fs::read_to_string(&manifest).expect("read Cargo.toml");
    let value: toml::Table = text.parse().expect("parse Cargo.toml");
    value
        .get("dependencies")
        .and_then(toml::Value::as_table)
        .map(|deps| deps.keys().cloned().collect())
        .unwrap_or_default()
}

#[test]
fn crates_depend_inwards() {
    let rules: [(&str, &[&str]); 2] = [
        // The domain and the ports: no I/O at all.
        (
            "okb-core",
            &["axum", "sqlx", "reqwest", "tokio", "utoipa", "okb-"],
        ),
        // The control plane gets adapters handed in by okb-server.
        (
            "okb-control-plane",
            &[
                "okb-providers",
                "okb-vector-pgvector",
                "okb-server",
                "reqwest",
            ],
        ),
    ];
    for (krate, forbidden) in rules {
        for dep in dependencies(krate) {
            assert!(
                !forbidden.iter().any(|f| dep.starts_with(f)),
                "{krate} must not depend on {dep}"
            );
        }
    }
}
