//! Flag parsing shared by the binaries (`build-index`, `load`, `bench`):
//! `--name value` pairs and bare `--switch`es. Not on the query path.

use std::collections::HashMap;

/// Prints `{prog}: {msg}` and a usage pointer to stderr, then exits with status 2.
pub fn die(prog: &str, usage: &str, msg: &str) -> ! {
    eprintln!("{prog}: {msg}\n({usage})");
    std::process::exit(2);
}

/// Parsed flags. Every error goes through [`Args::die`], so it names the
/// program and where its usage is documented.
pub struct Args {
    map: HashMap<String, String>,
    prog: String,
    usage: String,
}

impl Args {
    /// Parses `args` (program name excluded). A name in `switches` takes no
    /// value and reads as present; every other `--name` takes the next
    /// argument. A repeated flag keeps its last value.
    pub fn parse(prog: impl Into<String>, usage: impl Into<String>, args: impl IntoIterator<Item = String>, switches: &[&str]) -> Self {
        let mut out = Self { map: HashMap::new(), prog: prog.into(), usage: usage.into() };
        let mut it = args.into_iter();
        while let Some(a) = it.next() {
            let Some(name) = a.strip_prefix("--") else { out.die(&format!("unexpected argument '{a}'")) };
            let value = if switches.contains(&name) {
                "true".to_string()
            } else {
                it.next().unwrap_or_else(|| out.die(&format!("--{name} needs a value")))
            };
            out.map.insert(name.to_string(), value);
        }
        out
    }

    /// Exits with `msg` (see [`die`]).
    pub fn die(&self, msg: &str) -> ! {
        die(&self.prog, &self.usage, msg)
    }

    /// Whether `--k` was given.
    pub fn has(&self, k: &str) -> bool {
        self.map.contains_key(k)
    }

    /// The raw value of `--k`.
    pub fn str(&self, k: &str) -> Option<&str> {
        self.map.get(k).map(String::as_str)
    }

    /// The value of `--k`, which must be present.
    pub fn need(&self, k: &str) -> &str {
        self.str(k).unwrap_or_else(|| self.die(&format!("--{k} is required")))
    }

    /// The value of `--k` parsed as `T`; exits if it does not parse.
    pub fn get<T: std::str::FromStr>(&self, k: &str) -> Option<T> {
        self.str(k).map(|s| s.parse().unwrap_or_else(|_| self.die(&format!("--{k}: cannot parse '{s}'"))))
    }

    /// [`Args::get`] with a default.
    pub fn or<T: std::str::FromStr>(&self, k: &str, default: T) -> T {
        self.get(k).unwrap_or(default)
    }

    /// A comma-separated list of integers, or `default` when `--k` is absent.
    pub fn list(&self, k: &str, default: &[usize]) -> Vec<usize> {
        match self.str(k) {
            None => default.to_vec(),
            Some(s) => s
                .split(',')
                .map(|x| x.trim().parse().unwrap_or_else(|_| self.die(&format!("--{k}: '{x}' is not an integer"))))
                .collect(),
        }
    }
}
