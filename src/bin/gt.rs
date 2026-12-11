//! Exact ground truth: top-K neighbours of every query by inner product.
//!
//!   cargo run --release --bin gt -- data/dbpedia100k/base.fvecs data/dbpedia100k/queries.fvecs \
//!       data/dbpedia100k/gt100.ivecs [K=100] [DIMS]
//!
//! If DIMS is given, both base and queries are Matryoshka-truncated to DIMS and
//! re-normalised first, so you can ask "what are the true neighbours in 256-d?"
//!
//! **f16 mode** (any argument starting with `--`): exact truth over an mmap'd
//! f16 file, streamed, without holding it as f32. For checking an index built
//! on a subset, or cross-checking `scripts/gt.py` on a sample of queries.
//!
//!   cargo run --release --bin gt -- --rows data/scratch/base256.sub2m.f16 --dim 256 \
//!       --queries data/msmarco/emb/queries/dev.256.f16 --nq 500 --k 100 \
//!       --out data/scratch/gt_sub2m_dev500.ivecs
//!
//!   --rows FILE.f16     [--meta META.json | --dim D]      [--limit N: first N rows only]
//!   --queries FILE.f16  [--queries-meta META.json | --qdim D]   [--nq N: first N queries only]
//!   --k K [100]   --out FILE.ivecs   (row i = ids of query i, best first)

use onebit::io::{F16Matrix, Rows};
use onebit::{flat, io};
use std::time::Instant;

/// Open an f16 file with its shape from an explicit sidecar, an explicit
/// dimension, or the `meta.json` next to it, in that order of preference.
fn open_f16(path: &str, meta: Option<&String>, dim: Option<&String>) -> std::io::Result<F16Matrix> {
    match (meta, dim) {
        (Some(meta), _) => F16Matrix::open_with_meta_file(path, meta),
        (None, Some(dim)) => F16Matrix::open(path, dim.parse().expect("dimension must be an integer")),
        (None, None) => F16Matrix::open_with_meta(path),
    }
}

fn f16_mode(args: &[String]) -> std::io::Result<()> {
    let mut flags = std::collections::HashMap::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let name = a.strip_prefix("--").unwrap_or_else(|| panic!("unexpected argument '{a}'"));
        flags.insert(name.to_string(), it.next().unwrap_or_else(|| panic!("--{name} needs a value")).clone());
    }
    let need = |k: &str| flags.get(k).unwrap_or_else(|| panic!("--{k} is required (see the header of src/bin/gt.rs)"));
    let k: usize = flags.get("k").map_or(100, |s| s.parse().expect("--k"));
    let mut rows = open_f16(need("rows"), flags.get("meta"), flags.get("dim"))?;
    if let Some(limit) = flags.get("limit") {
        rows = rows.head(limit.parse().expect("--limit"));
    }
    let mut queries = open_f16(need("queries"), flags.get("queries-meta"), flags.get("qdim"))?;
    if let Some(nq) = flags.get("nq") {
        queries = queries.head(nq.parse().expect("--nq"));
    }
    let queries = queries.to_matrix();
    eprintln!("rows {}x{} (f16, mapped), queries {}x{}, k={k}", rows.len(), rows.dim(), queries.len(), queries.dim);
    let t = Instant::now();
    let hits = flat::search_rows_batch(&rows, &queries, k);
    eprintln!("exact search: {:.2?} ({} threads)", t.elapsed(), rayon::current_num_threads());
    let ids: Vec<Vec<u32>> = hits.iter().map(|h| h.iter().map(|x| x.id).collect()).collect();
    io::write_ivecs(need("out"), &ids)?;
    eprintln!("wrote {}", need("out"));
    Ok(())
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().skip(1).any(|a| a.starts_with("--")) {
        return f16_mode(&args[1..]);
    }
    if args.len() < 4 {
        eprintln!("usage: gt <base.fvecs> <queries.fvecs> <out.ivecs> [K=100] [DIMS]");
        std::process::exit(2);
    }
    let k: usize = args.get(4).map(|s| s.parse().expect("K")).unwrap_or(100);
    let mut base = io::read_fvecs(&args[1])?;
    let mut queries = io::read_fvecs(&args[2])?;
    if let Some(d) = args.get(5) {
        let d: usize = d.parse().expect("DIMS");
        base = base.truncate_dims(d, true);
        queries = queries.truncate_dims(d, true);
    }
    eprintln!("base {}x{}, queries {}x{}, k={k}", base.len(), base.dim, queries.len(), queries.dim);

    let t = Instant::now();
    let hits = flat::search_batch(&base, &queries, k);
    eprintln!("exact search: {:.2?} ({} threads)", t.elapsed(), rayon::current_num_threads());

    let ids: Vec<Vec<u32>> = hits.iter().map(|h| h.iter().map(|x| x.id).collect()).collect();
    io::write_ivecs(&args[3], &ids)?;
    eprintln!("wrote {}", args[3]);
    Ok(())
}
