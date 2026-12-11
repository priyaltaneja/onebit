//! Exact ground truth: top-K neighbours of every query by inner product.
//!
//!   cargo run --release --bin gt -- data/dbpedia100k/base.fvecs data/dbpedia100k/queries.fvecs \
//!       data/dbpedia100k/gt100.ivecs [K=100] [DIMS]
//!
//! If DIMS is given, both base and queries are Matryoshka-truncated to DIMS and
//! re-normalised first, so you can ask "what are the true neighbours in 256-d?"

use onebit::{flat, io};
use std::time::Instant;

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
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
