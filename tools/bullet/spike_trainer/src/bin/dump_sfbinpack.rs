use std::{
    env,
    io::Write,
    process,
    sync::atomic::{AtomicU64, Ordering},
};

use bullet_lib::value::loader::{DataLoader, SfBinpackLoader, sfbinpack::TrainingDataEntry};

static COUNT: AtomicU64 = AtomicU64::new(0);

fn main() {
    // usage: dump_sfbinpack PATH[;PATH...] --limit N
    // Prints "fen|score|result|ply" per entry (score and result are the
    // side-to-move values stored in the binpack).
    let mut args = env::args().skip(1);
    let data = args.next().expect("usage: dump_sfbinpack PATH[;PATH...] --limit N");
    let mut limit: u64 = u64::MAX;
    while let Some(a) = args.next() {
        if a == "--limit" {
            limit = args.next().expect("value").parse().expect("int");
        }
    }
    let paths: Vec<String> = data
        .split(';')
        .map(|p| p.trim().to_owned())
        .filter(|p| !p.is_empty())
        .collect();
    let refs: Vec<&str> = paths.iter().map(String::as_str).collect();
    let loader = SfBinpackLoader::new_concat_multiple(&refs, 1024, 4, move |entry: &TrainingDataEntry| {
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        if n >= limit {
            process::exit(0);
        }
        let fen = entry.pos.fen().unwrap_or_default();
        let line = format!("{}|{}|{}|{}\n", fen, entry.score, entry.result, entry.ply);
        let stdout = std::io::stdout();
        let mut lock = stdout.lock();
        let _ = lock.write_all(line.as_bytes());
        true
    });
    loader.map_chunks(0, |_chunk| true);
}
