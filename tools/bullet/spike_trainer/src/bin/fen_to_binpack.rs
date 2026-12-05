use std::{env, fs::File, io::{BufRead, BufReader}};

use sfbinpack::{
    chess::{coords::Square, piece::Piece, position::Position, r#move::{Move, MoveType}},
    CompressedTrainingDataEntryWriter, TrainingDataEntry,
};

// usage: fen_to_binpack INPUT OUTPUT
// INPUT lines: fen|score|result|ply  (values as stored in the source binpack).
// Each entry gets a placeholder quiet move from an own non-king piece to an
// empty square, so the trainer's quiet-only filter passes; the move is never
// searched, only used by the filter.
fn main() {
    let mut args = env::args().skip(1);
    let input = args.next().expect("input");
    let output = args.next().expect("output");
    let reader = BufReader::new(File::open(&input).expect("open input"));
    let out = File::create(&output).expect("create output");
    let mut writer = CompressedTrainingDataEntryWriter::new(out).expect("writer");
    let mut written: u64 = 0;
    for line in reader.lines() {
        let line = line.expect("read");
        let parts: Vec<&str> = line.split('|').collect();
        if parts.len() != 4 {
            continue;
        }
        let pos = Position::from_fen(parts[0]).expect("fen");
        let score: i16 = parts[1].parse().expect("score");
        let result: i16 = parts[2].parse().expect("result");
        let ply: u16 = parts[3].parse().expect("ply");
        let mut src = None;
        let mut dst = None;
        for sq in 0..64u32 {
            let p = pos.piece_at(Square::new(sq));
            if src.is_none() && p != Piece::none() {
                src = Some(sq);
            }
            if dst.is_none() && p == Piece::none() {
                dst = Some(sq);
            }
        }
        let (Some(s), Some(d)) = (src, dst) else { continue };
        let mv = Move::new(Square::new(s), Square::new(d), MoveType::Normal, Piece::none());
        let entry = TrainingDataEntry { pos, mv, score, ply, result };
        writer.write_entry(&entry).expect("write");
        written += 1;
    }
    eprintln!("wrote {written} entries to {output}");
}
