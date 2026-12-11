//! Export `data.parquet` conversations into a plain text file you can open in any editor.

use crate::shared::data::load_conversations;
use anyhow::{Context, Result};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Write every conversation to `out_path` in a readable layout.
pub fn dump_parquet_to_txt(data_path: impl AsRef<Path>, out_path: impl AsRef<Path>) -> Result<()> {
    let conversations = load_conversations(data_path.as_ref())?;
    let out_path = out_path.as_ref();

    let file = File::create(out_path)
        .with_context(|| format!("could not create {}", out_path.display()))?;
    let mut w = BufWriter::new(file);

    writeln!(
        w,
        "# gentleman dataset dump\n# source: {}\n# conversations: {}\n",
        data_path.as_ref().display(),
        conversations.len()
    )?;

    for (i, conv) in conversations.iter().enumerate() {
        writeln!(w, "========== conversation {} ==========", i + 1)?;
        for turn in &conv.messages {
            writeln!(w, "[{}]", turn.role)?;
            writeln!(w, "{}", turn.content.trim())?;
            writeln!(w)?;
        }
        writeln!(w)?;
    }

    w.flush()?;
    println!(
        "wrote {} conversations → {}",
        conversations.len(),
        out_path.display()
    );
    Ok(())
}