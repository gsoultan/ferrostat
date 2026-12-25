//! Models of other formats as `.mim` files.

use super::{bad, file_error, written};
use crate::error::{Result, StatError};
use crate::map::Map;
use mim::import::{self, Format, HfFiles, LlamaOptions, Source, LLAMA_ARCHITECTURES};
use mim::Value;
use std::path::Path;

/// What [`import`](fn@import) writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImportOptions {
    /// The graph to write for a language model, so that a
    /// [`Model`](super::Model) can run it. Its `context` is the number of
    /// positions a session keeps keys and values for: 0 means as many as the
    /// model was trained with, which for some is gigabytes. `None` writes
    /// the weights alone. [`Pretrained`](crate::llm::Pretrained) builds its
    /// own graph and reads either, except that Phi 3's weights need it.
    pub graph: Option<LlamaOptions>,
    /// Writes a hash of every section, by which
    /// [`mim::File::verify_hashes`] finds damage.
    pub hashes: bool,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            graph: Some(LlamaOptions::default()),
            hashes: true,
        }
    }
}

/// Side files of a checkpoint, in the order of [`side_files`].
const SIDE: [&str; 7] = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "config_sentence_transformers.json",
    "1_Pooling/config.json",
];

fn side_files(all: &[Option<Vec<u8>>; 7]) -> HfFiles<'_> {
    let [config, tokenizer, tokenizer_config, generation_config, preprocessor, sentence_transformers, pooling] =
        all.each_ref().map(Option::as_deref);
    HfFiles {
        config,
        tokenizer,
        tokenizer_config,
        generation_config,
        preprocessor,
        sentence_transformers,
        pooling,
    }
}

/// Converts a model to the `.mim` file `to`: llama.cpp's GGUF, a safetensors
/// checkpoint, or ONNX. Weights are copied as they are, quantized ones too,
/// so nothing is rounded. Of ONNX, the operators of convolutional networks
/// are known; another one is an error. The file appears under its name when it is
/// complete.
///
/// `from` lists the parts of a checkpoint, or one file. The configuration
/// and tokenizer of a Hugging Face model are read from beside its
/// safetensors files.
///
/// The files are read into memory. To convert one larger than that, map it
/// and use [`import_maps`].
///
/// ```no_run
/// use ferrostat::llm::Pretrained;
/// use ferrostat::model::{import, ImportOptions};
///
/// # fn main() -> ferrostat::Result<()> {
/// let gguf = ["Llama-3.2-1B-Instruct-Q4_K_M.gguf"];
/// import(&gguf, "llama.mim", &ImportOptions::default())?;
/// let llm = Pretrained::open("llama.mim")?;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// [`StatError::InvalidParameter`] if a file cannot be read,
/// [`StatError::BadModel`] if one is damaged or holds what `.mim` files
/// cannot, such as a type of weights they do not define, and
/// [`StatError::Io`] if `to` cannot be written.
pub fn import<P: AsRef<Path>>(
    from: &[P],
    to: impl AsRef<Path>,
    options: &ImportOptions,
) -> Result<()> {
    let files = from.iter().map(Map::read).collect::<Result<Vec<_>>>()?;
    let mut side = [const { None }; 7];
    if let (Some(path), Some(first)) = (from.first(), files.first()) {
        if Format::detect(first.bytes()) == Some(Format::Safetensors) {
            let dir = path.as_ref().parent().unwrap_or(Path::new(""));
            for (to, name) in side.iter_mut().zip(SIDE) {
                *to = match std::fs::read(dir.join(name)) {
                    Ok(b) => Some(b),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                    Err(e) => return Err(StatError::Io(e.kind())),
                };
            }
        }
    }
    import_maps(&files, &side_files(&side), to, options)
}

/// [`import`](fn@import) of files in memory: of ones mapped with [`Map::open`], only
/// the pages at hand take memory. `side` are the other files of a Hugging
/// Face model, or none. A file that is neither GGUF nor safetensors is read
/// as ONNX.
///
/// # Errors
///
/// As [`import`](fn@import).
pub fn import_maps(
    files: &[Map],
    side: &HfFiles<'_>,
    to: impl AsRef<Path>,
    options: &ImportOptions,
) -> Result<()> {
    let mut all = Vec::with_capacity(files.len());
    for f in files {
        let b = f.bytes();
        all.push(match Format::detect(b) {
            Some(_) => import::parse(b),
            None if files.len() > 1 => return bad("an ONNX model is one file"),
            None => import::parse_onnx(b),
        });
    }
    let parts = all.into_iter().collect::<mim::Result<Vec<Source<'_>>>>();
    let mut s = import::merge(parts.map_err(file_error)?).map_err(file_error)?;
    if s.format == Format::Safetensors && side.config.is_some() {
        import::from_hugging_face(&mut s, side).map_err(file_error)?;
    }
    let language = matches!(
        s.metadata.0.get("general.architecture"),
        Some(Value::String(a)) if LLAMA_ARCHITECTURES.contains(&a.as_str())
    );
    if let Some(graph) = options.graph.filter(|_| language && s.graph.is_none()) {
        import::build_llama(&mut s, &graph).map_err(file_error)?;
    }
    s.write_file(to, options.hashes).map_err(written)
}
