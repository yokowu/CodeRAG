use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use async_openai::types::embeddings::CreateEmbeddingRequestArgs;
use async_openai::Client;
use clap::{Parser, Subcommand};
use ignore::WalkBuilder;
use serde::{Deserialize, Serialize};
use tree_sitter::{Language, Node, Parser as TsParser};

const DEFAULT_MODEL: &str = "text-embedding-3-small";
const MAX_FILE_BYTES: usize = 200_000;
const EMBEDDING_BATCH_SIZE: usize = 16;

#[derive(Parser)]
#[command(author, version, about = "Index local repositories and run semantic search over code", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Index a codebase at the provided path and persist embeddings locally
    Index {
        /// Path to the repository root
        path: PathBuf,
        /// Path to the index file that will be created or overwritten
        #[arg(long, default_value = "code-index.json")]
        output: PathBuf,
        /// OpenAI embedding model to use
        #[arg(long, default_value = DEFAULT_MODEL)]
        model: String,
    },
    /// Run a semantic search against a previously generated index file
    Search {
        /// Path to an existing index file produced by the index command
        #[arg(long)]
        index: PathBuf,
        /// Natural language or code fragment query
        query: String,
        /// Embedding model used while indexing (must match for best results)
        #[arg(long, default_value = DEFAULT_MODEL)]
        model: String,
        /// Number of matches to display
        #[arg(long, default_value_t = 5)]
        top_k: usize,
    },
}

#[derive(Debug, Serialize, Deserialize)]
struct IndexedSnippet {
    path: String,
    start_line: usize,
    end_line: usize,
    content: String,
    embedding: Vec<f32>,
}

struct CodeChunk {
    path: String,
    start_line: usize,
    end_line: usize,
    content: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Index { path, output, model } => {
            run_index(&path, &output, &model).await?;
        }
        Commands::Search {
            index,
            query,
            model,
            top_k,
        } => {
            run_search(&index, &query, &model, top_k).await?;
        }
    }
    Ok(())
}

async fn run_index(path: &Path, output: &Path, model: &str) -> Result<()> {
    let root = path
        .canonicalize()
        .with_context(|| format!("Failed to read path {}", path.display()))?;

    let files = discover_files(&root)?;
    if files.is_empty() {
        return Err(anyhow!("No supported source files found under {}", root.display()));
    }

    println!("Found {} source files, extracting chunks...", files.len());

    let mut chunks = Vec::new();
    for file in files {
        if let Some(language) = LanguageKind::from_path(&file) {
            if let Some(file_chunks) = extract_chunks(&file, language)? {
                chunks.extend(file_chunks);
            }
        }
    }

    if chunks.is_empty() {
        return Err(anyhow!("No code chunks could be extracted"));
    }

    println!(
        "Collected {} chunks. Requesting embeddings from OpenAI ({}).",
        chunks.len(),
        model
    );

    let client = Client::new();
    let mut indexed = Vec::with_capacity(chunks.len());

    for batch in chunks.chunks(EMBEDDING_BATCH_SIZE) {
        let payload: Vec<String> = batch.iter().map(|chunk| chunk.content.clone()).collect();
        let request = CreateEmbeddingRequestArgs::default()
            .model(model)
            .input(payload)
            .build()?;

        let response = client.embeddings().create(request).await?;
        for (item, chunk) in response.data.into_iter().zip(batch.iter()) {
            indexed.push(IndexedSnippet {
                path: chunk.path.clone(),
                start_line: chunk.start_line,
                end_line: chunk.end_line,
                content: chunk.content.clone(),
                embedding: item.embedding,
            });
        }
    }

    let serialized = serde_json::to_string_pretty(&indexed)?;
    fs::write(output, serialized)
        .with_context(|| format!("Failed to write index to {}", output.display()))?;

    println!(
        "Index created at {} with {} snippets.",
        output.display(),
        indexed.len()
    );

    Ok(())
}

async fn run_search(index: &Path, query: &str, model: &str, top_k: usize) -> Result<()> {
    let data = fs::read_to_string(index)
        .with_context(|| format!("Failed to read index file {}", index.display()))?;
    let snippets: Vec<IndexedSnippet> = serde_json::from_str(&data)?;
    if snippets.is_empty() {
        return Err(anyhow!("Index is empty"));
    }

    let client = Client::new();
    let request = CreateEmbeddingRequestArgs::default()
        .model(model)
        .input(query)
        .build()?;
    let embedding = client
        .embeddings()
        .create(request)
        .await?
        .data
        .into_iter()
        .next()
        .map(|entry| entry.embedding)
        .ok_or_else(|| anyhow!("OpenAI did not return an embedding"))?;

    let mut scored: Vec<(&IndexedSnippet, f32)> = snippets
        .iter()
        .map(|snippet| (snippet, cosine_similarity(&snippet.embedding, &embedding)))
        .collect();

    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let limit = top_k.min(scored.len());
    for (rank, (snippet, score)) in scored.into_iter().take(limit).enumerate() {
        println!(
            "#{} {}:{}-{} (score {:.3})\n{}\n",
            rank + 1,
            snippet.path,
            snippet.start_line,
            snippet.end_line,
            score,
            snippet.content
        );
    }

    Ok(())
}

fn discover_files(root: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let skip: HashSet<&str> = [
        "target",
        "node_modules",
        ".git",
        "dist",
        "build",
        ".next",
        ".turbo",
        "venv",
        ".venv",
    ]
    .into_iter()
    .collect();

    let mut builder = WalkBuilder::new(root);
    builder.git_ignore(true).hidden(false);
    builder.filter_entry(move |entry| {
        if let Some(name) = entry.file_name().to_str() {
            if entry.file_type().map_or(false, |ft| ft.is_dir()) {
                if skip.contains(name) {
                    return false;
                }
            }
        }
        true
    });

    for result in builder.build() {
        let entry = result?;
        if entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
            continue;
        }

        let path = entry.path();
        if LanguageKind::from_path(path).is_some() {
            files.push(path.to_path_buf());
        }
    }

    Ok(files)
}

fn extract_chunks(path: &Path, language: LanguageKind) -> Result<Option<Vec<CodeChunk>>> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("Failed to read file {}", path.display()))?;

    if content.is_empty() || content.len() > MAX_FILE_BYTES {
        return Ok(None);
    }

    if content.as_bytes().contains(&0) {
        return Ok(None);
    }

    let mut parser = TsParser::new();
    parser
        .set_language(language.language())
        .with_context(|| format!("Unsupported tree-sitter language for {:?}", language))?;
    let tree = parser
        .parse(&content, None)
        .ok_or_else(|| anyhow!("Failed to parse {}", path.display()))?;

    let mut chunks = Vec::new();
    collect_nodes(
        tree.root_node(),
        language.interesting_kinds(),
        path,
        &content,
        &mut chunks,
    );

    if chunks.is_empty() {
        chunks = fallback_chunking(path, &content, 200);
    }

    Ok(Some(chunks))
}

fn collect_nodes(
    node: Node,
    interesting: &[&str],
    path: &Path,
    source: &str,
    out: &mut Vec<CodeChunk>,
) {
    if interesting.contains(&node.kind()) {
        out.push(node_to_chunk(node, path, source));
    }

    for i in 0..node.named_child_count() {
        if let Some(child) = node.named_child(i) {
            collect_nodes(child, interesting, path, source, out);
        }
    }
}

fn node_to_chunk(node: Node, path: &Path, source: &str) -> CodeChunk {
    let byte_range = node.byte_range();
    let snippet = source[byte_range.clone()].to_string();
    let start_line = node.start_position().row + 1;
    let end_line = node.end_position().row + 1;

    CodeChunk {
        path: path.to_string_lossy().into_owned(),
        start_line,
        end_line,
        content: snippet,
    }
}

fn fallback_chunking(path: &Path, source: &str, chunk_size: usize) -> Vec<CodeChunk> {
    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut start = 0;
    while start < lines.len() {
        let end = usize::min(start + chunk_size, lines.len());
        let content = lines[start..end].join("\n");
        chunks.push(CodeChunk {
            path: path.to_string_lossy().into_owned(),
            start_line: start + 1,
            end_line: end,
            content,
        });
        start = end;
    }

    chunks
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| x * y)
        .sum::<f32>();
    let norm_a = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        dot / (norm_a * norm_b)
    }
}

#[derive(Copy, Clone, Debug)]
enum LanguageKind {
    Rust,
    JavaScript,
    TypeScript,
    Tsx,
    Python,
}

impl LanguageKind {
    fn from_path(path: &Path) -> Option<Self> {
        match path.extension().and_then(|ext| ext.to_str())? {
            "rs" => Some(Self::Rust),
            "js" => Some(Self::JavaScript),
            "mjs" | "cjs" => Some(Self::JavaScript),
            "ts" => Some(Self::TypeScript),
            "tsx" => Some(Self::Tsx),
            "py" => Some(Self::Python),
            _ => None,
        }
    }

    fn language(&self) -> Language {
        match self {
            LanguageKind::Rust => tree_sitter_rust::language(),
            LanguageKind::JavaScript => tree_sitter_javascript::language(),
            LanguageKind::TypeScript => tree_sitter_typescript::language_typescript(),
            LanguageKind::Tsx => tree_sitter_typescript::language_tsx(),
            LanguageKind::Python => tree_sitter_python::language(),
        }
    }

    fn interesting_kinds(&self) -> &'static [&'static str] {
        match self {
            LanguageKind::Rust => &[
                "function_item",
                "impl_item",
                "trait_item",
                "struct_item",
                "enum_item",
            ],
            LanguageKind::JavaScript | LanguageKind::TypeScript | LanguageKind::Tsx => &[
                "function_declaration",
                "method_definition",
                "class_declaration",
                "lexical_declaration",
            ],
            LanguageKind::Python => &["function_definition", "class_definition"],
        }
    }
}
