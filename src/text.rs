use anyhow::{Result, ensure};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    sync::OnceLock,
};
use tokenizers::Tokenizer;
use unicode_normalization::UnicodeNormalization;

pub fn languages() -> &'static BTreeMap<String, String> {
    static LANGS: OnceLock<BTreeMap<String, String>> = OnceLock::new();
    LANGS.get_or_init(|| serde_json::from_str(include_str!("languages.json")).unwrap())
}

pub struct Frontend {
    tokenizer: Tokenizer,
    japanese: sabiyomi::Sabiyomi,
    cangjie: HashMap<char, String>,
}

impl Frontend {
    pub fn load() -> Result<Self> {
        let tokenizer =
            Tokenizer::from_file("models/tokenizer.json").map_err(anyhow::Error::from_boxed)?;
        let rows: Vec<String> = serde_json::from_slice(&fs::read("models/Cangjie5_TC.json")?)?;
        let mut index = HashMap::new();
        let mut cangjie = HashMap::new();
        for row in &rows {
            let mut fields = row.split('\t');
            if let (Some(c), Some(code)) =
                (fields.next().and_then(|s| s.chars().next()), fields.next())
            {
                let n = index.entry(code).or_insert(0);
                let mut out = code.to_string();
                if *n > 0 {
                    out.push_str(&n.to_string());
                }
                *n += 1;
                let mut seq = out
                    .chars()
                    .map(|ch| format!("[cj_{ch}]"))
                    .collect::<String>();
                seq.push_str("[cj_.]");
                cangjie.insert(c, seq);
            }
        }
        Ok(Self {
            tokenizer,
            cangjie,
            japanese: sabiyomi::Sabiyomi::new()?,
        })
    }
    pub fn encode(&self, text: &str, language: &str) -> Result<Vec<usize>> {
        let mut s = text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase()
            .replace("...", ", ")
            .replace('…', ", ")
            .replace([':', ';'], ", ")
            .replace(['—', '–'], "-")
            .replace(['‘', '’'], "'")
            .replace(['“', '”'], "\"");
        if !s.ends_with(['.', ',', '?', '!', '-', '。', '、', '，', '？', '！']) {
            s.push('.');
        }
        if language == "ja" {
            s = self.japanese.convert(&s, &Default::default())?;
        }
        let mut normalized = format!("[{language}]");
        for c in s.nfkd() {
            if language == "zh"
                && let Some(code) = self.cangjie.get(&c)
            {
                normalized.push_str(code);
            } else if c == ' ' {
                normalized.push_str("[SPACE]");
            } else {
                normalized.push(c);
            }
        }
        let result = self
            .tokenizer
            .encode(normalized, false)
            .map_err(anyhow::Error::from_boxed)?;
        let mut ids = vec![255];
        ids.extend(
            result
                .get_ids()
                .iter()
                .map(|&n| if n < 2352 { n as usize } else { 1 }),
        );
        ids.push(0);
        ensure!(
            ids.len() <= 1024,
            "Too many tokens. Split the text into shorter phrases"
        );
        Ok(ids)
    }
}
