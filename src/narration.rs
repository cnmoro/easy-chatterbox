use crate::model::Request;

/// A borrowed slice of the original text and the silence to insert before it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Part<'a> {
    pub text: &'a str,
    pub pause_ms: u32,
}

impl<'a> Part<'a> {
    /// Recover from a model context overflow without dropping any words.
    pub fn bisect(self) -> Option<[Self; 2]> {
        let mid = self.text.len() / 2;
        let split = self
            .text
            .char_indices()
            .filter(|(i, _)| *i > 0)
            .min_by_key(|(i, c)| (!c.is_whitespace(), i.abs_diff(mid)))?
            .0;
        let (a, b) = self.text.split_at(split);
        if ![a, b].iter().all(|s| s.chars().any(char::is_alphanumeric)) {
            return None;
        }
        Some([
            Part {
                text: a.trim(),
                ..self
            },
            Part {
                text: b.trim(),
                pause_ms: 0,
            },
        ])
    }
}

fn internal_period(s: &str, i: usize) -> bool {
    let before = &s[..i];
    let after = &s[i + 1..];
    let prev = before.chars().next_back();
    let next = after.chars().next();
    // Keep decimal points, domains, and the dots inside initialisms together.
    if prev.is_some_and(char::is_alphanumeric) && next.is_some_and(char::is_alphanumeric) {
        // A missing space before a capitalized word can still end a sentence.
        return !next.is_some_and(char::is_uppercase)
            || before
                .chars()
                .rev()
                .nth(1)
                .is_none_or(|c| !c.is_alphabetic());
    }
    let word = before
        .rsplit(|c: char| !c.is_alphabetic())
        .next()
        .unwrap_or("");
    if word.len() > 12 {
        return false;
    }
    matches!(
        word.to_lowercase().as_str(),
        "sr" | "sra"
            | "srta"
            | "dr"
            | "dra"
            | "prof"
            | "profa"
            | "mr"
            | "mrs"
            | "ms"
            | "mx"
            | "jr"
            | "st"
            | "vs"
            | "ex"
            | "av"
            | "pág"
    ) || (word.chars().count() == 1
        && (before[..before.len() - word.len()].ends_with('.')
            || (word.starts_with(char::is_uppercase)
                && after.trim_start().starts_with(char::is_uppercase))))
}

// Allow for the extra tokens needed by CJK characters.
fn units(c: char) -> usize {
    match c {
        '\u{3040}'..='\u{9fff}' | '\u{ac00}'..='\u{d7af}' | '\u{20000}'..='\u{323af}' => 3,
        _ => 1,
    }
}

/// Balance long runs of unpunctuated prose so a short final word never
/// needs to be synthesized on its own just because a window filled up.
fn bounded<'a>(mut s: &'a str, mut pause_ms: u32, out: &mut Vec<Part<'a>>) {
    const BUDGET: usize = 224;
    let mut remaining: usize = s.chars().map(units).sum();
    while !s.is_empty() {
        let end = if remaining <= BUDGET {
            s.len()
        } else {
            let target = remaining / remaining.div_ceil(BUDGET);
            let mut used = 0;
            let mut split = 0;
            let mut best = usize::MAX;
            for (i, c) in s.char_indices() {
                if used > BUDGET {
                    break;
                }
                if used >= target / 2 {
                    let cost = used.abs_diff(target) + if c.is_whitespace() { 0 } else { BUDGET };
                    if cost < best {
                        best = cost;
                        split = i;
                    }
                }
                used += units(c);
            }
            split
        };
        let text = s[..end].trim();
        if text.chars().any(char::is_alphanumeric) {
            out.push(Part { text, pause_ms });
            pause_ms = 0;
        }
        let rest = s[end..].trim_start();
        remaining -= s[..s.len() - rest.len()].chars().map(units).sum::<usize>();
        s = rest;
    }
}

pub fn parts(opts: &Request) -> Vec<Part<'_>> {
    let s = opts.text.as_str();
    let mut out = Vec::new();
    let mut start = 0;
    let mut pause = 0;
    let mut boundary = None;
    for (i, c) in s.char_indices() {
        // Adjacent punctuation, quotes and blank lines produce a single gap.
        if c.is_alphanumeric()
            && let Some((end, next_pause)) = boundary.take()
        {
            bounded(s[start..end].trim(), pause, &mut out);
            start = end;
            pause = if out.is_empty() { 0 } else { next_pause };
        }
        if let Some((end, _)) = &mut boundary
            && *end == i
            && matches!(c, '”' | '’' | '"' | ')' | ']' | '»' | '」' | '』')
        {
            *end += c.len_utf8();
        }
        let gap = match c {
            '.' if internal_period(s, i) => continue,
            ':' if s[i + 1..].starts_with("//") => continue,
            ',' | ':'
                if s[..i].ends_with(char::is_numeric)
                    && s[i + 1..].starts_with(char::is_numeric) =>
            {
                continue;
            }
            ',' | '，' | '、' | '،' | ';' | '；' | '؛' | ':' | '：' => opts.comma_pause_ms,
            '.' | '!' | '?' | '…' | '。' | '！' | '？' | '؟' | '।' | '\n' | '\r' => {
                opts.sentence_pause_ms
            }
            _ => continue,
        };
        if gap > 0 {
            let ms = boundary.map_or(gap, |(_, prev)| gap.max(prev));
            boundary = Some((i + c.len_utf8(), ms));
        }
    }
    bounded(s[start..].trim(), pause, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    fn split(text: &str) -> Vec<(String, u32)> {
        let req = Request {
            text: text.into(),
            ..Request::default()
        };
        parts(&req)
            .into_iter()
            .map(|p| (p.text.to_owned(), p.pause_ms))
            .collect()
    }

    #[test]
    fn punctuation_between_phrases_only() {
        assert_eq!(
            split("Olá, tudo bem?!\r\nSim... Vamos. "),
            [
                ("Olá,".into(), 0),
                ("tudo bem?!".into(), 220),
                ("Sim...".into(), 500),
                ("Vamos.".into(), 500)
            ]
        );
        assert_eq!(
            split("早上好，朋友。再见！"),
            [
                ("早上好，".into(), 0),
                ("朋友。".into(), 220),
                ("再见！".into(), 500)
            ]
        );
        assert_eq!(
            split("Um\n\ndois"),
            [("Um".into(), 0), ("dois".into(), 500)]
        );
    }

    #[test]
    fn decimals_titles_and_links() {
        assert_eq!(split("Às 10:30, vá para https://exemplo.com.br.").len(), 2);
        assert_eq!(split("Primeiro.Segundo.").len(), 2);
        assert_eq!(split("Ele disse “sim.” Ela sorriu.")[1].0, "Ela sorriu.");
        assert_eq!(
            split("O Dr. Silva pagou 1.234,56 no site exemplo.com.br. Obrigado!").len(),
            2
        );
    }

    #[test]
    fn long_unpunctuated_text_preserves_words_and_unicode() {
        let sentence = "palavra ".repeat(29);
        assert!(split(&sentence).iter().all(|(s, _)| s.len() > 100));
        for text in [
            "narrativa longa ".repeat(800),
            "你好".repeat(1000),
            "á".repeat(5000),
        ] {
            let pieces = split(&text);
            assert!(pieces.len() > 2);
            assert!(
                pieces
                    .iter()
                    .all(|(s, p)| *p == 0 && s.chars().count() <= 224)
            );
            assert_eq!(
                pieces
                    .iter()
                    .map(|(s, _)| s.as_str())
                    .collect::<String>()
                    .replace(' ', ""),
                text.replace(' ', "")
            );
        }
    }

    #[test]
    fn context_retry_preserves_the_leading_pause_only() {
        let part = Part {
            text: "três palavras aqui",
            pause_ms: 220,
        };
        assert_eq!(
            part.bisect(),
            Some([
                Part {
                    text: "três",
                    pause_ms: 220
                },
                Part {
                    text: "palavras aqui",
                    pause_ms: 0
                }
            ])
        );
        let part = Part {
            text: "日本語",
            pause_ms: 0,
        };
        assert_eq!(part.bisect().unwrap()[0].text, "日");
    }

    #[test]
    fn zero_keeps_model_prosody() {
        let req = Request {
            text: "Olá, mundo. Tudo bem?".into(),
            comma_pause_ms: 0,
            sentence_pause_ms: 0,
            ..Request::default()
        };
        assert_eq!(
            parts(&req),
            [Part {
                text: &req.text,
                pause_ms: 0
            }]
        );
    }
}
