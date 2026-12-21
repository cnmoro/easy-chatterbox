use crate::{
    audio,
    model::{Conditioning, Model},
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs, path::PathBuf, sync::Arc};
use uuid::Uuid;

#[derive(Serialize, Deserialize, Clone)]
pub struct Voice {
    pub id: String,
    pub name: String,
    pub reference_text: String,
    pub seconds: f32,
}

#[derive(Serialize, Deserialize)]
pub struct Record {
    pub voice: Voice,
    pub reference: Vec<u8>,
    pub conditioning: Conditioning,
}

impl Record {
    pub fn new(name: String, text: String, samples: &[f32], model: &mut Model) -> Result<Self> {
        Ok(Self {
            voice: Voice {
                id: Uuid::new_v4().to_string(),
                name,
                reference_text: text,
                seconds: samples.len() as f32 / audio::RATE as f32,
            },
            reference: audio::wav(samples)?,
            conditioning: model.encode(samples)?,
        })
    }
}

// A single file commits the audio, transcript and extracted features together.
// IDs in HTTP requests are only map keys and are never interpreted as paths.
pub struct Pool {
    root: PathBuf,
    records: BTreeMap<String, Arc<Record>>,
}

impl Pool {
    pub fn load(root: PathBuf, model: &mut Model) -> Result<Self> {
        fs::create_dir_all(&root)?;
        let mut pool = Self {
            root,
            records: BTreeMap::new(),
        };
        for entry in fs::read_dir(&pool.root)? {
            let path = entry?.path();
            if !path.extension().is_some_and(|e| e == "voice") {
                continue;
            }
            let record: Record = bincode::deserialize(&fs::read(&path)?)?;
            let id = &record.voice.id;
            ensure!(
                (id == "default" || Uuid::parse_str(id).is_ok()) && path == pool.path(id),
                "Invalid voice file {path:?}"
            );
            pool.records.insert(id.clone(), Arc::new(record));
        }
        if !pool.records.contains_key("default") {
            let samples = audio::decode(fs::read("models/default_voice.wav")?)?;
            let mut default = Record::new("Chatterbox".into(), String::new(), &samples, model)?;
            default.voice.id = "default".into();
            pool.insert(default)?;
        }
        Ok(pool)
    }
    fn path(&self, id: &str) -> PathBuf {
        self.root.join(format!("{id}.voice"))
    }
    pub fn list(&self) -> Vec<Voice> {
        let mut voices: Vec<_> = self.records.values().map(|r| r.voice.clone()).collect();
        voices.sort_by_key(|v| (v.id != "default", v.name.to_lowercase()));
        voices
    }
    pub fn get(&self, id: &str) -> Option<Arc<Record>> {
        self.records.get(id).cloned()
    }
    pub fn insert(&mut self, record: Record) -> Result<Voice> {
        let mut tmp = tempfile::NamedTempFile::new_in(&self.root)?;
        bincode::serialize_into(tmp.as_file_mut(), &record)?;
        tmp.as_file().sync_all()?;
        let voice = record.voice.clone();
        tmp.persist_noclobber(self.path(&voice.id))?;
        self.records.insert(voice.id.clone(), Arc::new(record));
        Ok(voice)
    }
    pub fn remove(&mut self, id: &str) -> Result<()> {
        ensure!(
            id != "default" && self.records.contains_key(id),
            "Cannot remove voice"
        );
        fs::remove_file(self.path(id))?;
        self.records.remove(id);
        Ok(())
    }
}
