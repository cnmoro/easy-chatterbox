//! Install version-pinned weights and native libraries. The wheels are ZIP
//! containers for DLLs. No Python interpreter, CUDA toolkit or pip required.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Deserialize)]
struct FileInfo {
    url: String,
    sha256: String,
    size: u64,
}

#[derive(Deserialize)]
struct Assets {
    weights: Vec<FileInfo>,
    windows: Vec<FileInfo>,
}

impl FileInfo {
    fn name(&self) -> &str {
        self.url.rsplit('/').next().unwrap()
    }
    fn valid(&self, path: &Path) -> Result<bool> {
        if !path.is_file() || path.metadata()?.len() != self.size {
            return Ok(false);
        }
        let mut hash = Sha256::new();
        io::copy(&mut File::open(path)?, &mut hash)?;
        Ok(format!("{:x}", hash.finalize()) == self.sha256)
    }
    fn fetch(&self) -> Result<PathBuf> {
        let path = Path::new("runtime").join(format!("{}.part", self.sha256));
        if self.valid(&path)? {
            return Ok(path);
        }
        if path.exists() && path.metadata()?.len() >= self.size {
            fs::remove_file(&path)?;
        }
        println!("Downloading {} ({} MB)", self.name(), self.size / 1_000_000);
        let status = Command::new("curl")
            .args([
                "-q",
                "--fail",
                "--location",
                "--proto",
                "=https",
                "--retry",
                "4",
                "--continue-at",
                "-",
                "--progress-bar",
                "--output",
            ])
            .arg(&path)
            .arg(&self.url)
            .status()
            .context("Could not start curl")?;
        ensure!(
            status.success(),
            "Download failed for {}. Run again to resume.",
            self.name()
        );
        if !self.valid(&path)? {
            fs::remove_file(&path)?;
            anyhow::bail!("Failed checksum for {}. Run again to retry.", self.name());
        }
        Ok(path)
    }

    fn install(&self, dir: &Path) -> Result<()> {
        let marker = dir.join(format!("{}.json", self.sha256));
        if let Ok(data) = fs::read(&marker)
            && let Ok(files) = serde_json::from_slice::<Vec<(String, u64)>>(&data)
            && !files.is_empty()
            && files
                .iter()
                .all(|(file, size)| dir.join(file).metadata().is_ok_and(|m| m.len() == *size))
        {
            return Ok(());
        }
        let path = self.fetch()?;
        println!("Extracting {}", self.name());
        let mut archive = zip::ZipArchive::new(File::open(&path)?)?;
        let mut files = Vec::new();
        for i in 0..archive.len() {
            let mut entry = archive.by_index(i)?;
            let Some(name) = entry.enclosed_name() else {
                continue;
            };
            if name.extension().is_some_and(|e| e == "dll") {
                let file = name.file_name().unwrap().to_string_lossy().to_string();
                let mut temp = tempfile::NamedTempFile::new_in(dir)?;
                io::copy(&mut entry, &mut temp)?;
                temp.persist(dir.join(&file))?;
                files.push((file, entry.size()));
            }
        }
        ensure!(!files.is_empty(), "Archive contains no DLLs");
        fs::write(marker, serde_json::to_vec(&files)?)?;
        drop(archive);
        fs::remove_file(path)?;
        Ok(())
    }
}

pub fn prepare(stage: &std::sync::RwLock<String>) -> Result<()> {
    let assets: Assets = serde_json::from_str(include_str!("../assets.json"))?;
    let bin = Path::new("runtime/bin");
    fs::create_dir_all(bin)?;
    fs::create_dir_all("models")?;
    for info in assets.weights {
        let dest = Path::new("models").join(info.name());
        if !info.valid(&dest)? {
            *stage.write().unwrap() = format!("Downloading {}", info.name());
            fs::rename(info.fetch()?, dest)?;
        }
    }
    if env::var_os("ORT_DYLIB_PATH").is_none() {
        for pkg in assets.windows {
            *stage.write().unwrap() = format!(
                "Preparing {}",
                pkg.name().split('-').next().unwrap().replace('_', " ")
            );
            pkg.install(bin)?;
        }
    }
    Ok(())
}

pub fn runtime_path() -> Result<PathBuf> {
    if let Some(path) = env::var_os("ORT_DYLIB_PATH") {
        return Ok(path.into());
    }
    ensure!(
        cfg!(all(windows, target_arch = "x86_64")),
        "Set ORT_DYLIB_PATH to a CUDA build of ONNX Runtime 1.24+"
    );
    let bin = env::current_dir()?.join("runtime/bin");
    let mut paths = vec![bin.clone()];
    paths.extend(env::split_paths(&env::var_os("PATH").unwrap_or_default()));
    // SAFETY: called from single-threaded main before ORT, Tokio, or any workers.
    unsafe {
        env::set_var("PATH", env::join_paths(paths)?);
        if env::var_os("CUDA_CACHE_MAXSIZE").is_none() {
            env::set_var("CUDA_CACHE_MAXSIZE", "2147483648");
        }
    }
    Ok(bin.join("onnxruntime.dll"))
}

pub fn device() -> Result<(i32, String)> {
    let wanted = env::var("CHATTERBOX_GPU")
        .ok()
        .map(|v| v.parse::<i32>())
        .transpose()?;
    let info = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .context("Install the NVIDIA driver with nvidia-smi")?;
    let output = String::from_utf8_lossy(&info.stdout);
    let cards = output.lines().filter_map(|s| {
        let mut p = s.split(',').map(str::trim);
        let id = p.next()?.parse::<i32>().ok()?;
        Some((id, p.next()?.to_owned(), p.next()?.parse::<u64>().ok()?))
    });
    let (id, name, _) = cards
        .filter(|(i, _, _)| wanted.is_none_or(|x| *i == x))
        .max_by_key(|x| x.2)
        .context("NVIDIA GPU unavailable. Check nvidia-smi and CHATTERBOX_GPU")?;
    Ok((id, name))
}
