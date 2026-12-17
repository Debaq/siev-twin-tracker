use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::mpsc::{self, SyncSender};
use crate::math::processor::ProcessedEyeData;

pub enum RecorderCommand {
    Record(ProcessedEyeData),
    Stop,
}

/// Grabador de datos oculares en JSONL, en hilo propio.
pub struct SessionRecorder {
    sender: SyncSender<RecorderCommand>,
}

impl SessionRecorder {
    /// Como `try_start`, pero sin informar el error: si el archivo no se puede
    /// crear, lo registra y devuelve un grabador que descarta los datos.
    /// Preferir `try_start`.
    pub fn start(path: PathBuf) -> Self {
        match Self::try_start(path) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("Failed to create recording file: {}", e);
                let (tx, _) = mpsc::sync_channel::<RecorderCommand>(1);
                Self { sender: tx }
            }
        }
    }

    /// Abre el archivo antes de lanzar el hilo: si no se puede crear, el error
    /// llega al llamador en vez de perderse en el hilo.
    pub fn try_start(path: PathBuf) -> std::io::Result<Self> {
        let file = File::create(&path)?;
        let (tx, rx) = mpsc::sync_channel::<RecorderCommand>(1000);

        std::thread::spawn(move || {
            let mut writer = BufWriter::new(file);

            while let Ok(cmd) = rx.recv() {
                match cmd {
                    RecorderCommand::Record(data) => {
                        if let Ok(json) = serde_json::to_string(&data) {
                            if let Err(e) = writeln!(writer, "{}", json) {
                                eprintln!("Failed to write to recording file: {}", e);
                                break;
                            }
                        }
                    }
                    RecorderCommand::Stop => break,
                }
            }
            let _ = writer.flush();
            println!("Recording stopped and saved to {:?}", path);
        });

        Ok(Self { sender: tx })
    }

    pub fn record(&self, data: ProcessedEyeData) {
        let _ = self.sender.try_send(RecorderCommand::Record(data));
    }

    pub fn stop(&self) {
        let _ = self.sender.send(RecorderCommand::Stop);
    }
}
