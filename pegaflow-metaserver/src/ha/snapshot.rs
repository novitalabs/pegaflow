//! One standby freezes a consistent cursor. Upload runs concurrently with
//! replay, fenced by both the observed lease and a unique staging ID.
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use bincode::config::standard;
use log::{info, warn};
use redis::aio::MultiplexedConnection;
use redis::{Script, cmd};
use tokio::task::JoinSet;
use tokio::time::sleep;
use uuid::Uuid;

use super::oplog::{Cursor, RedisLog};
use crate::store::BlockHashStore;
use crate::store::snapshot::WORKERS;

static SNAPSHOT: LazyLock<Script> = LazyLock::new(|| Script::new(include_str!("snapshot.lua")));

pub(super) async fn renew_claim(
    log: &RedisLog,
    conn: &mut MultiplexedConnection,
    owner: &str,
    id: &str,
) -> Result<()> {
    log.script(&SNAPSHOT, "renew", owner)
        .arg(id)
        .invoke_async::<()>(conn)
        .await?;
    Ok(())
}

#[derive(Default)]
pub(super) struct Builder {
    checked: Option<Instant>,
    upload: JoinSet<Result<()>>,
}

impl Builder {
    pub(super) async fn tick(
        &mut self,
        log: &RedisLog,
        conn: &mut MultiplexedConnection,
        store: &Arc<BlockHashStore>,
        owner: &str,
        cursor: &Cursor,
    ) -> Result<()> {
        if self
            .checked
            .is_some_and(|t| t.elapsed() < Duration::from_secs(1))
        {
            return Ok(());
        }
        self.checked = Some(Instant::now());
        if let Some(done) = self.upload.try_join_next() {
            done??;
        }
        if !self.upload.is_empty() || owner.is_empty() || cursor.seq == 1 {
            return Ok(());
        }
        let id = Uuid::new_v4().to_string();
        let claimed: bool = log
            .script(&SNAPSHOT, "claim", owner)
            .arg(&id)
            .arg(cursor.seq)
            .arg(&cursor.batch)
            .invoke_async(conn)
            .await?;
        if !claimed {
            return Ok(());
        }

        let start = Instant::now();
        let store = store.clone();
        let (send, mut image) = tokio::sync::oneshot::channel();
        tokio::task::spawn_blocking(move || {
            let bytes = store.freeze(|| send.is_closed());
            let _ = send.send(bytes);
        });
        let data = loop {
            tokio::select! {
                image = &mut image => break image??,
                _ = sleep(Duration::from_millis(200)) => {
                    renew_claim(log, conn, owner, &id).await?;
                }
            }
        };
        info!(
            "HA snapshot frozen at {} ({} bytes) in {:?}",
            cursor.seq,
            data.iter().map(Vec::len).sum::<usize>(),
            start.elapsed()
        );
        let (log, owner, cursor) = (log.clone(), owner.to_owned(), cursor.clone());
        self.upload.spawn(async move {
            let mut conn = log.connect().await?;
            let mut checksums = Vec::new();
            for (i, chunk) in data.into_iter().enumerate() {
                checksums.push(crc32fast::hash(&chunk));
                log.script(&SNAPSHOT, "chunk", &owner)
                    .arg(&id)
                    .arg(i)
                    .arg(chunk)
                    .invoke_async::<()>(&mut conn)
                    .await?;
                sleep(Duration::from_millis(8)).await;
            }
            let mut manifest = bincode::encode_to_vec(
                (&log.history, cursor.seq, &cursor.batch, &checksums),
                standard(),
            )?;
            manifest.extend_from_slice(&crc32fast::hash(&manifest).to_le_bytes());
            log.script(&SNAPSHOT, "publish", &owner)
                .arg(&id)
                .arg(checksums.len())
                .arg(manifest)
                .invoke_async::<()>(&mut conn)
                .await?;
            info!(
                "HA snapshot published at {} in {:?}",
                cursor.seq,
                start.elapsed()
            );
            Ok(())
        });
        Ok(())
    }
}

// Read the generation and one complete record chunk atomically. Keeping the
// payload out of Lua lets Redis serve writes between the small reads.
pub(super) async fn fetch_chunk(
    log: &RedisLog,
    conn: &mut MultiplexedConnection,
    previous: &mut bool,
    upload_id: &str,
    index: usize,
) -> Result<Vec<u8>> {
    loop {
        let key = if *previous {
            &log.previous
        } else {
            &log.current
        };
        let (id, bytes): (Option<String>, Option<Vec<u8>>) = cmd("HMGET")
            .arg(key)
            .arg("id")
            .arg(index)
            .query_async(conn)
            .await?;
        if id.as_deref() == Some(upload_id) {
            return bytes.context("missing snapshot chunk");
        }
        ensure!(!*previous, "snapshot rotated out");
        *previous = true;
    }
}

async fn restore_from(
    log: &RedisLog,
    conn: &mut MultiplexedConnection,
    key: &str,
    floor: u64,
    store: &Arc<BlockHashStore>,
) -> Result<Cursor> {
    let (upload_id, manifest, header): (String, Vec<u8>, Vec<u8>) = cmd("HMGET")
        .arg(key)
        .arg("id")
        .arg("manifest")
        .arg(0)
        .query_async(conn)
        .await?;
    let (manifest, crc) = manifest.split_at(manifest.len().saturating_sub(4));
    ensure!(
        crc == crc32fast::hash(manifest).to_le_bytes(),
        "invalid snapshot manifest"
    );
    let ((history, seq, batch, checksums), _): ((String, u64, String, Vec<u32>), _) =
        bincode::decode_from_slice(manifest, standard())?;
    ensure!(
        history == log.history && seq >= floor && !checksums.is_empty(),
        "invalid snapshot baseline"
    );
    let id = format!("{seq}-0");
    let anchor: redis::streams::StreamRangeReply = cmd("XRANGE")
        .arg(&log.stream)
        .arg(&id)
        .arg(&id)
        .query_async(conn)
        .await?;
    ensure!(
        anchor
            .ids
            .first()
            .and_then(|e| e.get::<String>("batch"))
            .as_ref()
            == Some(&batch),
        "snapshot cursor mismatch"
    );
    ensure!(
        crc32fast::hash(&header) == checksums[0],
        "invalid snapshot header"
    );
    let replica = store.clone();
    let image =
        Arc::new(tokio::task::spawn_blocking(move || replica.begin_restore(&header)).await??);
    let mut workers = JoinSet::new();
    let mut previous = key == log.previous;
    for (i, checksum) in checksums.into_iter().enumerate().skip(1) {
        if workers.len() == WORKERS
            && let Some(done) = workers.join_next().await
        {
            done??;
        }
        let bytes = fetch_chunk(log, conn, &mut previous, &upload_id, i).await?;
        let partial = image.clone();
        workers.spawn_blocking(move || {
            ensure!(
                crc32fast::hash(&bytes) == checksum,
                "invalid snapshot chunk {i}"
            );
            partial.decode(&bytes)
        });
    }
    while let Some(result) = workers.join_next().await {
        result??;
    }
    let image = Arc::into_inner(image).context("snapshot worker still active")?;
    let replica = store.clone();
    tokio::task::spawn_blocking(move || replica.install(image)).await??;
    Ok(Cursor { seq, batch })
}

pub(super) async fn restore(
    log: &RedisLog,
    conn: &mut MultiplexedConnection,
    store: &Arc<BlockHashStore>,
    floor: u64,
) -> Result<Cursor> {
    let start = Instant::now();
    for key in [&log.current, &log.previous] {
        let cursor = match restore_from(log, conn, key, floor, store).await {
            Ok(cursor) => cursor,
            Err(e) if e.is::<tokio::task::JoinError>() => return Err(e),
            Err(e) => {
                warn!("Cannot restore {key}: {e:#}");
                continue;
            }
        };
        info!(
            "HA snapshot installed at {} in {:?}",
            cursor.seq,
            start.elapsed()
        );
        return Ok(cursor);
    }
    let start = log.start();
    ensure!(start.can_replay(floor), "no usable HA baseline");
    Ok(start)
}
