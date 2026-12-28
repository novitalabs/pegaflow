//! A lease owns one submission queue. Never transfer queued RPCs to a new term.
mod oplog;
mod snapshot;

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use log::{error, info, warn};
use pegaflow_common::grpc::METASERVER_LEADER_HEADER;
use redis::aio::MultiplexedConnection;
use tokio::sync::{mpsc, oneshot, watch};
use tonic::Status;
use uuid::Uuid;

use self::oplog::{Cursor, RedisLog, TTL};
use crate::metric::REPLICATION;
use crate::store::command::{Command, Reply};
use crate::store::{BlockHashStore, Change, StoreError};

const MAX_COMMANDS: usize = 32;
const BATCH_BYTES: usize = 2 * 1024 * 1024;
const LEASE_MARGIN: Duration = Duration::from_millis(300);
type Response = oneshot::Sender<Result<Reply, Status>>;
type Submission = (Change, Response);

struct Committed {
    cursor: Cursor,
    commands: Vec<Command>,
    replies: Vec<Response>,
}

impl Committed {
    fn apply(self, store: &BlockHashStore) -> Cursor {
        for (cmd, reply) in self.commands.into_iter().zip(self.replies) {
            let _ = reply.send(store.apply(cmd).map_err(Status::from));
        }
        REPLICATION.applied.record(self.cursor.seq, &[]);
        self.cursor
    }
}

struct Leader {
    deadline: Instant,
    queue: mpsc::Sender<Submission>,
}

enum Role {
    Standby(Option<tonic::metadata::AsciiMetadataValue>),
    Primary(Leader),
}

#[derive(Clone)]
pub(crate) struct Metadata {
    pub(crate) store: Arc<BlockHashStore>,
    leader: Option<watch::Receiver<Role>>,
}

fn unavailable() -> Status {
    Status::unavailable("MetaServer has no active local lease")
}

impl From<StoreError> for Status {
    fn from(err: StoreError) -> Self {
        match err {
            StoreError::UnknownNode => Status::failed_precondition("unknown node"),
            StoreError::StaleSession => Status::failed_precondition("stale node session"),
        }
    }
}

impl Metadata {
    pub(crate) fn standalone(store: Arc<BlockHashStore>) -> Self {
        Self {
            store,
            leader: None,
        }
    }

    pub(crate) async fn open(
        store: Arc<BlockHashStore>,
        url: &str,
        cluster: &str,
        init: Option<u64>,
        advertise: String,
    ) -> Result<Option<(Self, tokio::task::JoinHandle<()>)>> {
        let log = RedisLog::open(url, cluster, store.config(), init).await?;
        if init.is_some() {
            info!("Initialized HA history for {cluster}");
            return Ok(None);
        }
        let (tx, rx) = watch::channel(Role::Standby(None));
        let replica = store.clone();
        let task = tokio::spawn(async move {
            if let Err(e) = replicate(log, replica, tx, advertise).await {
                error!("Replication stopped: {e:#}");
            }
        });
        let meta = Self {
            store,
            leader: Some(rx),
        };
        Ok(Some((meta, task)))
    }

    fn writer(&self) -> Result<Option<mpsc::Sender<Submission>>, Status> {
        let Some(state) = &self.leader else {
            return Ok(None);
        };
        match &*state.borrow() {
            Role::Primary(l) if Instant::now() < l.deadline && !l.queue.is_closed() => {
                Ok(Some(l.queue.clone()))
            }
            Role::Standby(Some(addr)) => {
                let mut err = unavailable();
                err.metadata_mut()
                    .insert(METASERVER_LEADER_HEADER, addr.clone());
                Err(err)
            }
            _ => Err(unavailable()),
        }
    }

    pub(crate) fn ready(&self) -> bool {
        self.writer().is_ok()
    }

    // A long lookup must not return a previous term's answer after a pause.
    pub(crate) fn read<T>(&self, f: impl FnOnce() -> Result<T, Status>) -> Result<T, Status> {
        let term = self.writer()?;
        let reply = f()?;
        if let Some(queue) = term {
            self.check_term(&queue)?;
        }
        Ok(reply)
    }

    fn check_term(&self, queue: &mpsc::Sender<Submission>) -> Result<(), Status> {
        if self
            .writer()?
            .is_some_and(|current| current.same_channel(queue))
        {
            Ok(())
        } else {
            Err(unavailable())
        }
    }

    pub(crate) async fn submit(&self, change: Change) -> Result<Reply, Status> {
        if let Some(queue) = self.writer()? {
            let (tx, rx) = oneshot::channel();
            queue.try_send((change, tx)).map_err(|e| match e {
                mpsc::error::TrySendError::Full(_) => {
                    Status::resource_exhausted("MetaServer queue full")
                }
                mpsc::error::TrySendError::Closed(_) => unavailable(),
            })?;
            let result = rx.await.map_err(|_| unavailable())?;
            self.check_term(&queue)?;
            return result;
        }
        if matches!(
            change,
            Change::Unregister { .. } | Change::Sweep | Change::Cleanup | Change::Clear
        ) {
            let store = self.store.clone();
            return Ok(tokio::task::spawn_blocking(move || store.submit(change))
                .await
                .map_err(|e| Status::internal(format!("metadata worker failed: {e}")))??);
        }
        Ok(self.store.submit(change)?)
    }
}

async fn replicate(
    log: RedisLog,
    store: Arc<BlockHashStore>,
    state: watch::Sender<Role>,
    advertise: String,
) -> Result<()> {
    let mut applied = log.start();
    REPLICATION.applied.record(applied.seq, &[]);
    while !state.is_closed() {
        let result = follow(&log, &store, &state, &mut applied, &advertise).await;
        state.send_replace(Role::Standby(None));
        if let Err(e) = result {
            // Never resume from a cursor that may cover a partial apply.
            if e.is::<tokio::task::JoinError>() {
                return Err(e);
            }
            warn!("HA replica unavailable at {}: {e:#}", applied.seq);
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    }
    Ok(())
}

async fn follow(
    log: &RedisLog,
    store: &Arc<BlockHashStore>,
    state: &watch::Sender<Role>,
    applied: &mut Cursor,
    advertise: &str,
) -> Result<()> {
    let mut conn = log.connect().await?;
    let token = format!("{} {advertise}", Uuid::new_v4());
    let mut previous = String::new();
    let mut builder = snapshot::Builder::default();
    while !state.is_closed() {
        let sent = Instant::now();
        let oplog::Progress {
            owner,
            floor,
            snapshot,
        } = log.acquire(&mut conn, &token, applied).await?;
        if owner == token {
            let deadline = sent + TTL - LEASE_MARGIN;
            let result = lead(log, store, state, applied, &token, deadline).await;
            // Stop serving before releasing. A delayed release cannot delete another term.
            if let Err(e) = log.release(&mut conn, &token).await {
                warn!("HA lease release failed: {e}");
            }
            return result;
        }
        if previous != owner {
            let hint = owner.split_once(' ').and_then(|(_, uri)| uri.parse().ok());
            state.send_replace(Role::Standby(hint));
            previous = owner;
        }
        if applied.seq < floor || (applied.seq == 1 && snapshot > 1) {
            *applied = snapshot::restore(log, &mut conn, store, floor).await?;
            REPLICATION.applied.record(applied.seq, &[]);
            if applied.seq > 1 {
                continue;
            }
        }
        if let Err(e) = builder
            .tick(log, &mut conn, store, &previous, applied)
            .await
        {
            warn!("HA snapshot failed: {e:#}");
        }
        let batches = log.read(&conn, applied).await?;
        if !batches.is_empty() {
            let store = store.clone();
            let mut cursor = applied.clone();
            *applied = tokio::task::spawn_blocking(move || {
                for (next, commands) in batches {
                    for command in commands {
                        // Deterministic domain rejections are part of the history.
                        let _ = store.apply(command);
                    }
                    cursor = next;
                    REPLICATION.applied.record(cursor.seq, &[]);
                }
                cursor
            })
            .await?;
        }
    }
    Ok(())
}

async fn lead(
    log: &RedisLog,
    store: &Arc<BlockHashStore>,
    state: &watch::Sender<Role>,
    applied: &mut Cursor,
    token: &str,
    deadline: Instant,
) -> Result<()> {
    let mut control = log.connect().await?;
    let writer = log.connect().await?;
    ensure!(
        Instant::now() < deadline,
        "lease expired during acquisition"
    );
    let (queue, requests) = mpsc::channel(128);
    let (committed, rx) = mpsc::channel(1);
    let replica = store.clone();
    let cursor = applied.clone();
    let apply = tokio::task::spawn_blocking(move || apply_loop(replica, rx, cursor));
    state.send_replace(Role::Primary(Leader { deadline, queue }));
    info!("HA leader ready at batch {}", applied.seq);
    let result = tokio::select! {
        _ = state.closed() => Ok(()),
        result = commit_loop(log, writer, token, applied.clone(), requests, committed) => result,
        result = async {
            let mut until = deadline;
            loop {
                tokio::time::sleep(TTL / 3).await;
                let sent = Instant::now();
                ensure!(sent < until, "local lease expired");
                log.renew(&mut control, token).await?;
                ensure!(Instant::now() < until, "late lease renewal");
                until = sent + TTL - LEASE_MARGIN;
                state.send_modify(|l| {
                    if let Role::Primary(leader) = l { leader.deadline = until; }
                });
            }
        } => result,
    };
    state.send_replace(Role::Standby(None));
    // Cancelling the commit future closes the channel. Drain confirmed work,
    // then XREAD from the applied cursor, including any ambiguous last append.
    *applied = apply.await?;
    result
}

// Bound grouped requests by their in-memory size. A single large RPC still
// occupies one entry and is never split across commits.
fn batch_len(pending: &[Submission]) -> usize {
    let mut bytes = 0;
    for (i, (change, _)) in pending.iter().enumerate() {
        bytes += size_of::<Command>()
            + match change {
                Change::Insert {
                    namespace,
                    node,
                    hashes,
                    ..
                }
                | Change::Remove {
                    namespace,
                    node,
                    hashes,
                    ..
                } => {
                    namespace.len()
                        + node.len()
                        + size_of_val(hashes.as_slice())
                        + hashes.iter().map(Vec::len).sum::<usize>()
                }
                Change::Heartbeat { node, .. } | Change::Unregister { node, .. } => node.len(),
                Change::Sweep | Change::Cleanup | Change::Clear => 0,
            };
        if i > 0 && bytes > BATCH_BYTES {
            return i;
        }
    }
    pending.len()
}

async fn commit_loop(
    log: &RedisLog,
    mut conn: MultiplexedConnection,
    token: &str,
    mut cursor: Cursor,
    mut requests: mpsc::Receiver<Submission>,
    committed: mpsc::Sender<Committed>,
) -> Result<()> {
    let mut pending = Vec::with_capacity(MAX_COMMANDS);
    loop {
        // Reserve before appending so Redis can be at most one batch ahead of apply.
        let slot = committed.reserve().await.context("apply worker stopped")?;
        if pending.is_empty() && requests.recv_many(&mut pending, MAX_COMMANDS).await == 0 {
            return Ok(());
        }
        let count = batch_len(&pending);
        let (commands, replies): (Vec<_>, Vec<_>) = pending
            .drain(..count)
            .map(|(change, tx)| (Command::new(change), tx))
            .unzip();
        let next = cursor.next();
        let start = Instant::now();
        if !log
            .append(&mut conn, token, &cursor, &next, &commands)
            .await?
        {
            for reply in replies {
                let _ = reply.send(Err(Status::resource_exhausted("HA log budget exhausted")));
            }
            continue;
        }
        REPLICATION.batch_size.record(commands.len() as u64, &[]);
        REPLICATION
            .append_time
            .record(start.elapsed().as_secs_f64(), &[]);
        cursor = next;
        slot.send(Committed {
            cursor: cursor.clone(),
            commands,
            replies,
        });
    }
}

fn apply_loop(
    store: Arc<BlockHashStore>,
    mut rx: mpsc::Receiver<Committed>,
    mut cursor: Cursor,
) -> Cursor {
    while let Some(batch) = rx.blocking_recv() {
        cursor = batch.apply(&store);
    }
    cursor
}

#[cfg(test)]
mod tests;
