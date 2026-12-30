//! Explicit N-0 stream IDs and a separately retained history header let
//! replicas detect gaps even after an intentional prefix trim.
use std::sync::LazyLock;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use redis::aio::MultiplexedConnection;
use redis::streams::StreamReadReply;
use redis::{AsyncConnectionConfig, Client, Script, ScriptInvocation, cmd};
use uuid::Uuid;

use crate::store::StoreConfig;
use crate::store::command::Command;

pub(super) const TTL: Duration = Duration::from_secs(3);
const IO_TIMEOUT: Duration = Duration::from_secs(1);
const REPLAY_TIMEOUT: Duration = Duration::from_secs(10);

static OPLOG: LazyLock<Script> = LazyLock::new(|| Script::new(include_str!("oplog.lua")));

pub(super) struct Progress {
    pub(super) owner: String,
    pub(super) floor: u64,
    pub(super) snapshot: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Cursor {
    pub(super) seq: u64,
    pub(super) batch: String,
}

impl Cursor {
    // XTRIM MINID retains floor itself. XREAD checks its parent against this cursor.
    pub(super) fn can_replay(&self, floor: u64) -> bool {
        self.seq.saturating_add(1) >= floor
    }

    pub(super) fn next(&self) -> Self {
        Self {
            seq: self.seq + 1,
            batch: Uuid::new_v4().to_string(),
        }
    }
}

#[derive(Clone)]
pub(super) struct RedisLog {
    client: Client,
    pub(super) stream: String,
    lease: String,
    meta: String,
    pub(super) pending: String,
    pub(super) current: String,
    pub(super) previous: String,
    leader: String,
    pub(super) history: String,
}

fn record_progress(tail: u64, retained: u64, snapshot: u64) {
    let metrics = &crate::metric::REPLICATION;
    metrics.tail.record(tail, &[]);
    metrics.retained.record(retained, &[]);
    metrics.snapshot.record(snapshot, &[]);
}

impl RedisLog {
    pub(super) async fn open(
        url: &str,
        cluster: &str,
        config: StoreConfig,
        init: Option<u64>,
    ) -> Result<Self> {
        let leader =
            pegaflow_common::grpc::metaserver_leader_key(cluster).map_err(anyhow::Error::msg)?;
        let key = |suffix| format!("pf:{{{cluster}}}:{suffix}");
        let client = Client::open(url).map_err(|_| anyhow::anyhow!("invalid Redis endpoint"))?;
        if matches!(
            client.get_connection_info().addr,
            redis::ConnectionAddr::TcpTls { .. }
        ) {
            let _ = rustls::crypto::ring::default_provider().install_default();
        }
        let mut log = Self {
            client,
            stream: key("oplog"),
            lease: key("lease"),
            meta: key("meta"),
            pending: key("pending"),
            current: key("current"),
            previous: key("previous"),
            leader,
            history: Uuid::new_v4().to_string(),
        };
        let mut conn = log.connect().await?;
        let format = format!(
            "v1:{}:{}:{}",
            config.node_stale_after.as_secs(),
            config.ttl.as_secs(),
            config.min_reclaimable_owner_count
        );
        if let Some(interval) = init {
            log.script(&OPLOG, "init", "")
                .arg(&format)
                .arg(interval)
                .invoke_async::<()>(&mut conn)
                .await?;
        }
        let (history, stored): (Option<String>, Option<String>) = cmd("HMGET")
            .arg(&log.meta)
            .arg("history")
            .arg("format")
            .query_async(&mut conn)
            .await?;
        log.history =
            history.context("missing HA history (use --ha-init for a new cluster only)")?;
        ensure!(
            stored.as_ref() == Some(&format),
            "HA format or store configuration differs"
        );
        Ok(log)
    }

    pub(super) fn start(&self) -> Cursor {
        Cursor {
            seq: 1,
            batch: self.history.clone(),
        }
    }

    pub(super) async fn connect(&self) -> redis::RedisResult<MultiplexedConnection> {
        let opts = AsyncConnectionConfig::new()
            .set_connection_timeout(IO_TIMEOUT)
            .set_response_timeout(IO_TIMEOUT);
        self.client
            .get_multiplexed_async_connection_with_config(&opts)
            .await
    }

    pub(super) fn script(
        &self,
        script: &'static Script,
        op: &str,
        token: &str,
    ) -> ScriptInvocation<'static> {
        // Positional KEYS shared by the log and snapshot scripts.
        let mut call = script.key((
            &self.stream,
            &self.lease,
            &self.meta,
            &self.pending,
            &self.current,
            &self.previous,
            &self.leader,
        ));
        call.arg(op).arg(&self.history).arg(token);
        call
    }

    pub(super) async fn acquire(
        &self,
        conn: &mut MultiplexedConnection,
        token: &str,
        last: &Cursor,
        advertise: &str,
    ) -> redis::RedisResult<Progress> {
        let (owner, floor, tail, retained, snapshot) = self
            .script(&OPLOG, "acquire", token)
            .arg(TTL.as_millis() as u64)
            .arg(last.seq)
            .arg(&last.batch)
            .arg(advertise)
            .invoke_async(conn)
            .await?;
        record_progress(tail, retained, snapshot);
        Ok(Progress {
            owner,
            floor,
            snapshot,
        })
    }

    pub(super) async fn renew(
        &self,
        conn: &mut MultiplexedConnection,
        token: &str,
    ) -> redis::RedisResult<()> {
        let (tail, retained, snapshot) = self
            .script(&OPLOG, "renew", token)
            .arg(TTL.as_millis() as u64)
            .invoke_async(conn)
            .await?;
        record_progress(tail, retained, snapshot);
        Ok(())
    }

    pub(super) async fn release(
        &self,
        conn: &mut MultiplexedConnection,
        token: &str,
    ) -> redis::RedisResult<()> {
        self.script(&OPLOG, "release", token)
            .invoke_async(conn)
            .await
    }

    pub(super) async fn append(
        &self,
        conn: &mut MultiplexedConnection,
        token: &str,
        last: &Cursor,
        next: &Cursor,
        commands: &[Command],
    ) -> Result<bool> {
        let data = bincode::serde::encode_to_vec(commands, bincode::config::standard())?;
        let mut script = self.script(&OPLOG, "append", token);
        script
            .arg(last.seq)
            .arg(&next.batch)
            .arg(data)
            .arg(&last.batch);
        Ok(match script.invoke_async(conn).await {
            // Reuse the exact batch UUID. The script first checks for a lost
            // acknowledgement, and never appends over an unexpected tail.
            Err(e) if e.is_io_error() || e.is_timeout() => {
                *conn = self.connect().await?;
                script.invoke_async(conn).await?
            }
            result => result?,
        })
    }

    pub(super) async fn read(
        &self,
        conn: &MultiplexedConnection,
        last: &Cursor,
    ) -> Result<Vec<(Cursor, Vec<Command>)>> {
        // Bound each catch-up read while amortizing the two Redis round trips.
        // A cloned handle shares the socket but has its own response timeout.
        let mut reader = conn.clone();
        reader.set_response_timeout(REPLAY_TIMEOUT);
        let reply: Option<StreamReadReply> = cmd("XREAD")
            .arg("COUNT")
            .arg(16)
            .arg("BLOCK")
            .arg(500)
            .arg("STREAMS")
            .arg(&self.stream)
            .arg(format!("{}-0", last.seq))
            .query_async(&mut reader)
            .await?;
        let mut cursor = last.clone();
        let mut batches = Vec::new();
        for entry in reply.into_iter().flat_map(|r| r.keys).flat_map(|k| k.ids) {
            let seq = cursor.seq + 1;
            ensure!(
                entry.id == format!("{seq}-0")
                    && entry.get::<String>("parent").as_ref() == Some(&cursor.batch),
                "discontinuous HA history after {}",
                cursor.seq
            );
            let batch = entry.get("batch").context("missing batch ID")?;
            let Some(redis::Value::BulkString(data)) = entry.map.get("data") else {
                anyhow::bail!("missing batch payload");
            };
            let (commands, used): (Vec<Command>, _) =
                bincode::serde::decode_from_slice(data, bincode::config::standard())?;
            ensure!(
                used == data.len() && !commands.is_empty(),
                "invalid HA batch"
            );
            cursor = Cursor { seq, batch };
            batches.push((cursor.clone(), commands));
        }
        Ok(batches)
    }
}
