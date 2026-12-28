//! An untrimmed Stream per cluster. We assign N-0 IDs explicitly, starting
//! with a permanent format/configuration record at 1-0. XLEN must equal N.

use std::time::Duration;

use anyhow::{Context, Result, ensure};
use redis::aio::MultiplexedConnection;
use redis::streams::{StreamRangeReply, StreamReadReply};
use redis::{AsyncConnectionConfig, Client, cmd};
use uuid::Uuid;

use crate::store::StoreConfig;
use crate::store::command::Command;

pub(super) const TTL: Duration = Duration::from_secs(3);
const IO_TIMEOUT: Duration = Duration::from_secs(1);
const REPLAY_TIMEOUT: Duration = Duration::from_secs(10);

const INIT: &str = r#"
if redis.call('EXISTS', KEYS[1], KEYS[2]) ~= 0 then
    return redis.error_reply('cluster already exists')
end
return redis.call('XADD', KEYS[1], '1-0', 'batch', ARGV[1], 'config', ARGV[2])
"#;

// The lease and log share a Redis hash slot. Checking the first record also
// prevents XADD from silently recreating a lost stream under an old lease.
const WRITE: &str = r#"
local stream, lease = KEYS[1], KEYS[2]
local op, history, token = ARGV[1], ARGV[2], ARGV[3]
local first = redis.call('XRANGE', stream, '1-0', '1-0')
if not first[1] or first[1][2][2] ~= history then
    return redis.error_reply('missing or replaced history')
end
local owner = redis.call('GET', lease)
if op == 'acquire' then
    if owner then return owner end
    if redis.call('XLEN', stream) > tonumber(ARGV[5]) then return '' end
    local info = redis.call('XINFO', 'STREAM', stream)
    local fields = {}
    for i=1,#info,2 do fields[info[i]] = info[i+1] end
    local tail = fields['last-entry']
    if fields['last-generated-id'] ~= fields['length'] .. '-0' then
        return redis.error_reply('incomplete history')
    end
    if tail[1] ~= ARGV[5] .. '-0' or tail[2][2] ~= ARGV[6] then
        return redis.error_reply('divergent log tail')
    end
    redis.call('SET', lease, token, 'PX', ARGV[4])
    return token
end
if owner ~= token then return redis.error_reply('lease lost') end
if op == 'renew' then return redis.call('PEXPIRE', lease, ARGV[4]) end
if op == 'release' then return redis.call('DEL', lease) end

local prev, batch, payload = tonumber(ARGV[4]), ARGV[5], ARGV[6]
local id = (prev + 1) .. '-0'
local len = redis.call('XLEN', stream)
if len == prev + 1 then
    local entry = redis.call('XRANGE', stream, id, id)
    if entry[1] and entry[1][2][2] == batch then return 1 end
end
if len ~= prev then return redis.error_reply('unexpected predecessor') end
redis.call('XADD', stream, id, 'batch', batch, 'parent', ARGV[7], 'data', payload)
return 1
"#;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Cursor {
    pub(super) seq: u64,
    pub(super) batch: String,
}

impl Cursor {
    pub(super) fn next(&self) -> Self {
        Self {
            seq: self.seq + 1,
            batch: Uuid::new_v4().to_string(),
        }
    }
}

pub(super) struct RedisLog {
    client: Client,
    stream: String,
    lease: String,
    history: String,
}

impl RedisLog {
    pub(super) async fn open(
        url: &str,
        cluster: &str,
        config: StoreConfig,
        init: bool,
    ) -> Result<Self> {
        ensure!(
            !cluster.is_empty() && !cluster.contains(['{', '}']),
            "invalid HA cluster name"
        );
        if url.starts_with("rediss://") {
            let _ = rustls::crypto::ring::default_provider().install_default();
        }
        let mut log = Self {
            client: Client::open(url).map_err(|_| anyhow::anyhow!("invalid Redis endpoint"))?,
            stream: format!("pf:{{{cluster}}}:oplog"),
            lease: format!("pf:{{{cluster}}}:lease"),
            history: Uuid::new_v4().to_string(),
        };
        let mut conn = log.connect().await?;
        let format = format!(
            "v1:{}:{}:{}",
            config.node_stale_after.as_secs(),
            config.ttl.as_secs(),
            config.min_reclaimable_owner_count
        );
        if init {
            cmd("EVAL")
                .arg(INIT)
                .arg(2)
                .arg(&log.stream)
                .arg(&log.lease)
                .arg(&log.history)
                .arg(&format)
                .query_async::<String>(&mut conn)
                .await?;
        }
        let head: StreamRangeReply = cmd("XRANGE")
            .arg(&log.stream)
            .arg("1-0")
            .arg("1-0")
            .query_async(&mut conn)
            .await?;
        let first = head
            .ids
            .first()
            .context("missing HA history (use --ha-init for a new cluster only)")?;
        ensure!(
            first.get::<String>("config").as_ref() == Some(&format),
            "HA format or store configuration differs"
        );
        log.history = first.get("batch").context("invalid HA history")?;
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

    fn script(&self, op: &str, token: &str) -> redis::Cmd {
        let mut script = cmd("EVAL");
        script
            .arg(WRITE)
            .arg(2)
            .arg(&self.stream)
            .arg(&self.lease)
            .arg(op)
            .arg(&self.history)
            .arg(token);
        script
    }

    pub(super) async fn acquire(
        &self,
        conn: &mut MultiplexedConnection,
        token: &str,
        last: &Cursor,
    ) -> redis::RedisResult<String> {
        self.script("acquire", token)
            .arg(TTL.as_millis() as u64)
            .arg(last.seq)
            .arg(&last.batch)
            .query_async(conn)
            .await
    }

    pub(super) async fn renew(
        &self,
        conn: &mut MultiplexedConnection,
        token: &str,
    ) -> redis::RedisResult<()> {
        self.script("renew", token)
            .arg(TTL.as_millis() as u64)
            .query_async(conn)
            .await
    }

    pub(super) async fn release(
        &self,
        conn: &mut MultiplexedConnection,
        token: &str,
    ) -> redis::RedisResult<()> {
        self.script("release", token).query_async(conn).await
    }

    pub(super) async fn append(
        &self,
        conn: &mut MultiplexedConnection,
        token: &str,
        last: &Cursor,
        next: &Cursor,
        commands: &[Command],
    ) -> Result<()> {
        let data = bincode::serde::encode_to_vec(commands, bincode::config::standard())?;
        let mut script = self.script("append", token);
        script
            .arg(last.seq)
            .arg(&next.batch)
            .arg(data)
            .arg(&last.batch);
        match script.query_async::<()>(conn).await {
            // Reuse the exact batch UUID. The script first checks for a lost
            // acknowledgement, and never appends over an unexpected tail.
            Err(e) if e.is_io_error() || e.is_timeout() => {
                *conn = self.connect().await?;
                script.query_async::<()>(conn).await?;
            }
            result => result?,
        }
        Ok(())
    }

    pub(super) async fn read(
        &self,
        conn: &MultiplexedConnection,
        last: &Cursor,
    ) -> Result<Vec<(Cursor, Vec<Command>)>> {
        // A single XREAD can block for 500ms and return four full appends.
        // A cloned handle shares the socket but has its own response timeout.
        let mut reader = conn.clone();
        reader.set_response_timeout(REPLAY_TIMEOUT);
        let reply: Option<StreamReadReply> = cmd("XREAD")
            .arg("COUNT")
            .arg(4)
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
