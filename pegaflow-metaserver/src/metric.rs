use opentelemetry::metrics::{Counter, Histogram, ObservableGauge};
use opentelemetry::{KeyValue, global};
use std::sync::{Arc, LazyLock, OnceLock};
use std::time::{Duration, Instant};
use tonic::Status;

use crate::backup::pairing;
use crate::ha::Metadata;
use crate::store::{BlockHashStore, SweepStats};

// ---------------------------------------------------------------------------
// Store gauges
// ---------------------------------------------------------------------------

struct StoreGaugeHandles {
    _entries: ObservableGauge<u64>,
    _owners: ObservableGauge<u64>,
    _nodes: ObservableGauge<u64>,
    _redundancy: ObservableGauge<u64>,
    _redundancy_avg: ObservableGauge<f64>,
}

static STORE_GAUGES: OnceLock<StoreGaugeHandles> = OnceLock::new();

/// Register observable gauges backed by the given store.
pub fn register_store_gauges(store: &Arc<BlockHashStore>) {
    let s = Arc::clone(store);
    STORE_GAUGES.get_or_init(|| {
        let meter = global::meter("pegaflow_metaserver");
        let entries_store = Arc::clone(&s);
        let entries = meter
            .u64_observable_gauge("pegaflow_metaserver_store_entries")
            .with_description("Number of unique block keys in the store")
            .with_callback(move |observer| {
                observer.observe(entries_store.entry_count(), &[]);
            })
            .build();
        let owners_store = Arc::clone(&s);
        let owners = meter
            .u64_observable_gauge("pegaflow_metaserver_block_owners")
            .with_description("Number of node ownership records across all block keys")
            .with_callback(move |observer| {
                observer.observe(owners_store.owner_count(), &[]);
            })
            .build();
        let nodes_store = Arc::clone(&s);
        let nodes = meter
            .u64_observable_gauge("pegaflow_metaserver_nodes")
            .with_description("Number of registered nodes by liveness state")
            .with_callback(move |observer| {
                let (active, stale) = nodes_store.node_counts();
                observer.observe(active, &[KeyValue::new("state", "active")]);
                observer.observe(stale, &[KeyValue::new("state", "stale")]);
            })
            .build();
        let redundancy_store = Arc::clone(&s);
        let redundancy = meter
            .u64_observable_gauge("pegaflow_metaserver_block_redundancy")
            .with_description(
                "Block keys by stored owner count; stale and old sessions count until cleanup",
            )
            .with_callback(move |observer| {
                let snap = redundancy_store.redundancy_snapshot();
                observer.observe(snap.keys_1, &[KeyValue::new("owners", "1")]);
                observer.observe(snap.keys_2, &[KeyValue::new("owners", "2")]);
                observer.observe(snap.keys_3, &[KeyValue::new("owners", "3")]);
                observer.observe(snap.keys_4plus, &[KeyValue::new("owners", ">=4")]);
            })
            .build();
        let redundancy_avg_store = Arc::clone(&s);
        let redundancy_avg = meter
            .f64_observable_gauge("pegaflow_metaserver_block_redundancy_avg")
            .with_description(
                "Average stored owners per block key; stale and old sessions count until cleanup",
            )
            .with_callback(move |observer| {
                let snap = redundancy_avg_store.redundancy_snapshot();
                let keys = snap.keys_1 + snap.keys_2 + snap.keys_3 + snap.keys_4plus;
                let avg = if keys == 0 {
                    0.0
                } else {
                    snap.copies as f64 / keys as f64
                };
                observer.observe(avg, &[]);
            })
            .build();
        StoreGaugeHandles {
            _entries: entries,
            _owners: owners,
            _nodes: nodes,
            _redundancy: redundancy,
            _redundancy_avg: redundancy_avg,
        }
    });
}

// ---------------------------------------------------------------------------
// Decode backup gauges (roles, pairing topology, queued candidates)
// ---------------------------------------------------------------------------

struct BackupGaugeHandles {
    _nodes: ObservableGauge<u64>,
    _pairs: ObservableGauge<u64>,
    _candidates: ObservableGauge<u64>,
}

static BACKUP_GAUGES: OnceLock<BackupGaugeHandles> = OnceLock::new();

/// Register gauges describing backup roles, the current source→target
/// pairing, and queued candidates. Labels are node addresses, bounded by
/// cluster size.
pub(crate) fn register_backup_gauges(meta: &Arc<Metadata>, delay: Duration) {
    BACKUP_GAUGES.get_or_init(|| {
        let meter = global::meter("pegaflow_metaserver");
        let nodes_store = Arc::clone(&meta.store);
        let nodes = meter
            .u64_observable_gauge("pegaflow_metaserver_backup_nodes")
            .with_description("Live nodes by backup role (role=source|target)")
            .with_callback(move |observer| {
                let roles = nodes_store.node_roles(delay);
                observer.observe(
                    roles.sources.len() as u64,
                    &[KeyValue::new("role", "source")],
                );
                observer.observe(
                    roles.targets.len() as u64,
                    &[KeyValue::new("role", "target")],
                );
            })
            .build();
        let pairs_store = Arc::clone(&meta.store);
        let pairs = meter
            .u64_observable_gauge("pegaflow_metaserver_backup_pair")
            .with_description("Current backup pairing; one series per source/target pair")
            .with_callback(move |observer| {
                let roles = pairs_store.node_roles(delay);
                for (source, target) in pairing(&roles.sources, &roles.targets) {
                    observer.observe(
                        1,
                        &[
                            KeyValue::new("source", source.to_string()),
                            KeyValue::new("target", target.to_string()),
                        ],
                    );
                }
            })
            .build();
        let meta = Arc::downgrade(meta);
        let candidates = meter
            .u64_observable_gauge("pegaflow_metaserver_backup_candidates")
            .with_description("Queued backup candidate blocks across all sources")
            .with_callback(move |observer| {
                let count = meta
                    .upgrade()
                    .and_then(|meta| {
                        meta.read(|planner| Ok(planner.map_or(0, |p| p.queued_candidates())))
                            .ok()
                    })
                    .unwrap_or(0);
                observer.observe(count, &[]);
            })
            .build();
        BackupGaugeHandles {
            _nodes: nodes,
            _pairs: pairs,
            _candidates: candidates,
        }
    });
}

// ---------------------------------------------------------------------------
// Node lifecycle sweep counters
// ---------------------------------------------------------------------------

struct SweepMetrics {
    removed_owners: Counter<u64>,
    removed_keys: Counter<u64>,
    removed_nodes: Counter<u64>,
}

static SWEEP_METRICS: LazyLock<SweepMetrics> = LazyLock::new(|| {
    let meter = global::meter("pegaflow_metaserver");
    SweepMetrics {
        removed_owners: meter
            .u64_counter("pegaflow_metaserver_sweep_removed_owners")
            .with_description("Total node ownership records removed by lifecycle sweep")
            .build(),
        removed_keys: meter
            .u64_counter("pegaflow_metaserver_sweep_removed_keys")
            .with_description("Total block keys removed by lifecycle sweep")
            .build(),
        removed_nodes: meter
            .u64_counter("pegaflow_metaserver_sweep_removed_nodes")
            .with_description("Total node records removed by lifecycle sweep")
            .build(),
    }
});

pub fn record_sweep(stats: SweepStats) {
    SWEEP_METRICS
        .removed_owners
        .add(stats.removed_owners as u64, &[]);
    SWEEP_METRICS
        .removed_keys
        .add(stats.removed_keys as u64, &[]);
    SWEEP_METRICS
        .removed_nodes
        .add(stats.removed_nodes as u64, &[]);
}

// ---------------------------------------------------------------------------
// RPC metrics
// ---------------------------------------------------------------------------

struct RpcMetrics {
    request_count: Counter<u64>,
    request_duration: Histogram<f64>,
}

impl RpcMetrics {
    fn new() -> Self {
        let meter = global::meter("pegaflow_metaserver_rpc");
        let request_count = meter
            .u64_counter("pegaflow_metaserver_rpc_requests")
            .with_description("Total RPC requests handled by pegaflow metaserver")
            .build();
        let request_duration = meter
            .f64_histogram("pegaflow_metaserver_rpc_duration")
            .with_description("RPC latency in seconds")
            .with_unit("s")
            .with_boundaries(
                [
                    0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0,
                ]
                .into(),
            )
            .build();
        Self {
            request_count,
            request_duration,
        }
    }

    fn record(&self, method: &'static str, status: &str, duration: f64) {
        let labels = [
            KeyValue::new("method", method.to_string()),
            KeyValue::new("status", status.to_string()),
        ];
        self.request_count.add(1, &labels);
        self.request_duration.record(duration, &labels);
    }
}

static RPC_METRICS: LazyLock<RpcMetrics> = LazyLock::new(RpcMetrics::new);

pub fn record_rpc_result<T>(method: &'static str, result: &Result<T, Status>, start: Instant) {
    let status = match result {
        Ok(_) => "ok".to_string(),
        Err(status) => status.code().to_string(),
    };
    let duration = start.elapsed().as_secs_f64();
    RPC_METRICS.record(method, &status, duration);
}

pub(crate) fn record_batch_size(method: &'static str, count: usize) {
    static HASHES: LazyLock<Histogram<u64>> = LazyLock::new(|| {
        global::meter("pegaflow_metaserver_rpc")
            .u64_histogram("pegaflow_metaserver_rpc_batch_hashes")
            .with_description(
                "Block hashes received per insert or remove RPC after client coalescing",
            )
            .with_boundaries(vec![
                1., 3., 7., 15., 31., 63., 127., 255., 511., 1023., 2047., 4095., 8191., 16384.,
            ])
            .build()
    });
    HASHES.record(count as u64, &[KeyValue::new("method", method)]);
}

pub(crate) struct ReplicationMetrics {
    pub(crate) batch_size: Histogram<u64>,
    pub(crate) append_time: Histogram<f64>,
    pub(crate) tail: opentelemetry::metrics::Gauge<u64>,
    pub(crate) retained: opentelemetry::metrics::Gauge<u64>,
    pub(crate) snapshot: opentelemetry::metrics::Gauge<u64>,
    pub(crate) applied: opentelemetry::metrics::Gauge<u64>,
}

pub(crate) static REPLICATION: LazyLock<ReplicationMetrics> = LazyLock::new(|| {
    let meter = global::meter("pegaflow_metaserver_ha");
    ReplicationMetrics {
        batch_size: meter
            .u64_histogram("pegaflow_metaserver_oplog_batch_commands")
            .with_description("Commands per committed Redis entry")
            .with_boundaries(vec![1., 2., 4., 8., 16., 32., 64., 128.])
            .build(),
        append_time: meter
            .f64_histogram("pegaflow_metaserver_oplog_append_duration")
            .with_description("Time to encode and confirm a Redis append")
            .with_unit("s")
            .with_boundaries(vec![
                0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5, 1.0, 2.0,
            ])
            .build(),
        tail: meter
            .u64_gauge("pegaflow_metaserver_oplog_tail_sequence")
            .build(),
        retained: meter
            .u64_gauge("pegaflow_metaserver_oplog_estimated_bytes")
            .build(),
        snapshot: meter
            .u64_gauge("pegaflow_metaserver_snapshot_sequence")
            .build(),
        applied: meter
            .u64_gauge("pegaflow_metaserver_oplog_applied_sequence")
            .with_description("Sequence of the last fully applied Redis entry")
            .build(),
    }
});
