//! Manual release gate. Requires a disposable Redis and the MetaServer binary.
//! See pegaflow-metaserver/README.md for parameters.
use std::env;
use std::net::TcpListener;
use std::process::{Child, Command};
use std::sync::Weak;
use std::time::{Duration, Instant};

use futures::StreamExt;
use pegaflow_proto::proto::engine::QueryPrefixBlocksRequest;
use tokio::time::{sleep, timeout};
use uuid::Uuid;

use super::{ClientError, MetaServerClient, MetaServerClientConfig, MetaServerDiscovery};

struct Server {
    addr: String,
    process: Child,
}

impl Server {
    fn start(cluster: Option<&str>) -> Self {
        let addr = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        let mut cmd = Command::new(env::var("PEGAFLOW_TEST_METASERVER").unwrap());
        cmd.env_remove("PEGAFLOW_METASERVER_REDIS_URL")
            .env("TOKIO_WORKER_THREADS", "8")
            .args(["--http-addr", "127.0.0.1:0", "--addr", &addr.to_string()]);
        if let Some(cluster) = cluster {
            cmd.env(
                "PEGAFLOW_METASERVER_REDIS_URL",
                env::var("PEGAFLOW_TEST_REDIS_URL").unwrap(),
            )
            .args(["--ha-cluster", cluster]);
        }
        Self {
            addr: format!("http://{addr}"),
            process: cmd.spawn().unwrap(),
        }
    }

    fn signal(&self, signal: libc::c_int) {
        let pid = self.process.id() as libc::pid_t;
        // SAFETY: The test owns this child and has not reaped it.
        assert_eq!(unsafe { libc::kill(pid, signal) }, 0);
        if signal == libc::SIGSTOP {
            // The first probe must start after all threads have stopped.
            let mut status = 0;
            // SAFETY: status is writable and pid identifies our child.
            let stopped = unsafe { libc::waitpid(pid, &mut status, libc::WUNTRACED) };
            assert_eq!(stopped, pid);
            assert!(libc::WIFSTOPPED(status));
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

fn hashes(start: usize, count: usize) -> Vec<Vec<u8>> {
    (start..start + count)
        .map(|i| i.to_le_bytes().repeat(32 / size_of::<usize>()))
        .collect()
}

async fn check(reader: &MetaServerClient, keys: &[Vec<u8>], expected: usize) {
    let result = reader.query_plan("ha", keys, "reader", true).await.unwrap();
    assert!(result.found.iter().copied().eq(0..expected as u32));
    assert!(result.segments.iter().all(|s| s.node == "writer"));
    assert_eq!(
        result
            .segments
            .iter()
            .map(|s| s.block_count as usize)
            .sum::<usize>(),
        expected
    );
}

async fn audit(reader: &MetaServerClient, keys: usize) {
    for i in (0..keys).step_by(4096) {
        let batch = hashes(i, (keys - i).min(4096));
        check(reader, &batch, batch.len()).await;
    }
    check(reader, &hashes(keys, 1), 0).await;
    println!("audited {keys} owners and one deletion");
}

fn report(name: &str, mut samples: Vec<u128>) {
    samples.sort_unstable();
    let n = samples.len();
    let p = |q: usize| samples[(n * q).div_ceil(100) - 1];
    println!(
        "{name} n={n} p50={} p95={} p99={} max={}",
        p(50usize),
        p(95),
        p(99),
        samples[n - 1]
    );
}

async fn load(
    writer: &MetaServerClient,
    reader: &MetaServerClient,
    observer: &MetaServerClient,
    keys: usize,
    seconds: usize,
) {
    let start = Instant::now();
    // Drive a fixed trace independently of log acknowledgement latency.
    let (tx, rx) = tokio::sync::mpsc::channel(512);
    let writes = async move {
        let mut enqueue = Vec::new();
        let mut tick = tokio::time::interval(Duration::from_millis(5));
        for i in 0..seconds * 200 {
            tick.tick().await;
            let first = keys + 1_000_000 + i * 256;
            let batch = hashes(first, 256);
            let t = Instant::now();
            writer.try_register_namespace("ha".into(), batch);
            enqueue.push(t.elapsed().as_nanos());
            tx.try_send((t, first))
                .expect("visibility verifier fell behind");
        }
        report("enqueue_ns", enqueue);
    };
    let verify = async {
        // A slow verification RPC must not serialize later observations.
        let mut checks = tokio_stream::wrappers::ReceiverStream::new(rx)
            .map(|(t, first)| async move {
                let queued = t.elapsed();
                let batch = hashes(first, 256);
                writer.flush().await;
                let flushed = t.elapsed();
                check(observer, &batch, 256).await;
                let visible = t.elapsed();
                writer.try_unregister(batch.into_iter().map(|k| ("ha".into(), k)).collect());
                writer.flush().await;
                check(observer, &hashes(first, 256), 0).await;
                (queued, flushed, visible)
            })
            .buffer_unordered(16);
        let mut queue = Vec::new();
        let mut flush = Vec::new();
        let mut seen = Vec::new();
        while let Some((queued, flushed, visible)) = checks.next().await {
            queue.push(queued.as_micros());
            flush.push(flushed.as_micros());
            seen.push(visible.as_micros());
        }
        report("verifier_queue_us", queue);
        report("flush_us", flush);
        report("visible_us", seen);
    };
    let queries = async {
        let mut latency = vec![];
        let mut tick = tokio::time::interval(Duration::from_millis(1));
        for i in 0..seconds * 1000 {
            tick.tick().await;
            let batch = hashes(i * 64 % (keys - 64), 64);
            let t = Instant::now();
            let result = reader
                .query_plan("ha", &batch, "reader", false)
                .await
                .unwrap();
            latency.push(t.elapsed().as_micros());
            assert_eq!(result.segments[0].block_count, 64);
        }
        report("prefix_us", latency);
    };
    tokio::join!(writes, verify, queries);
    println!("load elapsed {:?}", start.elapsed());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
#[ignore = "manual HA load and failover gate with disposable Redis"]
async fn metaserver_ha_stress() {
    let param = |name, default| env::var(name).map_or(default, |s| s.parse::<usize>().unwrap());
    let keys = param("HA_KEYS", 1_000_000);
    let rounds = param("HA_ROUNDS", 30);
    let seconds = param("HA_SECONDS", 15);
    assert!(keys > 64 && seconds > 0);
    let cluster = Uuid::new_v4().to_string();
    let ha = rounds > 0;
    let name = ha.then_some(cluster.as_str());
    let mut servers: Vec<_> = (0..if ha { 3 } else { 1 })
        .map(|_| Server::start(name))
        .collect();
    sleep(Duration::from_millis(500)).await;
    let discovery = if ha {
        let url = env::var("HA_DISCOVERY_URL")
            .or_else(|_| env::var("PEGAFLOW_TEST_REDIS_URL"))
            .unwrap();
        MetaServerDiscovery::redis(&url, &cluster).unwrap()
    } else {
        MetaServerDiscovery::Static(servers[0].addr.clone())
    };
    let client = |node: &str| {
        MetaServerClient::new(
            MetaServerClientConfig::new(discovery.clone(), node.into()),
            Weak::new(),
        )
    };
    let (writer, reader) = (client("writer"), client("reader"));
    timeout(Duration::from_secs(5), writer.leader.wait())
        .await
        .unwrap();
    timeout(Duration::from_secs(5), reader.leader.wait())
        .await
        .unwrap();
    // Use a short snapshot interval only in this run's private namespace.
    let redis = if ha {
        let mut conn = redis::Client::open(env::var("PEGAFLOW_TEST_REDIS_URL").unwrap())
            .unwrap()
            .get_multiplexed_async_connection()
            .await
            .unwrap();
        redis::cmd("HSET")
            .arg(format!("pf:{{{cluster}}}:meta"))
            .arg("interval")
            .arg(param("HA_MIB", 16).max(1) << 20)
            .query_async::<()>(&mut conn)
            .await
            .unwrap();
        Some(conn)
    } else {
        None
    };
    let begin = Instant::now();
    for i in (0..=keys).step_by(16384) {
        writer.try_register_namespace("ha".into(), hashes(i, (keys + 1 - i).min(16384)));
        writer.flush().await;
    }
    println!("loaded {keys} in {:?} HA={ha}", begin.elapsed());
    writer.try_unregister(vec![("ha".into(), hashes(keys, 1).pop().unwrap())]);
    writer.flush().await;
    audit(&reader, keys).await;
    let observer = client("observer");
    timeout(Duration::from_secs(5), observer.leader.wait())
        .await
        .unwrap();
    println!("steady_start cluster={cluster}");
    load(&writer, &reader, &observer, keys, seconds).await;
    let Some(mut redis) = redis else { return };
    timeout(Duration::from_secs(300), async {
        loop {
            let floor = redis::cmd("HGET")
                .arg(format!("pf:{{{cluster}}}:meta"))
                .arg("floor")
                .query_async::<u64>(&mut redis)
                .await
                .unwrap();
            if floor > 1 {
                println!("trimmed floor={floor}");
                break;
            }
            sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .expect("no log trim, lower HA_MIB or increase HA_SECONDS");
    let mut recovery = vec![];
    let mut no_leader = vec![];
    let mut attempted = 0;
    let mut delivered = 0;
    let probe = vec![hashes(0, 1).pop().unwrap(), hashes(keys, 1).pop().unwrap()];
    for round in 0..rounds {
        let leader = reader.leader.wait().await;
        let old = servers.iter_mut().find(|s| s.addr == leader.addr).unwrap();
        let start = Instant::now();
        let kill = round + 1 == rounds;
        if kill {
            old.process.kill().unwrap();
            old.process.wait().unwrap();
        } else {
            old.signal(libc::SIGSTOP);
        }
        // Keep the real asynchronous uploader busy throughout the outage.
        let first = keys + 2048 + attempted;
        let traffic = async {
            loop {
                writer.try_register_namespace("ha".into(), hashes(keys + 2048 + attempted, 1));
                attempted += 1;
                sleep(Duration::from_millis(5)).await;
            }
        };
        let probe_leader = timeout(Duration::from_secs(10), async {
            loop {
                let call = Instant::now();
                match reader.query_plan("ha", &probe, "reader", true).await {
                    Ok(r) => break r,
                    Err(ClientError::NoLeader) => no_leader.push(call.elapsed().as_nanos()),
                    Err(ClientError::RpcFailed(_)) => {}
                }
                sleep(Duration::from_millis(25)).await;
            }
        });
        let response = tokio::select! {
            result = probe_leader => result.unwrap(),
            _ = traffic => unreachable!(),
        };
        assert_eq!(response.found, [0]);
        assert_eq!(response.segments[0].node, "writer");
        assert_ne!(leader.addr, reader.leader.wait().await.addr);
        recovery.push(start.elapsed().as_millis());
        println!("round {round} recovery_ms={}", recovery.last().unwrap());
        if !kill {
            old.signal(libc::SIGCONT);
            let request = QueryPrefixBlocksRequest {
                namespace: "ha".into(),
                block_hashes: probe.clone(),
                ..Default::default()
            };
            let rejected = timeout(
                Duration::from_secs(1),
                leader.client.clone().query_prefix_blocks(request),
            )
            .await
            .unwrap()
            .unwrap_err();
            assert_eq!(rejected.code(), tonic::Code::Unavailable);
        }
        writer.flush().await;
        let sent = hashes(first, keys + 2048 + attempted - first);
        let result = reader
            .query_plan("ha", &sent, "reader", true)
            .await
            .unwrap();
        delivered += result.found.len();
        println!(
            "window round={round} sent={} visible={}",
            sent.len(),
            result.found.len()
        );
        let update = hashes(keys + 1024 + round, 1);
        writer.try_register_namespace("ha".into(), update.clone());
        writer.flush().await;
        check(&reader, &update, 1).await;
        sleep(Duration::from_millis(550)).await;
    }
    println!("unconfirmed_during_failover attempted={attempted} visible={delivered}");
    report("recovery_ms", recovery);
    if !no_leader.is_empty() {
        report("no_leader_ns", no_leader);
    }
    let markers = hashes(keys + 1024, rounds);
    check(&reader, &markers, rounds).await;
    audit(&reader, keys).await;
    drop(servers);
    let start = Instant::now();
    let _cold = Server::start(name);
    let fresh = client("fresh");
    timeout(Duration::from_secs(300), fresh.leader.wait())
        .await
        .unwrap();
    println!("cold_ms={}", start.elapsed().as_millis());
    // After a long restart the writer may need to refresh its session first.
    timeout(Duration::from_secs(30), async {
        loop {
            if let Ok(reply) = fresh.query_plan("ha", &probe, "fresh", true).await
                && reply.found == [0]
                && reply.segments[0].node == "writer"
            {
                break;
            }
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    println!("cold_data_ms={}", start.elapsed().as_millis());
    audit(&fresh, keys).await;
    check(&fresh, &markers, rounds).await;
}
