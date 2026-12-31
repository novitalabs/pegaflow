use super::*;
use crate::store::StoreConfig;
use tokio::time::{sleep, timeout};
use tonic::Code;

fn heartbeat(id: Uuid) -> Change {
    Change::Heartbeat {
        node: "a".into(),
        node_id: id,
        has_instance: true,
    }
}

fn insert(id: Uuid) -> Change {
    Change::Insert {
        sequence: 1,
        namespace: "ns".into(),
        node: "a".into(),
        node_id: id,
        hashes: vec![vec![1], vec![2]],
    }
}

#[tokio::test]
async fn ha_rejects_unusable_leader_addresses_before_opening_redis() {
    for addr in ["0.0.0.0:50056", "[::]:50056", "127.0.0.1:0"] {
        let result = Metadata::open(
            Arc::new(BlockHashStore::new()),
            "",
            "default",
            addr.parse().unwrap(),
            None,
        )
        .await;
        assert!(
            result.is_err_and(|e| e.to_string().contains("--addr")),
            "{addr}"
        );
    }
}

#[tokio::test]
async fn unpublished_expired_and_replaced_terms_cannot_serve() {
    let (state, leader) = watch::channel(Role::Standby);
    let meta = Metadata {
        store: Arc::new(BlockHashStore::new()),
        mode: Mode::Replicated(leader),
        shutdown: watch::channel(false).0,
    };
    let (queue, mut requests) = mpsc::channel(1);
    for term in [
        Role::Standby,
        Role::Primary(Leader::new(monotonic_now(), queue.clone(), None)),
    ] {
        state.send_replace(term);
        assert!(!meta.ready());
        assert_eq!(meta.read(|_| Ok(())).unwrap_err().code(), Code::Unavailable);
        assert_eq!(
            meta.submit(Change::Clear).await.unwrap_err().code(),
            Code::Unavailable
        );
    }
    let term = |queue| {
        Role::Primary(Leader::new(
            monotonic_now() + TTL,
            queue,
            Some(Duration::ZERO),
        ))
    };
    state.send_replace(term(queue));
    let old_planner = meta.access().unwrap().backup.unwrap();
    let (new_queue, _rx) = mpsc::channel(1);
    let (reply, ()) = tokio::join!(meta.submit(Change::Clear), async {
        let (_, tx) = requests.recv().await.unwrap();
        state.send_replace(term(new_queue));
        tx.send(Ok(Reply::default())).unwrap();
    });
    assert_eq!(reply.unwrap_err().code(), Code::Unavailable);
    // A late candidate report can no longer feed the newly elected term.
    old_planner.report(
        &meta.store,
        &old_planner.roles(&meta.store),
        "a",
        vec![crate::proto::engine::BackupCandidates {
            namespace: "ns".into(),
            block_hashes: vec![vec![1]],
            block_bytes: 16,
        }],
    );
    assert_eq!(old_planner.queued_candidates(), 1);
    assert_eq!(
        meta.access().unwrap().backup.unwrap().queued_candidates(),
        0
    );
    let result = meta.read(|_| {
        state.send_replace(Role::Standby);
        Ok(())
    });
    assert_eq!(result.unwrap_err().code(), Code::Unavailable);
    assert!(meta.healthy());
    drop(state);
    assert!(!meta.healthy());
}

fn endpoint() -> (String, String) {
    (
        std::env::var("PEGAFLOW_TEST_REDIS_URL").unwrap(),
        Uuid::new_v4().to_string(),
    )
}

async fn wait_for(condition: impl Fn() -> bool) {
    timeout(Duration::from_secs(6), async {
        while !condition() {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
#[ignore = "requires a disposable PEGAFLOW_TEST_REDIS_URL"]
async fn redis_fences_old_terms_and_rejects_incomplete_replay() -> Result<()> {
    let (url, name) = endpoint();
    let cfg = StoreConfig::default();
    let open = || RedisLog::open(&url, &name, cfg, 1 << 20);
    let (log, other_replica) = tokio::try_join!(open(), open())?;
    assert_eq!(log.start(), other_replica.start());
    let other = StoreConfig {
        ttl: cfg.ttl * 2,
        ..cfg
    };
    assert!(RedisLog::open(&url, &name, other, 1 << 20).await.is_err());

    let mut conn = log.connect().await?;
    let start = log.start();
    let first = start.next();
    let second = first.next();
    let third = second.next();
    assert_eq!(
        log.acquire(&mut conn, "old", &start, "http://test:50056")
            .await?
            .owner,
        "old"
    );
    assert_ne!(
        log.acquire(&mut conn, "new", &start, "http://test:50056")
            .await?
            .owner,
        "new"
    );
    let id = Uuid::new_v4();
    let registration = [Command::new(heartbeat(id)), Command::new(insert(id))];
    // Retrying the same batch after losing its response cannot double-append.
    for _ in 0..2 {
        log.append(&mut conn, "old", &start, &first, &registration)
            .await?;
    }
    assert!(
        log.append(&mut conn, "old", &start, &start.next(), &registration)
            .await
            .is_err()
    );
    redis::cmd("HSET")
        .arg(&log.pending)
        .arg("id")
        .arg("orphan")
        .query_async::<()>(&mut conn)
        .await?;
    for (owner, upload) in [("old", "replaced"), ("new", "orphan")] {
        assert!(
            snapshot::renew_claim(&log, &mut conn, owner, upload)
                .await
                .is_err()
        );
    }
    let mut ttl = redis::cmd("TTL");
    ttl.arg(&log.pending);
    assert_eq!(ttl.query_async::<i64>(&mut conn).await?, -1);
    snapshot::renew_claim(&log, &mut conn, "old", "orphan").await?;
    assert!(ttl.query_async::<i64>(&mut conn).await? > 50);
    log.release(&mut conn, "old").await?;
    assert_ne!(
        log.acquire(&mut conn, "new", &start, "http://test:50056")
            .await?
            .owner,
        "new"
    );
    assert_eq!(
        log.acquire(&mut conn, "new", &first, "http://test:50056")
            .await?
            .owner,
        "new"
    );
    assert!(
        !redis::cmd("EXISTS")
            .arg(&log.pending)
            .query_async::<bool>(&mut conn)
            .await?
    );
    assert!(log.renew(&mut conn, "old").await.is_err());
    assert!(log.release(&mut conn, "old").await.is_err());
    let clear = [Command::new(Change::Clear)];
    assert!(
        log.append(&mut conn, "old", &first, &second, &clear)
            .await
            .is_err()
    );
    log.append(&mut conn, "new", &first, &second, &clear)
        .await?;
    log.append(
        &mut conn,
        "new",
        &second,
        &third,
        &[Command::new(Change::Sweep)],
    )
    .await?;
    assert_eq!(log.read(&conn, &start).await?.len(), 3);
    log.release(&mut conn, "new").await?;
    let stream = format!("pf:{{{name}}}:oplog");
    redis::cmd("XDEL")
        .arg(&stream)
        .arg("3-0")
        .query_async::<()>(&mut conn)
        .await?;
    assert!(log.read(&conn, &first).await.is_err());
    assert!(open().await.is_err());
    assert!(
        log.acquire(&mut conn, "gap", &third, "http://test:50056")
            .await
            .is_err()
    );
    redis::cmd("DEL")
        .arg(stream)
        .query_async::<()>(&mut conn)
        .await?;
    assert!(open().await.is_err());
    assert!(
        log.acquire(&mut conn, "empty", &start, "http://test:50056")
            .await
            .is_err()
    );
    Ok(())
}

#[tokio::test]
#[ignore = "requires a disposable PEGAFLOW_TEST_REDIS_URL"]
async fn redis_commit_overlaps_apply_without_replying_early() -> Result<()> {
    let (url, name) = endpoint();
    let log = RedisLog::open(&url, &name, StoreConfig::default(), 1 << 20).await?;
    let mut conn = log.connect().await?;
    let start = log.start();
    assert_eq!(
        log.acquire(&mut conn, "test", &start, "http://test:50056")
            .await?
            .owner,
        "test"
    );

    // An oversized single RPC forces three batches without relying on scheduling.
    let id = Uuid::new_v4();
    let large = Change::Insert {
        sequence: 1,
        namespace: "x".repeat(BATCH_BYTES),
        node: "a".into(),
        node_id: id,
        hashes: vec![vec![1]],
    };
    let (queue, requests) = mpsc::channel(64);
    for _ in 0..61 {
        queue
            .try_send((Change::Clear, oneshot::channel().0))
            .unwrap();
    }
    let [registered, inserted, cleared] = [heartbeat(id), large, Change::Clear].map(|change| {
        let (tx, rx) = oneshot::channel();
        queue.try_send((change, tx)).unwrap();
        rx
    });
    drop(queue);
    let (tx, mut batches) = mpsc::channel(1);
    let writer = commit_loop(
        &log,
        log.connect().await?,
        "test",
        start.clone(),
        requests,
        tx,
    );
    let consumer = async {
        // Hold the first batch. Only the next one may reach Redis while we wait.
        let first = batches.recv().await.unwrap();
        assert_eq!(first.commands.len(), 62);
        wait_for(|| !batches.is_empty()).await;
        assert_eq!(log.read(&conn, &start).await?.len(), 2);
        assert!(registered.is_empty() && inserted.is_empty() && cleared.is_empty());

        let store = BlockHashStore::new();
        assert_eq!(first.apply(&store).seq, 2);
        registered.await?.unwrap();
        assert!(inserted.is_empty());
        assert_eq!(batches.recv().await.unwrap().apply(&store).seq, 3);
        inserted.await?.unwrap();
        assert_eq!(store.owner_count(), 1);
        assert!(cleared.is_empty());
        assert_eq!(batches.recv().await.unwrap().apply(&store).seq, 4);
        assert_eq!(cleared.await?.unwrap().stats.removed_owners, 1);
        Ok::<_, anyhow::Error>(())
    };
    tokio::try_join!(writer, consumer)?;
    Ok(())
}

#[tokio::test]
#[ignore = "requires a disposable PEGAFLOW_TEST_REDIS_URL"]
async fn redis_pipeline_replays_to_two_replicas_and_transfers_the_lease() -> Result<()> {
    let (url, name) = endpoint();
    let addr = "127.0.0.1:50056".parse()?;
    let open = || Metadata::open(Arc::new(BlockHashStore::new()), &url, &name, addr, None);
    let (a, task_a) = open().await?;
    wait_for(|| a.ready()).await;
    let id = Uuid::new_v4();
    let (b, task_b) = open().await?;
    let (c, task_c) = open().await?;
    let (h, rejected, valid) = tokio::join!(biased;
        a.submit(heartbeat(id)), a.submit(insert(Uuid::new_v4())), a.submit(insert(id))
    );
    h?;
    assert_eq!(rejected.unwrap_err().code(), Code::FailedPrecondition);
    valid?;
    assert_eq!(a.store.owner_count(), 2);
    wait_for(|| b.store.owner_count() == 2 && c.store.owner_count() == 2).await;
    assert_eq!(
        b.submit(Change::Clear).await.unwrap_err().code(),
        Code::Unavailable
    );
    let rejected = c.read(|_| Ok(())).unwrap_err();
    assert_eq!(rejected.code(), Code::Unavailable);
    let mut conn = redis::Client::open(url.as_str())?
        .get_multiplexed_async_connection()
        .await?;
    let key = pegaflow_common::grpc::metaserver_leader_key(&name).unwrap();
    let uri: String = redis::cmd("GET").arg(&key).query_async(&mut conn).await?;
    assert_eq!(uri, "http://127.0.0.1:50056");
    let reply = a
        .submit(Change::Remove {
            sequence: 2,
            node: "a".into(),
            node_id: id,
            namespace: "ns".into(),
            hashes: vec![vec![2]],
        })
        .await?;
    assert_eq!(reply.stats.removed_owners, 1);
    // A draining HTTP/2 connection may still own a Metadata handle on SIGTERM.
    a.shutdown.send_replace(true);
    task_a.await?;
    assert!(!a.ready());
    timeout(TTL / 2, wait_for(|| b.ready() || c.ready())).await?;
    assert_ne!(b.ready(), c.ready());
    let (primary, secondary) = if b.ready() { (b, c) } else { (c, b) };
    // A delayed insert from the previous primary cannot revive the removed hash.
    assert_eq!(primary.submit(insert(id)).await?, Reply::default());
    let members = primary.store.query_members("ns", &[vec![1], vec![2]]);
    assert_eq!(members.len(), 1);
    assert_eq!(members[0].0, 0);
    assert_eq!(primary.submit(Change::Clear).await?.stats.removed_owners, 1);
    wait_for(|| secondary.store.owner_count() == 0).await;
    drop((primary, secondary));
    task_b.await?;
    task_c.await?;
    assert!(
        !redis::cmd("EXISTS")
            .arg(key)
            .query_async::<bool>(&mut conn)
            .await?
    );
    Ok(())
}

#[tokio::test]
#[ignore = "requires a disposable PEGAFLOW_TEST_REDIS_URL"]
async fn snapshots_recover_after_trim_and_fall_back_to_previous() -> Result<()> {
    let (url, name) = endpoint();
    let log = RedisLog::open(&url, &name, StoreConfig::default(), 256).await?;
    let mut conn = log.connect().await?;
    let start = log.start();
    let predecessor = start.next();
    let initial = predecessor.next();
    let first = initial.next();
    let second = first.next();
    let id = Uuid::new_v4();
    let owner = "writer";
    let active = Arc::new(BlockHashStore::new());
    let mut cursor = start.clone();
    let mut generations = Vec::new();
    assert_eq!(
        log.acquire(&mut conn, owner, &cursor, "http://test:50056")
            .await?
            .owner,
        owner
    );
    for (next, commands) in [
        (&predecessor, vec![Command::new(Change::Clear)]),
        (&initial, vec![Command::new(heartbeat(id))]),
        (&first, vec![Command::new(insert(id))]),
        (
            &second,
            vec![Command::new(Change::Remove {
                sequence: 2,
                namespace: "ns".into(),
                node: "a".into(),
                node_id: id,
                hashes: vec![vec![2]],
            })],
        ),
    ] {
        assert!(
            log.append(&mut conn, owner, &cursor, next, &commands)
                .await?
        );
        for command in commands {
            active.apply(command).unwrap();
        }
        cursor = next.clone();
        let mut builder = snapshot::Builder::default();
        builder.tick(&log, &mut conn, &active, owner, next).await?;
        timeout(Duration::from_secs(2), async {
            while log
                .acquire(&mut conn, "observer", &start, "http://test:50056")
                .await
                .unwrap()
                .snapshot
                != next.seq
            {
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await?;
        generations.push(
            redis::cmd("HGET")
                .arg(&log.current)
                .arg("id")
                .query_async::<String>(&mut conn)
                .await?,
        );
    }
    // A download begun before publication can continue through one rotation.
    let mut previous = false;
    let rotated = snapshot::fetch_chunk(&log, &mut conn, &mut previous, &generations[2], 0).await?;
    assert!(previous);
    let expected: Vec<u8> = redis::cmd("HGET")
        .arg(&log.previous)
        .arg(0)
        .query_async(&mut conn)
        .await?;
    assert_eq!(rotated, expected);
    assert!(
        snapshot::fetch_chunk(&log, &mut conn, &mut previous, &generations[1], 0)
            .await
            .is_err()
    );
    // A damaged image field must not advance the trim cursor.
    redis::cmd("HSET")
        .arg(&log.previous)
        .arg("seq")
        .arg(second.seq)
        .query_async::<()>(&mut conn)
        .await?;
    log.renew(&mut conn, owner).await?;
    let floor = log
        .acquire(&mut conn, "observer", &start, "http://test:50056")
        .await?
        .floor;
    assert_eq!(floor, first.seq);
    assert!(initial.can_replay(floor));
    assert_eq!(log.read(&conn, &initial).await?[0].0, first);
    assert!(!predecessor.can_replay(floor));
    assert!(log.read(&conn, &predecessor).await.is_err());
    let empty = Arc::new(BlockHashStore::new());
    assert_eq!(
        snapshot::restore(&log, &mut conn, &empty, floor).await?,
        second
    );
    assert_eq!(empty.owner_count(), 1);
    let manifest: Vec<u8> = redis::cmd("HGET")
        .arg(&log.current)
        .arg("manifest")
        .query_async(&mut conn)
        .await?;
    // The manifest can pass CRC validation but still omit a block chunk.
    let header: Vec<u8> = redis::cmd("HGET")
        .arg(&log.current)
        .arg(0)
        .query_async(&mut conn)
        .await?;
    let mut incomplete = bincode::encode_to_vec(
        (
            &log.history,
            second.seq,
            &second.batch,
            vec![crc32fast::hash(&header)],
        ),
        bincode::config::standard(),
    )?;
    incomplete.extend_from_slice(&crc32fast::hash(&incomplete).to_le_bytes());
    let mut corrupt = manifest.clone();
    corrupt[40] ^= 1;
    for bad in [corrupt, incomplete] {
        redis::cmd("HSET")
            .arg(&log.current)
            .arg("manifest")
            .arg(bad)
            .query_async::<()>(&mut conn)
            .await?;
        assert_eq!(
            snapshot::restore(&log, &mut conn, &empty, floor).await?,
            first
        );
    }
    redis::cmd("HSET")
        .arg(&log.current)
        .arg("manifest")
        .arg(manifest)
        .arg(1)
        .arg("corrupt")
        .query_async::<()>(&mut conn)
        .await?;
    assert_eq!(
        snapshot::restore(&log, &mut conn, &empty, floor).await?,
        first
    );
    assert_eq!(empty.owner_count(), 2);
    log.release(&mut conn, owner).await?;
    let (cold, task) = Metadata::open(
        Arc::new(BlockHashStore::new()),
        &url,
        &name,
        "127.0.0.1:50056".parse()?,
        None,
    )
    .await?;
    wait_for(|| cold.ready()).await;
    let members = cold.store.query_members("ns", &[vec![1], vec![2]]);
    assert_eq!(members.len(), 1);
    assert_eq!(members[0].0, 0);
    drop(cold);
    task.await?;
    redis::cmd("DEL")
        .arg(&log.previous)
        .query_async::<()>(&mut conn)
        .await?;
    assert!(
        snapshot::restore(&log, &mut conn, &empty, floor)
            .await
            .is_err()
    );
    Ok(())
}

#[tokio::test]
#[ignore = "requires a disposable PEGAFLOW_TEST_REDIS_URL"]
async fn log_budget_recovers_when_standby_joins() -> Result<()> {
    let (url, name) = endpoint();
    let log = RedisLog::open(&url, &name, StoreConfig::default(), 32).await?;
    let addr = "127.0.0.1:50056".parse()?;
    let open = || Metadata::open(Arc::new(BlockHashStore::new()), &url, &name, addr, None);
    let (leader, task) = open().await?;
    wait_for(|| leader.ready()).await;
    let id = Uuid::new_v4();
    // Two entries fill the budget, but a single retained anchor fits.
    let mut conn = log.connect().await?;
    let meta = format!("pf:{{{name}}}:meta");
    leader.submit(heartbeat(id)).await?;
    let first_bytes: u64 = redis::cmd("HGET")
        .arg(&meta)
        .arg("bytes")
        .query_async(&mut conn)
        .await?;
    leader.submit(heartbeat(id)).await?;
    assert_eq!(
        leader.submit(insert(id)).await.unwrap_err().code(),
        Code::ResourceExhausted
    );
    assert!(leader.ready());
    let (standby, follow) = open().await?;
    timeout(Duration::from_secs(6), async {
        while log
            .acquire(&mut conn, "observer", &log.start(), "http://test:50056")
            .await
            .unwrap()
            .floor
            == 1
        {
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await?;
    let trimmed: u64 = redis::cmd("HGET")
        .arg(&meta)
        .arg("trimmed")
        .query_async(&mut conn)
        .await?;
    assert_eq!(trimmed, first_bytes);
    leader.submit(insert(id)).await?;
    wait_for(|| standby.store.owner_count() == 2).await;
    drop((leader, standby));
    task.await?;
    follow.await?;
    Ok(())
}
