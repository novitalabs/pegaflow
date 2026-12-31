//! Replayable mutations of the metadata directory. Backup candidates and
//! dispatch cursors stay in the local planner.

use std::time::Duration;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::{BlockHashStore, MANUAL_CLEANUP_AGE_SECS, StoreError, SweepStats, timestamp};

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Command {
    pub(crate) at: Duration,
    pub(crate) change: Change,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum Change {
    Heartbeat {
        node: String,
        node_id: Uuid,
        has_instance: bool,
    },
    Insert {
        namespace: String,
        hashes: Vec<Vec<u8>>,
        sequence: u64,
        node: String,
        node_id: Uuid,
    },
    Remove {
        namespace: String,
        hashes: Vec<Vec<u8>>,
        sequence: u64,
        node: String,
        node_id: Uuid,
    },
    Unregister {
        node: String,
        node_id: Uuid,
    },
    Sweep,
    Cleanup,
    Clear,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Reply {
    pub(crate) inserted_count: usize,
    pub(crate) reclaimable_hashes: Vec<Vec<u8>>,
    pub(crate) stats: SweepStats,
}

impl Command {
    pub(crate) fn new(change: Change) -> Self {
        Self {
            at: timestamp(),
            change,
        }
    }
}

impl BlockHashStore {
    pub(crate) fn submit(&self, change: Change) -> Result<Reply, StoreError> {
        self.apply(Command::new(change))
    }

    // Replay uses the supplied order and time. Standalone submissions retain
    // the store's existing per-shard concurrency.
    pub(crate) fn apply(&self, command: Command) -> Result<Reply, StoreError> {
        let Command { at, change } = command;
        let mut reply = Reply::default();
        match change {
            Change::Heartbeat {
                node,
                node_id,
                has_instance,
            } => {
                self.heartbeat_node_at(&node, node_id, Some(has_instance), at)?;
            }
            Change::Insert {
                namespace,
                hashes,
                sequence,
                node,
                node_id,
            } => {
                if !self.begin_write(&node, node_id, sequence, at)? {
                    return Ok(reply);
                }
                reply.reclaimable_hashes =
                    self.insert_hashes_at(&namespace, &hashes, &node, node_id, sequence, at)?;
                reply.inserted_count = hashes.len();
            }
            Change::Remove {
                namespace,
                hashes,
                sequence,
                node,
                node_id,
            } => {
                if !self.begin_write(&node, node_id, sequence, at)? {
                    return Ok(reply);
                }
                reply.stats.removed_owners =
                    self.remove_hashes_at(&namespace, &hashes, &node, node_id, sequence)?;
            }
            Change::Unregister { node, node_id } => {
                reply.stats.removed_owners = self.unregister_node_at(&node, node_id, at)?;
            }
            Change::Sweep => reply.stats = self.sweep_expired_at(at),
            Change::Cleanup => {
                reply.stats = self
                    .remove_owners_older_than_at(Duration::from_secs(MANUAL_CLEANUP_AGE_SECS), at);
            }
            Change::Clear => reply.stats = self.clear_blocks(),
        }
        Ok(reply)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, atomic::Ordering};

    use super::*;
    use crate::store::StoreConfig;

    fn assert_same_state(live: &BlockHashStore, replay: &BlockHashStore) {
        assert_eq!(live.redundancy_snapshot(), replay.redundancy_snapshot());
        assert_eq!(
            live.reconcile_needed.load(Ordering::Acquire),
            replay.reconcile_needed.load(Ordering::Acquire)
        );
        assert_eq!(live.nodes.len(), replay.nodes.len());
        assert_eq!(live.closed.len(), replay.closed.len());
        for entry in &live.closed {
            assert_eq!(*entry, *replay.closed.get(entry.key()).unwrap());
        }
        for entry in &live.nodes {
            assert_eq!(
                entry.value(),
                replay.nodes.get(entry.key()).unwrap().value()
            );
        }
        assert_eq!(live.blocks.len(), replay.blocks.len());
        for entry in &live.blocks {
            assert_eq!(
                entry.value(),
                replay.blocks.get(entry.key()).unwrap().value()
            );
        }
    }

    #[test]
    fn replay_preserves_sessions_owners_and_replies() {
        let config = StoreConfig {
            min_reclaimable_owner_count: 2,
            ..StoreConfig::default()
        };
        let live = BlockHashStore::with_config(config);
        let replay = BlockHashStore::with_config(config);
        let apply = |secs, change| {
            // Fixed historical timestamps expose accidental reads of the local clock.
            let cmd = Command {
                at: Duration::from_secs(secs),
                change,
            };
            let codec = bincode::config::standard();
            let bytes = bincode::serde::encode_to_vec(&cmd, codec).unwrap();
            let result = live.apply(cmd);
            assert_eq!(
                replay.apply(bincode::serde::decode_from_slice(&bytes, codec).unwrap().0),
                result
            );
            assert_same_state(&live, &replay);
            result
        };
        let a = Uuid::from_u128(1);
        let b = Uuid::from_u128(2);
        let next = Uuid::from_u128(3);
        let heartbeat = |node: &str, node_id, has_instance| Change::Heartbeat {
            node: node.into(),
            node_id,
            has_instance,
        };
        let insert = |node: &str, node_id, sequence, hashes| Change::Insert {
            sequence,
            node: node.into(),
            node_id,
            namespace: "ns".into(),
            hashes,
        };
        apply(0, heartbeat("a", a, true)).unwrap();
        apply(0, insert("a", a, 1, vec![vec![1], vec![2]])).unwrap();
        apply(30, heartbeat("b", b, true)).unwrap();
        let reply = apply(30, insert("b", b, 1, vec![vec![1], vec![3]])).unwrap();
        assert_eq!(reply.reclaimable_hashes, [vec![1]]);
        assert_eq!(
            apply(30, heartbeat("a", next, false)),
            Err(StoreError::StaleSession)
        );
        apply(31, heartbeat("a", next, false)).unwrap();
        assert_eq!(
            apply(31, insert("a", a, 1, vec![vec![1]])),
            Err(StoreError::StaleSession)
        );

        let restore = || {
            let chunks = live.freeze(|| false).unwrap();
            replay.discard_stale_index().unwrap();
            let image = replay.begin_restore(&chunks[0]).unwrap();
            for chunk in chunks[1..].iter().rev() {
                image.decode(chunk).unwrap();
            }
            replay.install(image).unwrap();
            assert_same_state(&live, &replay);
        };
        restore();
        for store in [&live, &replay] {
            assert!(store.reconcile_needed.load(Ordering::Acquire));
            let keys = [vec![1], vec![2], vec![3]];
            let prefix = store.query_prefix_at("ns", &keys, Duration::from_secs(31));
            assert_eq!(prefix.len(), 1);
            assert_eq!(prefix[0].nodes, [Arc::<str>::from("b")]);
            let members = store.query_members_at("ns", &keys, Duration::from_secs(31));
            assert_eq!(
                members.iter().map(|(index, _)| *index).collect::<Vec<_>>(),
                [0, 2]
            );
        }

        // A retry after restoration must not refresh the owner or the session.
        let retry = apply(32, insert("b", b, 1, vec![vec![1], vec![3]])).unwrap();
        assert_eq!(retry, Reply::default());
        assert_eq!(
            live.nodes.get("b").unwrap().last_seen,
            Duration::from_secs(30)
        );

        // A new registration at the same address survives pending reconciliation.
        apply(32, insert("a", next, 1, vec![vec![1]])).unwrap();
        assert_eq!(apply(32, Change::Sweep).unwrap().stats.removed_owners, 1);
        assert!(!live.reconcile_needed.load(Ordering::Acquire));
        let remove = Change::Remove {
            sequence: 2,
            node: "b".into(),
            node_id: b,
            namespace: "ns".into(),
            hashes: vec![vec![1]],
        };
        assert_eq!(apply(33, remove).unwrap().stats.removed_owners, 1);
        // The previous insert was delayed until after its removal committed.
        apply(34, insert("b", b, 1, vec![vec![1], vec![3]])).unwrap();
        assert_eq!(live.owner_count(), 2);
        let unregister = Change::Unregister {
            node: "b".into(),
            node_id: b,
        };
        assert_eq!(apply(34, unregister).unwrap().stats.removed_owners, 1);
        assert_eq!(live.owner_count(), 1);
        restore();
        assert_eq!(
            apply(35, heartbeat("b", b, true)),
            Err(StoreError::StaleSession)
        );
        // Even after the replacement goes stale, the superseded session is closed.
        assert_eq!(
            apply(63, heartbeat("a", a, true)),
            Err(StoreError::StaleSession)
        );

        apply(210, heartbeat("a", next, false)).unwrap();
        let delay = Duration::from_secs(180);
        let roles = |secs| replay.node_roles_at(delay, Duration::from_secs(secs));
        assert!(!roles(210).is_target("a"));
        assert!(roles(211).is_target("a"));

        let stats = |secs, change| apply(secs, change).unwrap().stats;
        let cutoff = 32 + MANUAL_CLEANUP_AGE_SECS;
        assert!(stats(cutoff, Change::Cleanup).is_empty());
        assert_eq!(stats(cutoff + 1, Change::Cleanup).removed_keys, 1);
        apply(cutoff + 2, insert("a", next, 2, vec![vec![4]])).unwrap();
        assert_eq!(stats(cutoff + 2, Change::Clear).removed_keys, 1);
        let expiry = cutoff + 2 + config.ttl.as_secs();
        assert!(stats(expiry, Change::Sweep).is_empty());
        assert_eq!(stats(expiry + 1, Change::Sweep).removed_nodes, 1);
        assert!(live.closed.is_empty());
    }
}
