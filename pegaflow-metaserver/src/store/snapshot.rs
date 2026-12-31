//! A snapshot starts with a node dictionary. Each subsequent chunk contains
//! complete block records and can be installed in any order on a standby.
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use bincode::{borrow_decode_from_slice, config::standard, encode_into_std_write};
use dashmap::DashMap;
use rayon::prelude::*;

use super::{Arc, BlockHashStore, BlockKey, NodeRecord, OwnerRecord, Owners, Uuid};

const CHUNK_BYTES: usize = 1024 * 1024;
pub(crate) const WORKERS: usize = 8;

fn worker_pool() -> Result<rayon::ThreadPool> {
    Ok(rayon::ThreadPoolBuilder::new()
        .num_threads(WORKERS)
        .build()?)
}

impl BlockHashStore {
    pub(crate) fn freeze(&self, cancelled: impl Fn() -> bool + Sync) -> Result<Vec<Vec<u8>>> {
        let mut header = Vec::new();
        let mut nodes = HashMap::new();
        encode_into_std_write(
            (
                self.reconcile_needed.load(Ordering::Acquire),
                self.nodes.len(),
                self.blocks.len(),
            ),
            &mut header,
            standard(),
        )?;
        for node in &self.nodes {
            nodes.insert(node.key().clone(), nodes.len());
            let record = (
                node.key().as_ref(),
                node.node_id.as_bytes(),
                node.last_sequence,
                node.last_seen,
                node.idle_since,
            );
            encode_into_std_write(record, &mut header, standard())?;
        }
        let closed: Vec<_> = self
            .closed
            .iter()
            .map(|session| {
                let (node, id) = session.key();
                (node.clone(), *id.as_bytes(), *session)
            })
            .collect();
        encode_into_std_write(closed, &mut header, standard())?;

        let parts: Vec<Vec<Vec<u8>>> = worker_pool()?.install(|| {
            self.blocks
                .par_iter()
                .try_fold(Vec::new, |mut parts: Vec<Vec<u8>>, entry| -> Result<_> {
                    if parts.last().is_none_or(|chunk| chunk.len() >= CHUNK_BYTES) {
                        ensure!(!cancelled(), "snapshot cancelled");
                        parts.push(Vec::with_capacity(CHUNK_BYTES + 1024));
                    }
                    let chunk = parts.last_mut().context("missing snapshot chunk")?;
                    let key = entry.key();
                    encode_into_std_write(
                        (&key.namespace, &key.hash, entry.len()),
                        chunk,
                        standard(),
                    )?;
                    for owner in entry.value() {
                        let node = nodes
                            .get(&owner.node)
                            .context("snapshot owner without node")?;
                        // Takeovers leave old session IDs behind until reconciliation.
                        encode_into_std_write(
                            (node, owner.node_id.as_bytes(), owner.key_register_time),
                            chunk,
                            standard(),
                        )?;
                    }
                    Ok(parts)
                })
                .collect::<Result<_>>()
        })?;
        Ok(std::iter::once(header)
            .chain(parts.into_iter().flatten())
            .collect())
    }

    // Only after trimming has made the standby's whole index unusable.
    pub(crate) fn discard_stale_index(&self) -> Result<()> {
        worker_pool()?.install(|| {
            self.blocks.shards().par_iter().for_each(|shard| {
                *shard.write() = Default::default();
            });
        });
        self.nodes.clear();
        self.closed.clear();
        self.reconcile_needed.store(false, Ordering::Release);
        self.replace_counts([0; 5]);
        Ok(())
    }

    pub(crate) fn begin_restore(&self, mut data: &[u8]) -> Result<Restoring> {
        let ((reconcile, count, expected), used): ((bool, usize, usize), _) =
            borrow_decode_from_slice(data, standard())?;
        data = &data[used..];
        let mut nodes = Vec::with_capacity(count);
        for _ in 0..count {
            let ((node, id, last_sequence, last_seen, idle_since), used) =
                borrow_decode_from_slice(data, standard())?;
            data = &data[used..];
            nodes.push((
                node,
                NodeRecord {
                    node_id: Uuid::from_bytes(id),
                    last_sequence,
                    last_seen,
                    idle_since,
                },
            ));
        }
        let (closed, used) = borrow_decode_from_slice(data, standard())?;
        ensure!(used == data.len(), "trailing snapshot header");
        // Matching the destination's hasher and shard count lets us move the
        // completed tables into place without rehashing every key.
        let blocks = DashMap::with_capacity_and_hasher_and_shard_amount(
            expected,
            self.blocks.hasher().clone(),
            self.blocks.shards().len(),
        );
        Ok(Restoring {
            reconcile,
            nodes,
            closed,
            blocks,
            expected,
            counts: Default::default(),
        })
    }

    // The standby apply loop is the only writer. Failed downloads never touch it.
    pub(crate) fn install(&self, image: Restoring) -> Result<()> {
        ensure!(
            image.blocks.len() == image.expected,
            "incomplete snapshot index"
        );
        for (dst, src) in self
            .blocks
            .shards()
            .iter()
            .zip(image.blocks.into_shards().into_vec())
        {
            *dst.write() = src.into_inner().into_inner();
        }
        self.nodes.clear();
        for (node, record) in image.nodes {
            self.nodes.insert(node, record);
        }
        self.closed.clear();
        for (node, id, at) in image.closed {
            self.closed.insert((node, Uuid::from_bytes(id)), at);
        }
        self.reconcile_needed
            .store(image.reconcile, Ordering::Release);
        self.replace_counts(image.counts.map(AtomicU64::into_inner));
        Ok(())
    }

    fn replace_counts(&self, values: [u64; 5]) {
        let counts = &self.redundancy;
        for (dst, value) in [
            &counts.keys_1,
            &counts.keys_2,
            &counts.keys_3,
            &counts.keys_4plus,
            &counts.copies,
        ]
        .into_iter()
        .zip(values)
        {
            dst.store(value, Ordering::Relaxed);
        }
    }
}

pub(crate) struct Restoring {
    reconcile: bool,
    nodes: Vec<(Arc<str>, NodeRecord)>,
    closed: Vec<(Arc<str>, [u8; 16], Duration)>,
    blocks: DashMap<BlockKey, Owners>,
    expected: usize,
    counts: [AtomicU64; 5],
}

impl Restoring {
    pub(crate) fn decode(&self, mut data: &[u8]) -> Result<()> {
        let mut counts = [0u64; 5];
        while !data.is_empty() {
            let ((ns, hash, count), used): ((String, Vec<u8>, usize), _) =
                borrow_decode_from_slice(data, standard())?;
            data = &data[used..];
            ensure!(
                count > 0 && count <= self.nodes.len(),
                "invalid snapshot owner count"
            );
            let mut owners = Owners::with_capacity(count);
            for _ in 0..count {
                let ((index, id, key_register_time), used) =
                    borrow_decode_from_slice(data, standard())?;
                data = &data[used..];
                let index: usize = index;
                let (node, _) = self.nodes.get(index).context("invalid snapshot node")?;
                owners.push(OwnerRecord {
                    node: node.clone(),
                    node_id: Uuid::from_bytes(id),
                    key_register_time,
                });
            }
            ensure!(
                self.blocks
                    .insert(BlockKey::new(ns, hash), owners)
                    .is_none(),
                "duplicate snapshot key"
            );
            counts[count.min(4) - 1] += 1;
            counts[4] += count as u64;
        }
        for (dst, value) in self.counts.iter().zip(counts) {
            dst.fetch_add(value, Ordering::Relaxed);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incomplete_image_leaves_the_live_index_untouched() -> Result<()> {
        let id = Uuid::new_v4();
        let src = BlockHashStore::new();
        src.heartbeat_node("a", id).unwrap();
        let hashes: Vec<_> = (0..=255).map(|n| vec![n; 8192]).collect();
        src.insert_hashes("ns", &hashes, "a", id).unwrap();
        let chunks = src.freeze(|| false)?;
        assert!(chunks.len() >= 3);
        let dest = BlockHashStore::new();
        dest.heartbeat_node("b", id).unwrap();
        dest.insert_hashes("ns", &[vec![1]], "b", id).unwrap();
        let partial = dest.begin_restore(&chunks[0])?;
        partial.decode(&chunks[1])?;
        assert!(dest.install(partial).is_err());
        assert_eq!(
            dest.query_prefix("ns", &[vec![1]])[0].nodes[0].as_ref(),
            "b"
        );
        dest.discard_stale_index()?;
        assert_eq!(dest.entry_count(), 0);
        assert_eq!(dest.node_counts(), (0, 0));
        let image = dest.begin_restore(&chunks[0])?;
        for chunk in chunks[1..].iter().rev() {
            image.decode(chunk)?;
        }
        dest.install(image)?;
        assert_eq!(dest.redundancy_snapshot(), src.redundancy_snapshot());
        assert_eq!(dest.query_prefix("ns", &hashes).len(), hashes.len());
        Ok(())
    }
}
