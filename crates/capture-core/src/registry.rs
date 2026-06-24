use std::collections::BTreeMap;

/// The kind of memory pool an allocation came from. Used to prioritise / filter
/// what gets snapshotted (device-global buffers are the interesting inputs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolKind {
    DeviceGlobal,
    HostCoarse,
    HostFine,
    Other,
}

/// A live device allocation tracked by intercepting the memory-pool API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocInfo {
    pub base: u64,
    pub size: u64,
    pub kind: PoolKind,
}

impl AllocInfo {
    #[inline]
    pub fn contains(&self, va: u64) -> bool {
        va >= self.base && va < self.base.saturating_add(self.size)
    }
}

/// An interval map of live allocations keyed by base address, supporting O(log n)
/// "which allocation owns this address" lookups.
#[derive(Default)]
pub struct AllocRegistry {
    map: BTreeMap<u64, AllocInfo>,
}

impl AllocRegistry {
    pub fn insert(&mut self, info: AllocInfo) {
        self.map.insert(info.base, info);
    }

    pub fn remove(&mut self, base: u64) -> Option<AllocInfo> {
        self.map.remove(&base)
    }

    /// Find the allocation that contains `va`, if any.
    pub fn find(&self, va: u64) -> Option<AllocInfo> {
        // Greatest base <= va.
        self.map
            .range(..=va)
            .next_back()
            .map(|(_, info)| *info)
            .filter(|info| info.contains(va))
    }

    pub fn iter(&self) -> impl Iterator<Item = &AllocInfo> {
        self.map.values()
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn live_bytes(&self) -> u64 {
        self.map.values().map(|a| a.size).sum()
    }
}

/// Scan a kernarg blob for 8-byte values that point into live allocations.
///
/// AMD kernarg pointers are 8-byte aligned, so we step by 8. Each distinct
/// owning allocation is returned once (deduped by base address), preserving the
/// order in which pointers were first seen.
pub fn scan_kernarg_pointers(kernarg: &[u8], registry: &AllocRegistry) -> Vec<AllocInfo> {
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + 8 <= kernarg.len() {
        let val = u64::from_le_bytes(kernarg[off..off + 8].try_into().unwrap());
        if let Some(info) = registry.find(val) {
            if seen.insert(info.base) {
                out.push(info);
            }
        }
        off += 8;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reg() -> AllocRegistry {
        let mut r = AllocRegistry::default();
        r.insert(AllocInfo { base: 0x1000, size: 0x1000, kind: PoolKind::DeviceGlobal });
        r.insert(AllocInfo { base: 0x8000, size: 0x2000, kind: PoolKind::DeviceGlobal });
        r
    }

    #[test]
    fn range_lookup() {
        let r = reg();
        assert_eq!(r.find(0x1000).map(|a| a.base), Some(0x1000));
        assert_eq!(r.find(0x1fff).map(|a| a.base), Some(0x1000));
        assert_eq!(r.find(0x2000), None);
        assert_eq!(r.find(0x8500).map(|a| a.base), Some(0x8000));
    }

    #[test]
    fn kernarg_scan_finds_pointers() {
        let r = reg();
        let mut kernarg = Vec::new();
        kernarg.extend_from_slice(&0x1100u64.to_le_bytes()); // -> 0x1000 alloc
        kernarg.extend_from_slice(&42u64.to_le_bytes()); // scalar, not a pointer
        kernarg.extend_from_slice(&0x8000u64.to_le_bytes()); // -> 0x8000 alloc
        kernarg.extend_from_slice(&0x8000u64.to_le_bytes()); // duplicate
        let found = scan_kernarg_pointers(&kernarg, &r);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].base, 0x1000);
        assert_eq!(found[1].base, 0x8000);
    }
}
